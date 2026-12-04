"""Gain-versus-effective-bias sweep analysis."""

from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import numpy as np

from typing import Dict

from sipmcal.analysis_led.results import (
    GainSweepResult,
    MultiChannelGainSweepResult,
)

from sipmcal.analysis_led.config import (
    GainSweepConfig,
    PeakFindingConfig,
)
from sipmcal.analysis_led.peak_finder import (
    find_photoelectron_peaks,
)
from sipmcal.analysis_led.results import (
    GainSweepResult,
    LinearFitResult,
)
from sipmcal.data_format import HistogramData
from sipmcal.analysis_led.exceptions import PeakFindingError
from sipmcal.io import (
    GainMode,
    read_config,
    read_histograms,
)


PathInput = Union[str, Path]

DAC_MAXIMUM = 255
NUMBER_OF_CHANNELS = 64


def calculate_effective_bias(
    global_bias: float,
    individual_adjustment: int,
    adjustment_range: float,
) -> float:
    """Calculate the estimated channel bias.

    DAC 255 applies no correction. Lower DAC values subtract a
    fraction of the full adjustment range from the global bias.
    """
    if not 0 <= individual_adjustment <= DAC_MAXIMUM:
        raise ValueError("Individual adjustment must be between 0 and 255")

    if adjustment_range < 0:
        raise ValueError("Adjustment range cannot be negative")

    correction = adjustment_range * (DAC_MAXIMUM - individual_adjustment) / DAC_MAXIMUM

    return float(global_bias - correction)


def fit_gain_vs_bias(
    effective_biases: Sequence[float],
    gains: Sequence[float],
    minimum_points: int = 3,
) -> LinearFitResult:
    """Perform an unweighted linear gain-versus-bias fit."""

    x_values = np.asarray(
        effective_biases,
        dtype=np.float64,
    )
    y_values = np.asarray(
        gains,
        dtype=np.float64,
    )

    if x_values.ndim != 1 or y_values.ndim != 1:
        raise ValueError("Fit data must be one-dimensional")

    if len(x_values) != len(y_values):
        raise ValueError("Effective biases and gains must have equal lengths")

    if len(x_values) < minimum_points:
        raise ValueError(
            "At least {} points are required for the fit".format(minimum_points)
        )

    if len(np.unique(x_values)) < minimum_points:
        raise ValueError(
            "At least {} unique bias values are required".format(minimum_points)
        )

    if not np.all(np.isfinite(x_values)):
        raise ValueError("Effective bias contains non-finite values")

    if not np.all(np.isfinite(y_values)):
        raise ValueError("Gain contains non-finite values")

    coefficients, covariance = np.polyfit(
        x_values,
        y_values,
        deg=1,
        cov=True,
    )

    slope = float(coefficients[0])
    intercept = float(coefficients[1])

    slope_uncertainty = float(np.sqrt(covariance[0, 0]))
    intercept_uncertainty = float(np.sqrt(covariance[1, 1]))

    fitted_gains = slope * x_values + intercept

    residual_sum = float(np.sum((y_values - fitted_gains) ** 2))
    total_sum = float(np.sum((y_values - np.mean(y_values)) ** 2))

    if total_sum == 0:
        r_squared = float("nan")
    else:
        r_squared = 1.0 - residual_sum / total_sum

    return LinearFitResult(
        slope=slope,
        intercept=intercept,
        slope_uncertainty=slope_uncertainty,
        intercept_uncertainty=intercept_uncertainty,
        r_squared=r_squared,
    )


def analyze_gain_sweep(
    path: PathInput,
    run_numbers: Iterable[int],
    channel: int,
    board_id: int = 0,
    gain_mode: GainMode = GainMode.HIGH,
    peak_config: Optional[PeakFindingConfig] = None,
    sweep_config: Optional[GainSweepConfig] = None,
) -> GainSweepResult:
    """Calculate and fit gain versus effective bias.

    The input directory must contain both the run information files
    and the histogram files.
    """
    if peak_config is None:
        peak_config = PeakFindingConfig()

    if sweep_config is None:
        sweep_config = GainSweepConfig()

    input_directory = Path(path).expanduser().resolve()

    if not input_directory.is_dir():
        raise ValueError("Input path is not a directory: {}".format(input_directory))

    selected_runs = list(run_numbers)

    if not selected_runs:
        raise ValueError("At least one run must be provided")

    if len(selected_runs) != len(set(selected_runs)):
        raise ValueError("Run numbers cannot contain duplicates")

    if channel < 0:
        raise ValueError("Channel number cannot be negative")

    if board_id < 0:
        raise ValueError("Board ID cannot be negative")

    global_biases = []
    individual_adjustments = []
    effective_biases = []
    gains = []

    for run_number in selected_runs:
        info_path = input_directory / "Run{}_Info.txt".format(run_number)

        if sweep_config.adjustment_range_override is None:
            additional_settings = ["HV_Adjust_Range"]
        else:
            additional_settings = None

        run_config = read_config(
            path=info_path,
            board_id=board_id,
            additional_setting_names=additional_settings,
        )

        individual_adjustment = int(run_config.hv_individual_adj[channel])

        adjustment_range = _get_adjustment_range(
            run_config=run_config,
            sweep_config=sweep_config,
            run_number=run_number,
        )

        effective_bias = calculate_effective_bias(
            global_bias=run_config.hv_bias,
            individual_adjustment=individual_adjustment,
            adjustment_range=adjustment_range,
        )

        histograms = read_histograms(
            path=input_directory,
            run_number=run_number,
            gain_mode=gain_mode,
        )

        histogram = _select_channel_histogram(
            histograms=histograms,
            channel=channel,
            run_number=run_number,
        )

        try:
            peak_result = find_photoelectron_peaks(
                histogram=histogram,
                config=peak_config,
            )
        except PeakFindingError as error:
            raise PeakFindingError(
                "Peak finding failed for run {}, "
                "channel {}: {}".format(
                    run_number,
                    channel,
                    error,
                )
            ) from error

        global_biases.append(run_config.hv_bias)
        individual_adjustments.append(individual_adjustment)
        effective_biases.append(effective_bias)
        gains.append(peak_result.gain)

    effective_bias_array = np.asarray(
        effective_biases,
        dtype=np.float64,
    )
    gain_array = np.asarray(
        gains,
        dtype=np.float64,
    )

    (
        bias_points,
        mean_gains,
        gain_standard_deviations,
        gain_standard_errors,
        measurement_counts,
    ) = _group_repeated_measurements(
        effective_biases=effective_bias_array,
        gains=gain_array,
    )

    fit_result = fit_gain_vs_bias(
        effective_biases=bias_points,
        gains=mean_gains,
        minimum_points=sweep_config.minimum_fit_points,
    )

    return GainSweepResult(
        channel=channel,
        run_numbers=np.asarray(selected_runs, dtype=np.int64),
        global_biases=np.asarray(global_biases, dtype=np.float64),
        individual_adjustments=np.asarray(individual_adjustments, dtype=np.int64),
        effective_biases=effective_bias_array,
        gains=gain_array,
        bias_points=bias_points,
        mean_gains=mean_gains,
        gain_standard_deviations=(gain_standard_deviations),
        gain_standard_errors=gain_standard_errors,
        measurement_counts=measurement_counts,
        fit=fit_result,
    )


def _get_adjustment_range(
    run_config,
    sweep_config: GainSweepConfig,
    run_number: int,
) -> float:
    """Get the adjustment range from the override or run config."""

    if sweep_config.adjustment_range_override is not None:
        return sweep_config.adjustment_range_override

    setting = run_config.additional_settings["HV_Adjust_Range"]

    if setting.upper() == "DISABLED":
        return 0.0

    try:
        return float(setting)
    except ValueError as error:
        raise ValueError(
            "Invalid HV_Adjust_Range {!r} in run {}".format(
                setting,
                run_number,
            )
        ) from error


def _select_channel_histogram(
    histograms: Sequence[HistogramData],
    channel: int,
    run_number: int,
) -> HistogramData:
    """Select one channel from the histograms of a run."""

    matches = [histogram for histogram in histograms if histogram.channel == channel]

    if len(matches) == 0:
        raise ValueError(
            "Channel {} was not found for run {}".format(
                channel,
                run_number,
            )
        )

    if len(matches) > 1:
        raise ValueError(
            "Multiple histograms were found for run {}, "
            "channel {}".format(
                run_number,
                channel,
            )
        )

    return matches[0]


def _group_repeated_measurements(
    effective_biases: np.ndarray,
    gains: np.ndarray,
):
    """Group repeated runs at identical effective bias."""

    bias_points, group_indices = np.unique(
        effective_biases,
        return_inverse=True,
    )

    number_of_points = len(bias_points)

    mean_gains = np.empty(
        number_of_points,
        dtype=np.float64,
    )
    gain_standard_deviations = np.empty(
        number_of_points,
        dtype=np.float64,
    )
    gain_standard_errors = np.empty(
        number_of_points,
        dtype=np.float64,
    )
    measurement_counts = np.empty(
        number_of_points,
        dtype=np.int64,
    )

    for group_index in range(number_of_points):
        group_gains = gains[group_indices == group_index]

        count = len(group_gains)

        mean_gains[group_index] = np.mean(group_gains)
        measurement_counts[group_index] = count

        if count > 1:
            standard_deviation = np.std(
                group_gains,
                ddof=1,
            )
        else:
            standard_deviation = 0.0

        gain_standard_deviations[group_index] = standard_deviation

        gain_standard_errors[group_index] = standard_deviation / np.sqrt(count)

    return (
        bias_points,
        mean_gains,
        gain_standard_deviations,
        gain_standard_errors,
        measurement_counts,
    )


def analyze_gain_sweep_channels(
    path: PathInput,
    run_numbers: Iterable[int],
    channels: Iterable[int],
    board_id: int = 0,
    gain_mode: GainMode = GainMode.HIGH,
    peak_config: Optional[PeakFindingConfig] = None,
    sweep_config: Optional[GainSweepConfig] = None,
    fail_fast: bool = False,
) -> MultiChannelGainSweepResult:
    """Analyze gain-versus-bias sweeps for multiple channels.

    Channels that fail are recorded in ``failed_channels``. When
    ``fail_fast`` is true, the first analysis failure is raised
    immediately.
    """
    selected_runs = list(run_numbers)
    selected_channels = list(channels)

    if not selected_runs:
        raise ValueError("At least one run must be provided")

    if not selected_channels:
        raise ValueError("At least one channel must be provided")

    if len(selected_channels) != len(set(selected_channels)):
        raise ValueError("Channel numbers cannot contain duplicates")

    for channel in selected_channels:
        if not 0 <= channel < NUMBER_OF_CHANNELS:
            raise ValueError(
                "Channel must be between 0 and {}".format(NUMBER_OF_CHANNELS - 1)
            )

    channel_results = {}  # type: Dict[int, GainSweepResult]

    failed_channels = {}  # type: Dict[int, str]

    for channel in selected_channels:
        try:
            channel_results[channel] = analyze_gain_sweep(
                path=path,
                run_numbers=selected_runs,
                channel=channel,
                board_id=board_id,
                gain_mode=gain_mode,
                peak_config=peak_config,
                sweep_config=sweep_config,
            )
        except (
            FileNotFoundError,
            PeakFindingError,
            ValueError,
        ) as error:
            if fail_fast:
                raise

            failed_channels[channel] = str(error)

    if not channel_results:
        raise RuntimeError("Gain-sweep analysis failed for every requested " "channel")

    return MultiChannelGainSweepResult(
        channel_results=channel_results,
        failed_channels=failed_channels,
    )
