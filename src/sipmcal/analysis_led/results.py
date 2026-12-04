"""Result types produced by SiPM calibration analyses."""

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np
from numpy.typing import NDArray


@dataclass
class PeakFindingResult:
    """Photoelectron peak-finding result for one SiPM channel."""

    channel: int
    peak_positions: NDArray[np.float64]
    peak_heights: NDArray[np.float64]
    peak_spacings: NDArray[np.float64]
    spacing_inlier_mask: NDArray[np.bool_]
    gain: float

    def __post_init__(self) -> None:
        self.peak_positions = np.asarray(
            self.peak_positions,
            dtype=np.float64,
        )
        self.peak_heights = np.asarray(
            self.peak_heights,
            dtype=np.float64,
        )
        self.peak_spacings = np.asarray(
            self.peak_spacings,
            dtype=np.float64,
        )
        self.spacing_inlier_mask = np.asarray(
            self.spacing_inlier_mask,
            dtype=np.bool_,
        )
        self.gain = float(self.gain)

        if self.peak_positions.ndim != 1:
            raise ValueError("Peak positions must be one-dimensional")

        if self.peak_heights.ndim != 1:
            raise ValueError("Peak heights must be one-dimensional")

        if len(self.peak_positions) != len(self.peak_heights):
            raise ValueError("Peak positions and heights must have equal lengths")

        if len(self.peak_spacings) != len(self.peak_positions) - 1:
            raise ValueError("There must be one fewer spacing than peak position")

        if len(self.spacing_inlier_mask) != len(self.peak_spacings):
            raise ValueError("Spacing mask and peak spacings must have equal lengths")

    @property
    def accepted_peak_spacings(
        self,
    ) -> NDArray[np.float64]:
        """Return the spacings used to calculate the gain."""

        return self.peak_spacings[self.spacing_inlier_mask]


@dataclass(frozen=True)
class LinearFitResult:
    """Result of a linear gain-versus-bias fit."""

    slope: float
    intercept: float
    slope_uncertainty: float
    intercept_uncertainty: float
    r_squared: float

    def predict(
        self,
        effective_bias: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Calculate the fitted gain."""

        return (
            self.slope
            * np.asarray(
                effective_bias,
                dtype=np.float64,
            )
            + self.intercept
        )


@dataclass
class GainSweepResult:
    """Gain-versus-effective-bias result for one channel."""

    channel: int
    # len =  # of runs
    run_numbers: NDArray[np.int64]
    global_biases: NDArray[np.float64]
    individual_adjustments: NDArray[np.int64]
    effective_biases: NDArray[np.float64]
    gains: NDArray[np.float64]
    # The distinction comes from the fact that there can be multiple
    # runs per data point
    # len = # of bias points
    bias_points: NDArray[np.float64]
    mean_gains: NDArray[np.float64]
    gain_standard_deviations: NDArray[np.float64]
    gain_standard_errors: NDArray[np.float64]
    measurement_counts: NDArray[np.int64]

    fit: LinearFitResult

    def __post_init__(self) -> None:
        self.run_numbers = np.asarray(
            self.run_numbers,
            dtype=np.int64,
        )
        self.global_biases = np.asarray(
            self.global_biases,
            dtype=np.float64,
        )
        self.individual_adjustments = np.asarray(
            self.individual_adjustments,
            dtype=np.int64,
        )
        self.effective_biases = np.asarray(
            self.effective_biases,
            dtype=np.float64,
        )
        self.gains = np.asarray(
            self.gains,
            dtype=np.float64,
        )

        self.bias_points = np.asarray(
            self.bias_points,
            dtype=np.float64,
        )
        self.mean_gains = np.asarray(
            self.mean_gains,
            dtype=np.float64,
        )
        self.gain_standard_deviations = np.asarray(
            self.gain_standard_deviations,
            dtype=np.float64,
        )
        self.gain_standard_errors = np.asarray(
            self.gain_standard_errors,
            dtype=np.float64,
        )
        self.measurement_counts = np.asarray(
            self.measurement_counts,
            dtype=np.int64,
        )

        number_of_runs = len(self.run_numbers)

        run_arrays = [
            self.global_biases,
            self.individual_adjustments,
            self.effective_biases,
            self.gains,
        ]

        if any(len(array) != number_of_runs for array in run_arrays):
            raise ValueError("All per-run arrays must have equal lengths")

        number_of_bias_points = len(self.bias_points)

        point_arrays = [
            self.mean_gains,
            self.gain_standard_deviations,
            self.gain_standard_errors,
            self.measurement_counts,
        ]

        if any(len(array) != number_of_bias_points for array in point_arrays):
            raise ValueError(
                "All aggregated bias-point arrays must have " "equal lengths"
            )


@dataclass
class MultiChannelGainSweepResult:
    """Gain-sweep results for multiple SiPM channels."""

    channel_results: Dict[int, GainSweepResult]
    failed_channels: Dict[int, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.channel_results = dict(sorted(self.channel_results.items()))
        self.failed_channels = dict(sorted(self.failed_channels.items()))

        overlap = set(self.channel_results) & set(self.failed_channels)

        if overlap:
            raise ValueError(
                "Channels cannot be both successful and failed: "
                "{}".format(sorted(overlap))
            )

        for channel, result in self.channel_results.items():
            if channel != result.channel:
                raise ValueError(
                    "Result stored under channel {} belongs to "
                    "channel {}".format(
                        channel,
                        result.channel,
                    )
                )

    @property
    def channels(self) -> NDArray[np.int64]:
        """Successfully analyzed channel numbers."""

        return np.asarray(
            list(self.channel_results),
            dtype=np.int64,
        )

    @property
    def slopes(self) -> NDArray[np.float64]:
        """Gain-versus-bias slopes ordered by channel."""

        return np.asarray(
            [result.fit.slope for result in self.channel_results.values()],
            dtype=np.float64,
        )

    @property
    def slope_uncertainties(
        self,
    ) -> NDArray[np.float64]:
        """Slope uncertainties ordered by channel."""

        return np.asarray(
            [result.fit.slope_uncertainty for result in self.channel_results.values()],
            dtype=np.float64,
        )

    @property
    def intercepts(self) -> NDArray[np.float64]:
        """Fit intercepts ordered by channel."""

        return np.asarray(
            [result.fit.intercept for result in self.channel_results.values()],
            dtype=np.float64,
        )

    @property
    def r_squared_values(
        self,
    ) -> NDArray[np.float64]:
        """R-squared values ordered by channel."""

        return np.asarray(
            [result.fit.r_squared for result in self.channel_results.values()],
            dtype=np.float64,
        )


@dataclass
class ChannelGainResult:
    """Measured gains for multiple channels and LED runs.

    The gains array has shape:

        (number of runs, number of channels)

    Failed measurements are represented by NaN.
    """

    run_numbers: NDArray[np.int64]
    channels: NDArray[np.int64]
    gains: NDArray[np.float64]

    failures: Dict[Tuple[int, int], str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.run_numbers = np.asarray(
            self.run_numbers,
            dtype=np.int64,
        )
        self.channels = np.asarray(
            self.channels,
            dtype=np.int64,
        )
        self.gains = np.asarray(
            self.gains,
            dtype=np.float64,
        )

        expected_shape = (
            len(self.run_numbers),
            len(self.channels),
        )

        if self.gains.shape != expected_shape:
            raise ValueError(
                "Expected gains shape {}, received {}".format(
                    expected_shape,
                    self.gains.shape,
                )
            )

        if len(np.unique(self.run_numbers)) != len(self.run_numbers):
            raise ValueError("Run numbers cannot contain duplicates")

        if len(np.unique(self.channels)) != len(self.channels):
            raise ValueError("Channel numbers cannot contain duplicates")

        if np.any(self.run_numbers < 0):
            raise ValueError("Run numbers cannot be negative")

        if np.any(self.channels < 0):
            raise ValueError("Channel numbers cannot be negative")

        if np.any(np.isinf(self.gains)):
            raise ValueError("Gain measurements cannot contain infinity")

    @property
    def measurement_counts(
        self,
    ) -> NDArray[np.int64]:
        """Number of valid measurements for each channel."""

        return np.sum(
            np.isfinite(self.gains),
            axis=0,
            dtype=np.int64,
        )

    @property
    def mean_gains(
        self,
    ) -> NDArray[np.float64]:
        """Mean gain for each channel."""

        counts = self.measurement_counts

        return np.divide(
            np.nansum(self.gains, axis=0),
            counts,
            out=np.full(
                len(self.channels),
                np.nan,
                dtype=np.float64,
            ),
            where=counts > 0,
        )

    @property
    def gain_standard_deviations(
        self,
    ) -> NDArray[np.float64]:
        """Gain standard deviation for each channel."""

        deviations = np.full(
            len(self.channels),
            np.nan,
            dtype=np.float64,
        )

        for index in range(len(self.channels)):
            values = self.gains[:, index]
            values = values[np.isfinite(values)]

            if len(values) == 1:
                deviations[index] = 0.0
            elif len(values) > 1:
                deviations[index] = np.std(
                    values,
                    ddof=1,
                )

        return deviations

    @property
    def gain_standard_errors(
        self,
    ) -> NDArray[np.float64]:
        """Uncertainty on the mean gain for each channel."""

        counts = self.measurement_counts
        deviations = self.gain_standard_deviations

        return np.divide(
            deviations,
            np.sqrt(counts),
            out=np.full(
                len(self.channels),
                np.nan,
                dtype=np.float64,
            ),
            where=counts > 0,
        )

    @property
    def overall_mean_gain(self) -> float:
        """Mean of the valid channel mean gains."""

        valid_gains = self.mean_gains[np.isfinite(self.mean_gains)]

        if len(valid_gains) == 0:
            return float("nan")

        return float(np.mean(valid_gains))


@dataclass
class DacTuningResult:
    """Calculated per-channel DAC corrections."""

    channels: NDArray[np.int64]
    measured_gains: NDArray[np.float64]

    target_gain: float
    gain_bias_slope: float
    adjustment_range: float

    voltage_corrections: NDArray[np.float64]
    ideal_dac_changes: NDArray[np.float64]
    requested_dac_changes: NDArray[np.int64]
    applied_dac_changes: NDArray[np.int64]

    original_dac_values: NDArray[np.int64]
    corrected_dac_values: NDArray[np.int64]
    relative_dac_changes: NDArray[np.int64]
    common_dac_offset: int
    recommended_global_bias_change: float

    corrected_adjustments: NDArray[np.int64]
    clipped: NDArray[np.bool_]

    def __post_init__(self) -> None:
        self.channels = np.asarray(
            self.channels,
            dtype=np.int64,
        )
        self.measured_gains = np.asarray(
            self.measured_gains,
            dtype=np.float64,
        )
        self.relative_dac_changes = np.asarray(
            self.relative_dac_changes,
            dtype=np.int64,
        )
        self.voltage_corrections = np.asarray(
            self.voltage_corrections,
            dtype=np.float64,
        )
        self.ideal_dac_changes = np.asarray(
            self.ideal_dac_changes,
            dtype=np.float64,
        )
        self.requested_dac_changes = np.asarray(
            self.requested_dac_changes,
            dtype=np.int64,
        )
        self.applied_dac_changes = np.asarray(
            self.applied_dac_changes,
            dtype=np.int64,
        )
        self.original_dac_values = np.asarray(
            self.original_dac_values,
            dtype=np.int64,
        )
        self.corrected_dac_values = np.asarray(
            self.corrected_dac_values,
            dtype=np.int64,
        )
        self.corrected_adjustments = np.asarray(
            self.corrected_adjustments,
            dtype=np.int64,
        )
        self.clipped = np.asarray(
            self.clipped,
            dtype=np.bool_,
        )

        aligned_arrays = [
            self.measured_gains,
            self.voltage_corrections,
            self.ideal_dac_changes,
            self.relative_dac_changes,
            self.requested_dac_changes,
            self.applied_dac_changes,
            self.original_dac_values,
            self.corrected_dac_values,
            self.clipped,
        ]

        for values in aligned_arrays:
            if values.shape != self.channels.shape:
                raise ValueError("Per-channel tuning arrays must have " "equal shapes")

        if np.any(self.original_dac_values < 0):
            raise ValueError("Original DAC values cannot be negative")

        if np.any(self.original_dac_values > 255):
            raise ValueError("Original DAC values cannot exceed 255")

        if np.any(self.corrected_dac_values < 0):
            raise ValueError("Corrected DAC values cannot be negative")

        if np.any(self.corrected_dac_values > 255):
            raise ValueError("Corrected DAC values cannot exceed 255")
