#!/usr/bin/env python3

"""Run the complete LED gain-calibration chain."""

import argparse
from pathlib import Path
from typing import Dict, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from sipmcal.analysis_led import (
    ChannelGainResult,
    GainSweepConfig,
    MultiChannelGainSweepResult,
    PeakFindingConfig,
    analyze_gain_sweep_channels,
    apply_dac_tuning,
    calculate_dac_tuning,
    format_dac_tuning_table,
    get_adjustment_range,
)
from sipmcal.io import (
    GainMode,
    read_config,
    write_config,
    sync_backup,
)
from sipmcal.plotting import (
    plot_channel_gains,
    plot_gain_sweep,
    plot_gain_sweep_channel_sweep,
)


def parse_arguments() -> argparse.Namespace:
    """Parse scheduler command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Run gain-sweep analysis, generate diagnostic "
            "plots and write a tuned configuration."
        )
    )

    parser.add_argument(
        "data_directory",
        type=Path,
        help=("Directory containing all histogram and " "Run_Info files"),
    )

    sweep_selection = parser.add_mutually_exclusive_group(required=True)

    sweep_selection.add_argument(
        "--sweep-runs",
        type=int,
        nargs="+",
        help="Explicit list of bias-sweep runs",
    )

    sweep_selection.add_argument(
        "--sweep-run-range",
        type=int,
        nargs=2,
        metavar=("FIRST", "LAST"),
        help="Inclusive bias-sweep run range",
    )

    parser.add_argument(
        "--reference-runs",
        type=int,
        nargs="+",
        required=True,
        help=(
            "Runs from the sweep used for the gain-by-channel "
            "measurement. These runs must have identical bias "
            "settings."
        ),
    )

    parser.add_argument(
        "--channel-range",
        type=int,
        nargs=2,
        default=(0, 63),
        metavar=("FIRST", "LAST"),
        help="Inclusive channel range",
    )

    parser.add_argument(
        "--reference-config",
        type=Path,
        help=(
            "Configuration used for DAC tuning. By default, "
            "use the Info file of the first reference run."
        ),
    )

    parser.add_argument(
        "--average-slope",
        type=float,
        help=(
            "Override the average gain-versus-bias slope. "
            "By default, calculate the mean over all "
            "successful channel fits."
        ),
    )

    parser.add_argument(
        "--target-gain",
        type=float,
        help=(
            "Desired common gain. By default, use the mean "
            "gain across all valid channels."
        ),
    )

    parser.add_argument(
        "--adjustment-range-override",
        type=float,
        help=("Override HV_Adjust_Range from the reference " "configuration."),
    )

    parser.add_argument(
        "--board-id",
        type=int,
        default=0,
        help="Readout board ID",
    )

    parser.add_argument(
        "--gain-mode",
        choices=("HG", "LG"),
        default="HG",
        help="Histogram gain mode",
    )

    parser.add_argument(
        "--output-directory",
        type=Path,
        help=(
            "Output directory. By default, use " "DATA_DIRECTORY/calibration_results."
        ),
    )

    parser.add_argument(
        "--output-config",
        type=Path,
        default=Path("Auto_Tuned_Config.txt"),
        help="Name or path of the generated configuration",
    )

    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately when a channel analysis fails",
    )

    return parser.parse_args()


def extract_reference_gains(
    sweep_result: MultiChannelGainSweepResult,
    reference_runs: Sequence[int],
    channels: Sequence[int],
) -> ChannelGainResult:
    """Extract reference-run gains from an existing sweep.

    This avoids reading the histograms and running the peak finder
    a second time.
    """
    selected_runs = list(reference_runs)
    selected_channels = list(channels)

    if not selected_runs:
        raise ValueError("At least one reference run must be provided")

    gains = np.full(
        (
            len(selected_runs),
            len(selected_channels),
        ),
        np.nan,
        dtype=np.float64,
    )

    failures = {}  # type: Dict[Tuple[int, int], str]

    for channel_index, channel in enumerate(selected_channels):
        channel_sweep = sweep_result.channel_results.get(channel)

        if channel_sweep is None:
            message = sweep_result.failed_channels.get(
                channel,
                "No successful gain sweep was available",
            )

            for run_number in selected_runs:
                failures[(run_number, channel)] = message

            continue

        run_indices = {
            int(run_number): index
            for index, run_number in enumerate(channel_sweep.run_numbers)
        }

        reference_biases = []

        for run_index, run_number in enumerate(selected_runs):
            if run_number not in run_indices:
                failures[(run_number, channel)] = (
                    "Reference run {} was not included in "
                    "the channel sweep".format(run_number)
                )
                continue

            sweep_index = run_indices[run_number]

            gains[
                run_index,
                channel_index,
            ] = channel_sweep.gains[sweep_index]

            reference_biases.append(channel_sweep.effective_biases[sweep_index])

        # Multiple reference runs may only be averaged when they
        # correspond to the same effective bias.
        if len(reference_biases) > 1:
            if not np.allclose(
                reference_biases,
                reference_biases[0],
                rtol=0.0,
                atol=1.0e-9,
            ):
                raise ValueError(
                    "Reference runs have different effective "
                    "biases for channel {}. Select one operating "
                    "point or repeated runs with identical "
                    "settings.".format(channel)
                )

    if not np.any(np.isfinite(gains)):
        raise RuntimeError("No valid reference gains could be extracted")

    return ChannelGainResult(
        run_numbers=np.asarray(
            selected_runs,
            dtype=np.int64,
        ),
        channels=np.asarray(
            selected_channels,
            dtype=np.int64,
        ),
        gains=gains,
        failures=failures,
    )


def calculate_average_slope(
    sweep_result: MultiChannelGainSweepResult,
    override: float = None,
) -> float:
    """Calculate or select the slope used for DAC tuning."""

    if override is not None:
        average_slope = float(override)

        if not np.isfinite(average_slope):
            raise ValueError("Average slope must be finite")

        if average_slope <= 0:
            raise ValueError("Average slope must be positive")

        return average_slope

    valid_slopes = [
        result.fit.slope
        for result in sweep_result.channel_results.values()
        if (np.isfinite(result.fit.slope) and result.fit.slope > 0)
    ]

    if not valid_slopes:
        raise RuntimeError("No valid positive gain-sweep slopes were found")

    return float(np.mean(valid_slopes))


def save_figure(
    figure,
    output_path: Path,
) -> None:
    """Save and close one diagnostic figure."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(figure)


def main() -> None:
    """Run the complete LED calibration workflow."""

    arguments = parse_arguments()

    data_directory = arguments.data_directory.expanduser().resolve()

    if not data_directory.is_dir():
        raise ValueError("Data directory does not exist: {}".format(data_directory))

    if arguments.sweep_runs is not None:
        sweep_runs = arguments.sweep_runs
    else:
        first_run, last_run = arguments.sweep_run_range

        if first_run > last_run:
            raise ValueError("FIRST sweep run cannot be greater " "than LAST sweep run")

        sweep_runs = list(range(first_run, last_run + 1))

    reference_runs = list(arguments.reference_runs)

    missing_reference_runs = sorted(set(reference_runs) - set(sweep_runs))

    if missing_reference_runs:
        raise ValueError(
            "Reference runs must be included in the "
            "bias sweep. Missing runs: {}".format(missing_reference_runs)
        )

    first_channel, last_channel = arguments.channel_range

    if first_channel > last_channel:
        raise ValueError("FIRST channel cannot be greater " "than LAST channel")

    channels = list(range(first_channel, last_channel + 1))

    gain_mode = GainMode(arguments.gain_mode)

    if arguments.output_directory is None:
        output_directory = data_directory / "calibration_results"
    else:
        output_directory = arguments.output_directory.expanduser().resolve()

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    gain_sweep_plot_directory = output_directory / "gain_sweeps"

    gain_sweep_plot_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "Analyzing {} runs for {} channels".format(
            len(sweep_runs),
            len(channels),
        )
    )

    # ----------------------------------------------------------
    # 1. Run every per-channel gain sweep once.
    # ----------------------------------------------------------

    sweep_result = analyze_gain_sweep_channels(
        path=data_directory,
        run_numbers=sweep_runs,
        channels=channels,
        board_id=arguments.board_id,
        gain_mode=gain_mode,
        peak_config=PeakFindingConfig(),
        sweep_config=GainSweepConfig(
            adjustment_range_override=(arguments.adjustment_range_override)
        ),
        fail_fast=arguments.fail_fast,
    )

    print("Successful channel sweeps: {}".format(len(sweep_result.channel_results)))

    if sweep_result.failed_channels:
        print("Failed channel sweeps: {}".format(len(sweep_result.failed_channels)))

        for channel, message in sweep_result.failed_channels.items():
            print(
                "  Channel {}: {}".format(
                    channel,
                    message,
                )
            )

    # ----------------------------------------------------------
    # 2. Save the individual gain-versus-bias plots.
    # ----------------------------------------------------------

    for channel, channel_result in sweep_result.channel_results.items():
        figure, _ = plot_gain_sweep(channel_result)

        save_figure(
            figure=figure,
            output_path=(
                gain_sweep_plot_directory
                / "channel_{:02d}_gain_sweep.png".format(channel)
            ),
        )

    # ----------------------------------------------------------
    # 3. Save slope versus channel.
    # ----------------------------------------------------------

    figure, _ = plot_gain_sweep_channel_sweep(sweep_result)

    save_figure(
        figure=figure,
        output_path=(output_directory / "gain_sweep_slopes.png"),
    )

    # ----------------------------------------------------------
    # 4. Reuse sweep results for reference channel gains.
    # ----------------------------------------------------------

    gain_result = extract_reference_gains(
        sweep_result=sweep_result,
        reference_runs=reference_runs,
        channels=channels,
    )

    figure, _ = plot_channel_gains(gain_result)

    save_figure(
        figure=figure,
        output_path=(output_directory / "channel_gains.png"),
    )

    # ----------------------------------------------------------
    # 5. Calculate the average gain-versus-bias slope.
    # ----------------------------------------------------------

    average_slope = calculate_average_slope(
        sweep_result=sweep_result,
        override=arguments.average_slope,
    )

    slope_values = np.asarray(
        [
            result.fit.slope
            for result in (sweep_result.channel_results.values())
            if (np.isfinite(result.fit.slope) and result.fit.slope > 0)
        ],
        dtype=np.float64,
    )

    print("\nAverage gain-versus-bias slope: " "{:.4f} gain/V".format(average_slope))

    if arguments.average_slope is None:
        print(
            "Slope standard deviation: {:.4f} gain/V".format(
                float(np.std(slope_values, ddof=1)) if len(slope_values) > 1 else 0.0
            )
        )

    # ----------------------------------------------------------
    # 6. Read the configuration at the reference point.
    # ----------------------------------------------------------

    if arguments.reference_config is None:
        reference_config_path = data_directory / "Run{}_Info.txt".format(
            reference_runs[0]
        )
    else:
        reference_config_path = arguments.reference_config.expanduser().resolve()

    current_config = read_config(
        path=reference_config_path,
        board_id=arguments.board_id,
        additional_setting_names=[
            "HV_Adjust_Range",
        ],
    )

    if arguments.adjustment_range_override is None:
        adjustment_range = get_adjustment_range(current_config)
    else:
        adjustment_range = arguments.adjustment_range_override

    # ----------------------------------------------------------
    # 7. Calculate the per-channel DAC corrections.
    # ----------------------------------------------------------

    tuning_result = calculate_dac_tuning(
        gain_result=gain_result,
        current_adjustments=(current_config.hv_individual_adj),
        gain_bias_slope=average_slope,
        adjustment_range=adjustment_range,
        target_gain=arguments.target_gain,
        shift_dac_baseline=True,
    )

    print()
    print(format_dac_tuning_table(tuning_result))

    suggested_global_bias = (
        current_config.hv_bias + tuning_result.recommended_global_bias_change
    )

    print("\nCurrent HV_Vbias: {:.4f} V".format(current_config.hv_bias))

    print("Suggested compensated HV_Vbias: {:.4f} V".format(suggested_global_bias))

    print(
        "The generated config retains the original "
        "HV_Vbias; adjust it manually if required."
    )

    # ----------------------------------------------------------
    # 8. Generate the tuned configuration.
    # ----------------------------------------------------------

    tuned_config = apply_dac_tuning(
        config=current_config,
        tuning_result=tuning_result,
    )

    if arguments.output_config.is_absolute():
        output_config_path = arguments.output_config
    else:
        output_config_path = output_directory / arguments.output_config

    write_config(
        config=tuned_config,
        template_path=reference_config_path,
        output_path=output_config_path,
        overwrite=True,
    )

    print("\nTuned configuration written to: {}".format(output_config_path))

    print("Diagnostic plots written to: {}".format(output_directory))

    # ----------------------------------------------------------
    # 9. Upload the configuration file to the cloud
    # ----------------------------------------------------------
    sync_backup(
        local_path=str(output_config_path),
        cloud_path="/KRANOSDoc/Data/Configurations/",
    )


if __name__ == "__main__":
    main()
