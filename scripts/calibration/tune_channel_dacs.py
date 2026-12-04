#!/usr/bin/env python3

"""Analyze channel gains and write a gain-tuned config file."""

import argparse
from pathlib import Path

from sipmcal.analysis_led import (
    PeakFindingConfig,
    analyze_channel_gains,
    apply_dac_tuning,
    calculate_dac_tuning,
    format_dac_tuning_table,
    get_adjustment_range,
)
from sipmcal.io import (
    GainMode,
    read_config,
    write_config,
)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Analyze LED gains and calculate corrected " "individual DAC settings."
        )
    )

    parser.add_argument(
        "data_directory",
        type=Path,
        help="Directory containing histogram files",
    )

    parser.add_argument(
        "--reference-config",
        type=Path,
        required=True,
        help=(
            "Configuration used to acquire the LED data. "
            "It is also used as the output template."
        ),
    )

    run_selection = parser.add_mutually_exclusive_group(required=True)

    run_selection.add_argument(
        "--runs",
        type=int,
        nargs="+",
        help="Explicit list of repeated LED runs",
    )

    run_selection.add_argument(
        "--run-range",
        type=int,
        nargs=2,
        metavar=("FIRST", "LAST"),
        help="Inclusive LED run-number range",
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
        "--average-slope",
        type=float,
        required=True,
        help=("Average gain-versus-effective-bias slope " "in gain units per volt"),
    )

    parser.add_argument(
        "--target-gain",
        type=float,
        help=(
            "Desired common gain. By default, use the " "mean measured channel gain."
        ),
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
        "--fail-fast",
        action="store_true",
        help="Stop at the first failed gain measurement",
    )

    parser.add_argument(
        "--output-config",
        type=Path,
        default=Path("Auto_Tuned_Config.txt"),
        help="Output configuration filename",
    )

    return parser.parse_args()


def main() -> None:
    """Run channel gain analysis and DAC tuning."""

    arguments = parse_arguments()

    if arguments.runs is not None:
        run_numbers = arguments.runs
    else:
        first_run, last_run = arguments.run_range

        if first_run > last_run:
            raise ValueError("FIRST run cannot be greater than LAST run")

        run_numbers = range(first_run, last_run + 1)

    first_channel, last_channel = arguments.channel_range

    if first_channel > last_channel:
        raise ValueError("FIRST channel cannot be greater than LAST channel")

    channels = range(
        first_channel,
        last_channel + 1,
    )

    # This object can also be passed to plot_channel_gains().
    gain_result = analyze_channel_gains(
        path=arguments.data_directory,
        run_numbers=run_numbers,
        channels=channels,
        gain_mode=GainMode(arguments.gain_mode),
        peak_config=PeakFindingConfig(),
        fail_fast=arguments.fail_fast,
    )

    current_config = read_config(
        path=arguments.reference_config,
        board_id=arguments.board_id,
        additional_setting_names=[
            "HV_Adjust_Range",
        ],
    )

    adjustment_range = get_adjustment_range(current_config)

    tuning_result = calculate_dac_tuning(
        gain_result=gain_result,
        current_adjustments=(current_config.hv_individual_adj),
        gain_bias_slope=arguments.average_slope,
        adjustment_range=adjustment_range,
        target_gain=arguments.target_gain,
    )

    tuned_config = apply_dac_tuning(
        config=current_config,
        tuning_result=tuning_result,
    )

    print(format_dac_tuning_table(tuning_result))

    if gain_result.failures:
        print("\nSkipped gain measurements: {}".format(len(gain_result.failures)))

    write_config(
        config=tuned_config,
        template_path=arguments.reference_config,
        output_path=arguments.output_config,
    )

    print("\nTuned configuration written to {}".format(arguments.output_config))


if __name__ == "__main__":
    main()
