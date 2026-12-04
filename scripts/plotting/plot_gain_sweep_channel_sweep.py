#!/usr/bin/env python3

"""Analyze and plot gain-sweep slopes for multiple channels."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from sipmcal.analysis_led import (
    GainSweepConfig,
    PeakFindingConfig,
    analyze_gain_sweep_channels,
)
from sipmcal.plotting import plot_gain_sweep_channel_sweep


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Calculate gain-versus-effective-bias slopes " "for multiple channels."
        )
    )

    parser.add_argument(
        "data_directory",
        type=Path,
        help="Directory containing Info and histogram files",
    )

    run_selection = parser.add_mutually_exclusive_group(required=True)

    run_selection.add_argument(
        "--runs",
        type=int,
        nargs="+",
        help="Explicit list of runs",
    )

    run_selection.add_argument(
        "--run-range",
        type=int,
        nargs=2,
        metavar=("FIRST", "LAST"),
        help="Inclusive run-number range",
    )

    parser.add_argument(
        "--channel-range",
        type=int,
        nargs=2,
        default=(0, 63),
        metavar=("FIRST", "LAST"),
        help=("Inclusive channel range; default is 0 through 63"),
    )

    parser.add_argument(
        "--adjustment-range-override",
        type=float,
        help="Override HV_Adjust_Range from the Info files",
    )

    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop when analysis of the first channel fails",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("diagnostic_plots/gain_sweep_slopes.png"),
        help="Output plot filename",
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot after saving",
    )

    return parser.parse_args()


def main() -> None:
    """Run the multi-channel gain-sweep analysis."""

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

    result = analyze_gain_sweep_channels(
        path=arguments.data_directory,
        run_numbers=run_numbers,
        channels=channels,
        peak_config=PeakFindingConfig(),
        sweep_config=GainSweepConfig(
            adjustment_range_override=(arguments.adjustment_range_override)
        ),
        fail_fast=arguments.fail_fast,
    )

    figure, _ = plot_gain_sweep_channel_sweep(result)

    arguments.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        arguments.output,
        dpi=160,
        bbox_inches="tight",
    )

    print("Successfully analyzed {} channels".format(len(result.channel_results)))

    for channel, message in result.failed_channels.items():
        print(
            "Channel {} skipped: {}".format(
                channel,
                message,
            )
        )

    print("Plot saved to {}".format(arguments.output))

    if arguments.show:
        plt.show()

    plt.close(figure)


if __name__ == "__main__":
    main()
