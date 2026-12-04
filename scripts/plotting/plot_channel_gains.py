#!/usr/bin/env python3

"""Analyze and plot LED gain for multiple channels."""

import argparse
from pathlib import Path
import numpy as np  

import matplotlib.pyplot as plt

from sipmcal.analysis_led import (
    PeakFindingConfig,
    analyze_channel_gains,
)
from sipmcal.io import GainMode
from sipmcal.plotting import plot_channel_gains


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Plot average LED gain by channel.")

    parser.add_argument(
        "data_directory",
        type=Path,
        help="Directory containing histogram files",
    )

    run_selection = parser.add_mutually_exclusive_group(required=True)

    run_selection.add_argument(
        "--runs",
        type=int,
        nargs="+",
        help="Explicit run-number list",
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
        help="Inclusive channel range",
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
        help="Stop at the first failed measurement",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("diagnostic_plots/channel_gains.png"),
        help="Output plot filename",
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot after saving",
    )

    return parser.parse_args()


def main() -> None:
    """Run the channel gain analysis."""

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

    result = analyze_channel_gains(
        path=arguments.data_directory,
        run_numbers=run_numbers,
        channels=channels,
        gain_mode=GainMode(arguments.gain_mode),
        peak_config=PeakFindingConfig(),
        fail_fast=arguments.fail_fast,
    )

    figure, _ = plot_channel_gains(result)

    arguments.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        arguments.output,
        dpi=160,
        bbox_inches="tight",
    )

    print("Mean gain across channels: {:.3f}".format(result.overall_mean_gain))

    print("Successful measurements: {}".format(int(np.sum(result.measurement_counts))))

    if result.failures:
        print("Failed measurements: {}".format(len(result.failures)))

    print("Plot saved to {}".format(arguments.output))

    if arguments.show:
        plt.show()

    plt.close(figure)


if __name__ == "__main__":
    main()
