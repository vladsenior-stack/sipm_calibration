#!/usr/bin/env python3

"""Run the peak finder on real histograms and save diagnostic plots."""

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt

from sipmcal.analysis_led import (
    PeakFindingConfig,
    find_photoelectron_peaks,
)
from sipmcal.data_format import HistogramData
from sipmcal.analysis_led.exceptions import PeakFindingError
from sipmcal.io import GainMode, read_histograms
from sipmcal.plotting import plot_peak_finding


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    defaults = PeakFindingConfig()

    parser = argparse.ArgumentParser(
        description=(
            "Run LED peak finding and produce one diagnostic " "plot per channel."
        )
    )

    parser.add_argument(
        "data_directory",
        type=Path,
        help="Directory containing the histogram files",
    )

    parser.add_argument(
        "--run-number",
        type=int,
        required=True,
        help="Run number to analyze",
    )

    parser.add_argument(
        "--gain-mode",
        choices=[mode.value for mode in GainMode],
        required=True,
        help="Gain mode: HG or LG",
    )

    parser.add_argument(
        "--channels",
        type=int,
        nargs="+",
        help="Channels to plot. The default is all available channels.",
    )

    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("diagnostic_plots"),
        help="Directory in which plots will be saved",
    )

    parser.add_argument(
        "--initial-height",
        type=float,
        default=defaults.initial_peak_minimum_height,
        help="Minimum height for the initial peak search",
    )

    parser.add_argument(
        "--final-height",
        type=float,
        default=defaults.final_peak_minimum_height,
        help="Minimum height for the final peak search",
    )

    parser.add_argument(
        "--initial-window",
        type=int,
        default=defaults.initial_smoothing_window,
        help="Smoothing window for the initial peak search",
    )

    parser.add_argument(
        "--final-window",
        type=int,
        default=defaults.final_smoothing_window,
        help="Smoothing window for the final peak search",
    )

    parser.add_argument(
        "--outlier-threshold",
        type=float,
        default=defaults.spacing_outlier_mad_threshold,
        help="MAD threshold used to reject abnormal spacings",
    )

    parser.add_argument(
        "--disable-outlier-rejection",
        action="store_true",
        help="Calculate gain from every detected spacing",
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display each plot in addition to saving it",
    )

    return parser.parse_args()


def main() -> None:
    """Run the diagnostic analysis."""

    arguments = parse_arguments()

    outlier_threshold = arguments.outlier_threshold

    if arguments.disable_outlier_rejection:
        outlier_threshold = None

    config = PeakFindingConfig(
        initial_smoothing_window=arguments.initial_window,
        final_smoothing_window=arguments.final_window,
        initial_peak_minimum_height=arguments.initial_height,
        final_peak_minimum_height=arguments.final_height,
        spacing_outlier_mad_threshold=outlier_threshold,
    )

    gain_mode = GainMode(arguments.gain_mode)

    histograms = read_histograms(
        path=arguments.data_directory,
        run_number=arguments.run_number,
        gain_mode=gain_mode,
    )

    histograms_by_channel = {
        histogram.channel: histogram for histogram in histograms
    }  # type: Dict[int, HistogramData]

    if arguments.channels is None:
        selected_channels = sorted(histograms_by_channel)
    else:
        selected_channels = arguments.channels

    arguments.output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    failed_channels = []  # type: List[int]

    for channel in selected_channels:
        if channel not in histograms_by_channel:
            print(
                "Channel {} was not found in run {}".format(
                    channel,
                    arguments.run_number,
                )
            )
            failed_channels.append(channel)
            continue

        histogram = histograms_by_channel[channel]

        try:
            result = find_photoelectron_peaks(
                histogram=histogram,
                config=config,
            )
        except PeakFindingError as error:
            print(
                "Channel {} could not be analyzed: {}".format(
                    channel,
                    error,
                )
            )
            failed_channels.append(channel)
            continue

        figure, _ = plot_peak_finding(
            histogram=histogram,
            result=result,
            config=config,
        )

        output_path = (
            arguments.output_directory
            / "run_{:04d}_{}_channel_{:02d}.png".format(
                arguments.run_number,
                gain_mode.value,
                channel,
            )
        )

        figure.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight",
        )

        print(
            "Channel {:02d}: gain = {:.2f}, plot = {}".format(
                channel,
                result.gain,
                output_path,
            )
        )

        if arguments.show:
            plt.show()

        plt.close(figure)

    if failed_channels:
        print("Channels without plots: {}".format(failed_channels))


if __name__ == "__main__":
    main()
