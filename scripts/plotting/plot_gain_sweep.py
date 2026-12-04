#!/usr/bin/env python3

"""Run and plot a gain-versus-effective-bias sweep."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from sipmcal.analysis_led import (
    GainSweepConfig,
    PeakFindingConfig,
    analyze_gain_sweep,
)
from sipmcal.plotting import plot_gain_sweep


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=("Calculate and plot gain versus effective bias.")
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
        "--channel",
        type=int,
        required=True,
        help="Channel to analyze",
    )

    parser.add_argument(
        "--adjustment-range-override",
        type=float,
        help=("Override the range from the Info files, " "for example 4.2"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("diagnostic_plots/gain_sweep.png"),
        help="Output plot filename",
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot after saving",
    )

    return parser.parse_args()


def main() -> None:
    """Run the gain sweep."""

    arguments = parse_arguments()

    if arguments.runs is not None:
        run_numbers = arguments.runs
    else:
        first_run, last_run = arguments.run_range

        run_numbers = list(range(first_run, last_run + 1))

    result = analyze_gain_sweep(
        path=arguments.data_directory,
        run_numbers=run_numbers,
        channel=arguments.channel,
        peak_config=PeakFindingConfig(),
        sweep_config=GainSweepConfig(
            adjustment_range_override=(arguments.adjustment_range_override)
        ),
    )

    figure, _ = plot_gain_sweep(result)

    arguments.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        arguments.output,
        dpi=160,
        bbox_inches="tight",
    )

    print(
        "Channel {} slope: {:.4f} ± {:.4f} "
        "ADC bins/(photoelectron V)".format(
            result.channel,
            result.fit.slope,
            result.fit.slope_uncertainty,
        )
    )

    print("R-squared: {:.5f}".format(result.fit.r_squared))

    print("Plot saved to {}".format(arguments.output))

    if arguments.show:
        plt.show()

    plt.close(figure)


if __name__ == "__main__":
    main()
