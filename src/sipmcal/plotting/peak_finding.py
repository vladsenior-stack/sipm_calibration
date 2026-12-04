"""Diagnostic plots for photoelectron peak finding."""

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sipmcal.analysis_led import (
    PeakFindingConfig,
    PeakFindingResult,
)
from sipmcal.data_format import HistogramData


def plot_peak_finding(
    histogram: HistogramData,
    result: PeakFindingResult,
    config: PeakFindingConfig,
    ax: Optional[Axes] = None,
) -> Tuple[Figure, Axes]:
    """Plot a histogram and its identified photoelectron peaks."""

    if histogram.channel != result.channel:
        raise ValueError(
            "Histogram channel {} does not match result channel {}".format(
                histogram.channel,
                result.channel,
            )
        )

    if ax is None:
        figure, ax = plt.subplots(
            figsize=(11, 6),
            constrained_layout=True,
        )
    else:
        figure = ax.figure

    bin_centers = np.asarray(
        histogram.bin_center,
        dtype=np.float64,
    )
    counts = np.asarray(
        histogram.counts,
        dtype=np.float64,
    )

    ax.step(
        bin_centers,
        counts,
        where="mid",
        color="midnightblue",
        linewidth=1.0,
        label="Histogram",
    )

    ax.scatter(
        result.peak_positions,
        result.peak_heights,
        marker="x",
        s=55,
        linewidth=1.8,
        color="darkorange",
        label="Detected peaks",
        zorder=3,
    )

    accepted_label_added = False
    rejected_label_added = False

    for index, spacing in enumerate(result.peak_spacings):
        start = result.peak_positions[index]
        stop = result.peak_positions[index + 1]

        line_height = 1.08 * max(
            result.peak_heights[index],
            result.peak_heights[index + 1],
        )

        if result.spacing_inlier_mask[index]:
            color = "forestgreen"
            line_style = "-"
            label = None if accepted_label_added else "Accepted spacing"
            accepted_label_added = True
        else:
            color = "crimson"
            line_style = "--"
            label = None if rejected_label_added else "Rejected spacing"
            rejected_label_added = True

        ax.hlines(
            y=line_height,
            xmin=start,
            xmax=stop,
            color=color,
            linestyle=line_style,
            linewidth=1.5,
            label=label,
        )

        ax.text(
            x=(start + stop) / 2.0,
            y=line_height,
            s="{:.1f}".format(spacing),
            color=color,
            fontsize=8,
            horizontalalignment="center",
            verticalalignment="bottom",
        )

    ax.set_xlim(
        config.spacing_search_minimum_bin,
        config.spacing_search_maximum_bin,
    )
    ax.set_ylim(bottom=0)

    ax.set_xlabel("ADC channel")
    ax.set_ylabel("Counts")

    ax.set_title(
        "Channel {}: gain = {:.2f} ADC bins/photoelectron".format(
            result.channel,
            result.gain,
        )
    )

    ax.legend()

    return figure, ax
