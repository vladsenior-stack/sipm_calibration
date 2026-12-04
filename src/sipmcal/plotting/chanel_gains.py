"""Plot mean gain by SiPM channel."""

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from sipmcal.analysis_led.results import ChannelGainResult


def plot_channel_gains(
    result: ChannelGainResult,
    axis: Optional[Axes] = None,
) -> Tuple[Figure, Axes]:
    """Plot the mean gain and uncertainty for each channel."""

    if axis is None:
        figure, axis = plt.subplots(figsize=(11, 6))
    else:
        figure = axis.figure

    mean_gains = result.mean_gains
    standard_errors = result.gain_standard_errors

    valid = np.isfinite(mean_gains)

    if not np.any(valid):
        raise ValueError("There are no valid channel gains to plot")

    axis.errorbar(
        result.channels[valid],
        mean_gains[valid],
        yerr=standard_errors[valid],
        fmt="o",
        markersize=5,
        capsize=3,
        color="tab:blue",
        ecolor="tab:blue",
        label="Mean channel gain",
    )

    axis.axhline(
        result.overall_mean_gain,
        color="tab:red",
        linestyle="--",
        linewidth=1.5,
        label=("Channel mean = {:.2f}".format(result.overall_mean_gain)),
    )

    axis.set_xlabel("Channel")
    axis.set_ylabel("Gain [ADC bins / photoelectron]")
    axis.set_title("LED gain by channel")
    axis.grid(alpha=0.25)
    axis.legend()

    axis.xaxis.set_major_locator(MaxNLocator(integer=True))

    figure.tight_layout()

    return figure, axis
