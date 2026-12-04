"""Plot gain-versus-bias slope by SiPM channel."""

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sipmcal.analysis_led.results import (
    MultiChannelGainSweepResult,
)


def plot_gain_sweep_channel_sweep(
    result: MultiChannelGainSweepResult,
    axis: Optional[Axes] = None,
) -> Tuple[Figure, Axes]:
    """Plot fitted gain-versus-bias slope for each channel."""

    if len(result.channel_results) == 0:
        raise ValueError("There are no successful channel results to plot")

    if axis is None:
        figure, axis = plt.subplots(figsize=(10, 6))
    else:
        figure = axis.figure

    channels = result.channels
    slopes = result.slopes
    uncertainties = result.slope_uncertainties

    axis.errorbar(
        channels,
        slopes,
        yerr=uncertainties,
        fmt="o",
        markersize=5,
        capsize=3,
        color="tab:blue",
        ecolor="tab:blue",
        label="Channel fit",
    )

    finite_slopes = slopes[np.isfinite(slopes)]

    if len(finite_slopes) > 0:
        mean_slope = float(np.mean(finite_slopes))

        axis.axhline(
            mean_slope,
            color="tab:red",
            linestyle="--",
            linewidth=1.5,
            label="Mean = {:.3f}".format(mean_slope),
        )

    axis.set_xlabel("Channel")
    axis.set_ylabel("Gain-versus-bias slope " "[ADC bins / (photoelectron V)]")
    axis.set_title("Gain correction slope by channel")
    axis.grid(alpha=0.25)
    axis.legend()

    figure.tight_layout()

    return figure, axis
