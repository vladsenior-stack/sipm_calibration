"""Diagnostic plotting for gain-versus-bias sweeps."""

from typing import Optional, Tuple
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sipmcal.analysis_led.results import GainSweepResult


AxesPair = Tuple[Axes, Axes]


def plot_gain_sweep(
    result: GainSweepResult,
    axes: Optional[AxesPair] = None,
    max_bias_legend_entries: int = 6,
) -> Tuple[Figure, AxesPair]:
    """Plot gain measurements, linear fit and residuals."""

    if axes is None:
        figure, created_axes = plt.subplots(
            nrows=2,
            ncols=1,
            sharex=True,
            figsize=(9, 7),
            gridspec_kw={
                "height_ratios": [3, 1],
            },
            constrained_layout=True,
        )

        gain_axis = created_axes[0]
        residual_axis = created_axes[1]
    else:
        gain_axis, residual_axis = axes
        figure = gain_axis.figure

    for global_bias in np.unique(result.global_biases):
        selection = np.isclose(
            result.global_biases,
            global_bias,
        )

        gain_axis.scatter(
            result.effective_biases[selection],
            result.gains[selection],
            alpha=0.55,
            s=35,
            label="Individual runs, Vbias = {:g} V".format(global_bias),
        )

    gain_axis.errorbar(
        result.bias_points,
        result.mean_gains,
        yerr=result.gain_standard_deviations,
        fmt="o",
        color="black",
        capsize=4,
        label="Mean ± standard deviation",
        zorder=3,
    )

    fit_biases = np.linspace(
        np.min(result.bias_points),
        np.max(result.bias_points),
        200,
    )

    gain_axis.plot(
        fit_biases,
        result.fit.predict(fit_biases),
        color="crimson",
        linewidth=1.8,
        label="Linear fit",
    )

    gain_axis.set_ylabel("Gain [ADC bins/photoelectron]")
    gain_axis.set_title("Channel {} gain-versus-bias sweep".format(result.channel))
    gain_axis.grid(alpha=0.25)
    _set_condensed_gain_legend(
        axis=gain_axis,
        max_bias_entries=max_bias_legend_entries,
    )

    fit_text = (
        "slope = {:.3f} ± {:.3f} ADC bins/(p.e. V)\n"
        "intercept = {:.3f}\n"
        "$R^2$ = {:.4f}"
    ).format(
        result.fit.slope,
        result.fit.slope_uncertainty,
        result.fit.intercept,
        result.fit.r_squared,
    )

    gain_axis.text(
        0.97,
        0.04,
        fit_text,
        transform=gain_axis.transAxes,
        verticalalignment="bottom",
        horizontalalignment="right",
        bbox={
            "boxstyle": "round",
            "facecolor": "white",
            "edgecolor": "black",
            "alpha": 0.85,
        },
    )

    residuals = result.mean_gains - result.fit.predict(result.bias_points)

    residual_axis.errorbar(
        result.bias_points,
        residuals,
        yerr=result.gain_standard_deviations,
        fmt="o",
        color="black",
        capsize=4,
    )

    residual_axis.axhline(
        0.0,
        color="crimson",
        linestyle="--",
        linewidth=1.0,
    )

    residual_axis.set_xlabel("Estimated effective bias [V]")
    residual_axis.set_ylabel("Residual")
    residual_axis.grid(alpha=0.25)

    return figure, (gain_axis, residual_axis)


def _set_condensed_gain_legend(
    axis: Axes,
    max_bias_entries: int = 6,
) -> None:
    """Create a compact legend when many bias values are present."""

    if max_bias_entries < 2:
        raise ValueError("At least two bias legend entries must be allowed")

    handles, labels = axis.get_legend_handles_labels()

    bias_entries = [
        (handle, label)
        for handle, label in zip(handles, labels)
        if label.startswith("Individual runs")
    ]

    other_entries = [
        (handle, label)
        for handle, label in zip(handles, labels)
        if not label.startswith("Individual runs")
    ]

    if len(bias_entries) <= max_bias_entries:
        axis.legend(
            handles=handles,
            labels=labels,
            loc="upper left",
        )
        return

    first_count = max_bias_entries // 2
    last_count = max_bias_entries - first_count

    omitted_count = len(bias_entries) - max_bias_entries

    ellipsis_entry = (
        Line2D(
            [],
            [],
            color="none",
            linestyle="none",
        ),
        "... {} intermediate bias values ...".format(omitted_count),
    )

    displayed_entries = (
        bias_entries[:first_count]
        + [ellipsis_entry]
        + bias_entries[-last_count:]
        + other_entries
    )

    displayed_handles = [entry[0] for entry in displayed_entries]
    displayed_labels = [entry[1] for entry in displayed_entries]

    axis.legend(
        handles=displayed_handles,
        labels=displayed_labels,
        loc="upper left",
    )
