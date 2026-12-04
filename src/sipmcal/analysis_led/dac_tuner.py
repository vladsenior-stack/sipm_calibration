"""Calculate per-channel SiPM DAC corrections."""

from dataclasses import replace
from typing import Optional, Sequence

import numpy as np

from sipmcal.analysis_led.results import (
    ChannelGainResult,
    DacTuningResult,
)
from sipmcal.data_format import ConfigData


DAC_MAXIMUM = 255


def calculate_dac_tuning(
    gain_result: ChannelGainResult,
    current_adjustments: Sequence[int],
    gain_bias_slope: float,
    adjustment_range: float,
    target_gain: Optional[float] = None,
    shift_dac_baseline: bool = True,
) -> DacTuningResult:
    """Calculate DAC settings that equalize channel gains.

    A common DAC offset is applied when necessary to keep all
    corrected values inside the hardware range 0--255. The
    corresponding global-bias compensation is included in the
    returned result.

    Parameters
    ----------
    gain_result:
        Measured per-channel gains.
    current_adjustments:
        Current 0--255 individual DAC settings for all channels.
    gain_bias_slope:
        Average d(gain)/d(effective bias), in gain units per volt.
    adjustment_range:
        Full individual adjustment range in volts.
    target_gain:
        Desired common gain. The mean channel gain is used when
        omitted.
    shift_dac_baseline:
        Shift every channel by a common DAC offset when required
        to avoid clipping.
    """
    if not np.isfinite(gain_bias_slope):
        raise ValueError("Gain-bias slope must be finite")

    if gain_bias_slope <= 0:
        raise ValueError("Gain-bias slope must be positive")

    if not np.isfinite(adjustment_range):
        raise ValueError("Adjustment range must be finite")

    if adjustment_range <= 0:
        raise ValueError("Adjustment range must be positive")

    current_dac_values = np.asarray(
        current_adjustments,
        dtype=np.int64,
    )

    if current_dac_values.ndim != 1:
        raise ValueError("Current DAC adjustments must be one-dimensional")

    if np.any(current_dac_values < 0):
        raise ValueError("DAC settings cannot be negative")

    if np.any(current_dac_values > DAC_MAXIMUM):
        raise ValueError("DAC settings cannot exceed 255")

    mean_gains = gain_result.mean_gains
    valid = np.isfinite(mean_gains)

    channels = gain_result.channels[valid]
    measured_gains = mean_gains[valid]

    if len(channels) == 0:
        raise ValueError("No valid channel gains are available")

    if np.max(channels) >= len(current_dac_values):
        raise ValueError("A measured channel has no corresponding DAC setting")

    if target_gain is None:
        selected_target_gain = float(np.mean(measured_gains))
    else:
        selected_target_gain = float(target_gain)

    if not np.isfinite(selected_target_gain):
        raise ValueError("Target gain must be finite")

    # Convert the required gain correction into a voltage change.
    voltage_corrections = (selected_target_gain - measured_gains) / gain_bias_slope

    # One DAC count changes the effective bias by:
    #
    #     adjustment_range / 255
    #
    ideal_dac_changes = voltage_corrections * DAC_MAXIMUM / adjustment_range

    # Per-channel corrections before applying a common offset.
    relative_dac_changes = np.rint(ideal_dac_changes).astype(np.int64)

    # Create a full correction array. Channels without a valid gain
    # measurement receive no relative correction.
    relative_changes_all = np.zeros_like(
        current_dac_values,
        dtype=np.int64,
    )

    relative_changes_all[channels] = relative_dac_changes

    # Proposed values before shifting the common DAC baseline.
    unshifted_dac_values = current_dac_values + relative_changes_all

    common_dac_offset = 0

    if shift_dac_baseline:
        # For every channel:
        #
        #     0 <= unshifted_value + common_offset <= 255
        #
        # Find the intersection of the allowed offset ranges.
        minimum_common_offset = int(np.max(-unshifted_dac_values))

        maximum_common_offset = int(np.min(DAC_MAXIMUM - unshifted_dac_values))

        if minimum_common_offset > maximum_common_offset:
            required_span = int(
                np.max(unshifted_dac_values) - np.min(unshifted_dac_values)
            )

            raise ValueError(
                "The requested DAC corrections span {} counts. "
                "They cannot all fit inside the 0--255 range "
                "using a common offset.".format(required_span)
            )

        # Choose the allowed common offset closest to zero.
        common_dac_offset = int(
            np.clip(
                0,
                minimum_common_offset,
                maximum_common_offset,
            )
        )

    requested_dac_values_all = unshifted_dac_values + common_dac_offset

    # Keep clipping as a final hardware-safety check.
    corrected_adjustments = np.clip(
        requested_dac_values_all,
        0,
        DAC_MAXIMUM,
    ).astype(np.int64)

    clipped_all = requested_dac_values_all != corrected_adjustments

    original_dac_values = current_dac_values[channels]

    corrected_dac_values = corrected_adjustments[channels]

    # Total requested change includes the common offset.
    requested_dac_changes = relative_dac_changes + common_dac_offset

    applied_dac_changes = corrected_dac_values - original_dac_values

    clipped = clipped_all[channels]

    # A negative common DAC offset lowers every effective channel
    # bias. This global HV change compensates for that shift.
    recommended_global_bias_change = -common_dac_offset * adjustment_range / DAC_MAXIMUM

    return DacTuningResult(
        channels=channels,
        measured_gains=measured_gains,
        target_gain=selected_target_gain,
        gain_bias_slope=float(gain_bias_slope),
        adjustment_range=float(adjustment_range),
        voltage_corrections=voltage_corrections,
        ideal_dac_changes=ideal_dac_changes,
        relative_dac_changes=relative_dac_changes,
        common_dac_offset=common_dac_offset,
        recommended_global_bias_change=(recommended_global_bias_change),
        requested_dac_changes=requested_dac_changes,
        applied_dac_changes=applied_dac_changes,
        original_dac_values=original_dac_values,
        corrected_dac_values=corrected_dac_values,
        corrected_adjustments=corrected_adjustments,
        clipped=clipped,
    )


def get_adjustment_range(
    config: ConfigData,
) -> float:
    """Extract HV_Adjust_Range from a parsed configuration."""

    try:
        setting = config.additional_settings["HV_Adjust_Range"]
    except KeyError as error:
        raise ValueError(
            "ConfigData does not contain HV_Adjust_Range. "
            "Request it when calling read_config()."
        ) from error

    if setting.upper() == "DISABLED":
        raise ValueError("Individual HV adjustment is disabled")

    try:
        adjustment_range = float(setting)
    except ValueError as error:
        raise ValueError("Invalid HV_Adjust_Range: {!r}".format(setting)) from error

    if adjustment_range <= 0:
        raise ValueError("HV_Adjust_Range must be positive")

    return adjustment_range


def apply_dac_tuning(
    config: ConfigData,
    tuning_result: DacTuningResult,
) -> ConfigData:
    """Create a new ConfigData with corrected DAC values."""

    if len(config.hv_individual_adj) != len(tuning_result.corrected_adjustments):
        raise ValueError(
            "Configuration and tuning result have different " "numbers of channels"
        )

    return replace(
        config,
        hv_individual_adj=(tuning_result.corrected_adjustments.copy()),
        additional_settings=dict(config.additional_settings),
    )


def format_dac_tuning_table(
    result: DacTuningResult,
) -> str:
    """Format DAC corrections for terminal output."""

    lines = [
        (
            "Target gain: {:.3f}, slope: {:.3f} gain/V, " "adjustment range: {:.3f} V"
        ).format(
            result.target_gain,
            result.gain_bias_slope,
            result.adjustment_range,
        ),
        ("Common DAC offset applied to all channels: {:+d}").format(
            result.common_dac_offset
        ),
        ("Recommended global HV_Vbias change: {:+.4f} V").format(
            result.recommended_global_bias_change
        ),
        "",
        (
            " Ch |    Gain | Delta V | Old | Relative | "
            "Requested | Applied | New | Clipped"
        ),
        (
            "----+---------+---------+-----+----------+"
            "-----------+---------+-----+--------"
        ),
    ]

    for index, channel in enumerate(result.channels):
        lines.append(
            (
                "{:3d} | {:7.2f} | {:+7.4f} | {:3d} | "
                "{:+8d} | {:+9d} | {:+7d} | {:3d} | {}"
            ).format(
                int(channel),
                result.measured_gains[index],
                result.voltage_corrections[index],
                result.original_dac_values[index],
                result.relative_dac_changes[index],
                result.requested_dac_changes[index],
                result.applied_dac_changes[index],
                result.corrected_dac_values[index],
                ("yes" if result.clipped[index] else "no"),
            )
        )

    return "\n".join(lines)
