"""Tests for per-channel DAC tuning."""

from dataclasses import replace

import numpy as np
import pytest

from sipmcal.analysis_led.dac_tuner import (
    apply_dac_tuning,
    calculate_dac_tuning,
    format_dac_tuning_table,
    get_adjustment_range,
)
from sipmcal.analysis_led.results import ChannelGainResult


def make_gain_result():
    """Return gains below, at and above the target."""

    return ChannelGainResult(
        run_numbers=[1],
        channels=[0, 1, 2],
        gains=[
            [90.0, 100.0, 110.0],
        ],
    )


def test_dac_tuning_calculates_relative_corrections():
    current = np.full(
        64,
        100,
        dtype=np.int64,
    )

    result = calculate_dac_tuning(
        gain_result=make_gain_result(),
        current_adjustments=current,
        gain_bias_slope=20.0,
        adjustment_range=4.5,
    )

    assert result.target_gain == pytest.approx(100.0)
    assert result.common_dac_offset == 0

    np.testing.assert_array_equal(
        result.relative_dac_changes,
        np.array([28, 0, -28]),
    )

    np.testing.assert_array_equal(
        result.corrected_dac_values,
        np.array([128, 100, 72]),
    )


def test_dac_tuning_shifts_baseline_to_avoid_clipping():
    current = np.full(
        64,
        255,
        dtype=np.int64,
    )

    result = calculate_dac_tuning(
        gain_result=make_gain_result(),
        current_adjustments=current,
        gain_bias_slope=20.0,
        adjustment_range=4.5,
        shift_dac_baseline=True,
    )

    assert result.common_dac_offset == -28

    np.testing.assert_array_equal(
        result.relative_dac_changes,
        np.array([28, 0, -28]),
    )

    np.testing.assert_array_equal(
        result.requested_dac_changes,
        np.array([0, -28, -56]),
    )

    np.testing.assert_array_equal(
        result.corrected_dac_values,
        np.array([255, 227, 199]),
    )

    assert not np.any(result.clipped)

    # Unmeasured channels receive only the common offset.
    np.testing.assert_array_equal(
        result.corrected_adjustments[3:],
        np.full(61, 227),
    )

    assert result.recommended_global_bias_change == pytest.approx(28.0 * 4.5 / 255.0)


def test_dac_tuning_without_baseline_shift_clips():
    current = np.full(
        64,
        255,
        dtype=np.int64,
    )

    result = calculate_dac_tuning(
        gain_result=make_gain_result(),
        current_adjustments=current,
        gain_bias_slope=20.0,
        adjustment_range=4.5,
        shift_dac_baseline=False,
    )

    assert result.common_dac_offset == 0

    np.testing.assert_array_equal(
        result.corrected_dac_values,
        np.array([255, 255, 227]),
    )

    np.testing.assert_array_equal(
        result.clipped,
        np.array([True, False, False]),
    )


def test_dac_tuning_uses_explicit_target_gain():
    current = np.full(
        64,
        100,
        dtype=np.int64,
    )

    result = calculate_dac_tuning(
        gain_result=make_gain_result(),
        current_adjustments=current,
        gain_bias_slope=20.0,
        adjustment_range=4.5,
        target_gain=110.0,
    )

    assert result.target_gain == pytest.approx(110.0)


@pytest.mark.parametrize(
    "slope",
    [0.0, -1.0, np.nan],
)
def test_dac_tuning_rejects_invalid_slope(slope):
    with pytest.raises(ValueError):
        calculate_dac_tuning(
            gain_result=make_gain_result(),
            current_adjustments=np.full(64, 100),
            gain_bias_slope=slope,
            adjustment_range=4.5,
        )


@pytest.mark.parametrize(
    "adjustment_range",
    [0.0, -4.5, np.nan],
)
def test_dac_tuning_rejects_invalid_range(
    adjustment_range,
):
    with pytest.raises(ValueError):
        calculate_dac_tuning(
            gain_result=make_gain_result(),
            current_adjustments=np.full(64, 100),
            gain_bias_slope=20.0,
            adjustment_range=adjustment_range,
        )


def test_dac_tuning_rejects_unachievable_span():
    gain_result = ChannelGainResult(
        run_numbers=[1],
        channels=[0, 1],
        gains=[[0.0, 1000.0]],
    )

    with pytest.raises(
        ValueError,
        match="cannot all fit",
    ):
        calculate_dac_tuning(
            gain_result=gain_result,
            current_adjustments=np.full(64, 128),
            gain_bias_slope=1.0,
            adjustment_range=4.5,
        )


def test_get_adjustment_range(config_data):
    assert get_adjustment_range(config_data) == pytest.approx(4.5)


def test_get_adjustment_range_rejects_disabled(
    config_data,
):
    disabled_config = replace(
        config_data,
        additional_settings={
            "HV_Adjust_Range": "DISABLED",
        },
    )

    with pytest.raises(
        ValueError,
        match="disabled",
    ):
        get_adjustment_range(disabled_config)


def test_get_adjustment_range_rejects_missing_setting(
    config_data,
):
    incomplete_config = replace(
        config_data,
        additional_settings={},
    )

    with pytest.raises(
        ValueError,
        match="does not contain",
    ):
        get_adjustment_range(incomplete_config)


def test_apply_dac_tuning_does_not_modify_original(
    config_data,
):
    original_adjustments = config_data.hv_individual_adj.copy()

    tuning_result = calculate_dac_tuning(
        gain_result=make_gain_result(),
        current_adjustments=(config_data.hv_individual_adj),
        gain_bias_slope=20.0,
        adjustment_range=4.5,
    )

    tuned_config = apply_dac_tuning(
        config=config_data,
        tuning_result=tuning_result,
    )

    np.testing.assert_array_equal(
        config_data.hv_individual_adj,
        original_adjustments,
    )

    np.testing.assert_array_equal(
        tuned_config.hv_individual_adj,
        tuning_result.corrected_adjustments,
    )

    assert tuned_config is not config_data


def test_tuning_table_contains_summary():
    result = calculate_dac_tuning(
        gain_result=make_gain_result(),
        current_adjustments=np.full(64, 255),
        gain_bias_slope=20.0,
        adjustment_range=4.5,
    )

    table = format_dac_tuning_table(result)

    assert "Target gain" in table
    assert "Common DAC offset" in table
    assert "Recommended global HV_Vbias" in table
    assert "Clipped" in table
