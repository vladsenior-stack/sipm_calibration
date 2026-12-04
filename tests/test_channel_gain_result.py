"""Tests for multi-channel gain result structures."""

import numpy as np
import pytest

from sipmcal.analysis_led.results import (
    ChannelGainResult,
    MultiChannelGainSweepResult,
)


def test_channel_gain_result_calculates_statistics():
    result = ChannelGainResult(
        run_numbers=[1, 2, 3],
        channels=[0, 1],
        gains=[
            [10.0, 20.0],
            [12.0, np.nan],
            [14.0, 24.0],
        ],
    )

    np.testing.assert_array_equal(
        result.measurement_counts,
        np.array([3, 2]),
    )

    np.testing.assert_allclose(
        result.mean_gains,
        np.array([12.0, 22.0]),
    )

    np.testing.assert_allclose(
        result.gain_standard_deviations,
        np.array(
            [
                2.0,
                np.sqrt(8.0),
            ]
        ),
    )

    np.testing.assert_allclose(
        result.gain_standard_errors,
        np.array(
            [
                2.0 / np.sqrt(3.0),
                2.0,
            ]
        ),
    )

    assert result.overall_mean_gain == pytest.approx(17.0)


def test_channel_gain_result_handles_single_measurement():
    result = ChannelGainResult(
        run_numbers=[1],
        channels=[0, 1],
        gains=[[10.0, 20.0]],
    )

    np.testing.assert_array_equal(
        result.gain_standard_deviations,
        np.array([0.0, 0.0]),
    )

    np.testing.assert_array_equal(
        result.gain_standard_errors,
        np.array([0.0, 0.0]),
    )


def test_channel_gain_result_rejects_wrong_shape():
    with pytest.raises(
        ValueError,
        match="Expected gains shape",
    ):
        ChannelGainResult(
            run_numbers=[1, 2],
            channels=[0, 1],
            gains=[[10.0, 20.0]],
        )


def test_channel_gain_result_rejects_duplicate_channels():
    with pytest.raises(
        ValueError,
        match="cannot contain duplicates",
    ):
        ChannelGainResult(
            run_numbers=[1],
            channels=[0, 0],
            gains=[[10.0, 20.0]],
        )


def test_multi_channel_sweep_orders_channels(
    gain_sweep_result_factory,
):
    result = MultiChannelGainSweepResult(
        channel_results={
            5: gain_sweep_result_factory(
                channel=5,
                slope=15.0,
            ),
            1: gain_sweep_result_factory(
                channel=1,
                slope=11.0,
            ),
        }
    )

    np.testing.assert_array_equal(
        result.channels,
        np.array([1, 5]),
    )

    np.testing.assert_allclose(
        result.slopes,
        np.array([11.0, 15.0]),
    )


def test_multi_channel_sweep_rejects_channel_mismatch(
    gain_sweep_result_factory,
):
    with pytest.raises(
        ValueError,
        match="belongs to channel",
    ):
        MultiChannelGainSweepResult(
            channel_results={
                2: gain_sweep_result_factory(channel=3),
            }
        )
