import numpy as np
import pytest

from sipmcal import HistogramData, EventData, ConfigData


def test_valid_histogram_is_created():

    histogram = HistogramData(
        channel=3,
        bin_center=[0, 1, 2],
        counts=[10, 25, 8],
    )

    assert histogram.channel == 3
    assert isinstance(histogram.bin_center, np.ndarray)
    assert isinstance(histogram.counts, np.ndarray)

    assert histogram.bin_center.dtype == np.int64
    assert histogram.counts.dtype == np.int64

    np.testing.assert_array_equal(
        histogram.bin_center,
        np.array([0, 1, 2]),
    )

    np.testing.assert_array_equal(
        histogram.counts,
        np.array([10, 25, 8]),
    )


def test_valid_event_data_is_created():

    event_data = EventData(
        time_stamp=[0.1, 0.1, 0.2],
        trigger_ID=[1, 1, 2],
        board_ID=[5202, 5202, 5202],
        num_hits=[2, 2, 1],
        channel_mask=[0x3, 0x3, 0x4],
        channel_id=[0, 1, 2],
        data_type=[0x1, 0x1, 0x1],
        low_gain=[100, 110, 120],
        high_gain=[1000, 1100, 1200],
    )

    assert isinstance(event_data.time_stamp, np.ndarray)
    assert isinstance(event_data.trigger_ID, np.ndarray)
    assert isinstance(event_data.board_ID, np.ndarray)
    assert isinstance(event_data.num_hits, np.ndarray)
    assert isinstance(event_data.channel_mask, np.ndarray)
    assert isinstance(event_data.channel_id, np.ndarray)
    assert isinstance(event_data.data_type, np.ndarray)
    assert isinstance(event_data.low_gain, np.ndarray)
    assert isinstance(event_data.high_gain, np.ndarray)

    assert event_data.time_stamp.dtype == np.float64
    assert event_data.trigger_ID.dtype == np.int64
    assert event_data.board_ID.dtype == np.int64
    assert event_data.num_hits.dtype == np.int64
    assert event_data.channel_mask.dtype == np.int64
    assert event_data.channel_id.dtype == np.int64
    assert event_data.data_type.dtype == np.int64
    assert event_data.low_gain.dtype == np.int64
    assert event_data.high_gain.dtype == np.int64

    np.testing.assert_array_equal(
        event_data.time_stamp,
        np.array([0.1, 0.1, 0.2]),
    )

    np.testing.assert_array_equal(
        event_data.trigger_ID,
        np.array([1, 1, 2]),
    )

    np.testing.assert_array_equal(
        event_data.board_ID,
        np.array([5202, 5202, 5202]),
    )

    np.testing.assert_array_equal(
        event_data.num_hits,
        np.array([2, 2, 1]),
    )

    np.testing.assert_array_equal(
        event_data.channel_mask,
        np.array([0x3, 0x3, 0x4]),
    )

    np.testing.assert_array_equal(
        event_data.channel_id,
        np.array([0, 1, 2]),
    )

    np.testing.assert_array_equal(
        event_data.data_type,
        np.array([0x1, 0x1, 0x1]),
    )

    np.testing.assert_array_equal(
        event_data.low_gain,
        np.array([100, 110, 120]),
    )

    np.testing.assert_array_equal(
        event_data.high_gain,
        np.array([1000, 1100, 1200]),
    )


def test_valid_config_data_is_created():

    hv_adjustments = np.zeros(64, dtype=np.int64)
    hv_adjustments[27] = 255
    hv_adjustments[61] = 255

    config_data = ConfigData(
        trigger_logic="OR64",
        td_coarse_threshold=350.0,
        high_gain=50,
        low_gain=30,
        high_shape_time=87.5,
        low_shape_time=87.5,
        hold_delay=100,
        hv_bias=42.0,
        hv_individual_adj=hv_adjustments,
    )

    assert config_data.trigger_logic == "OR64"

    assert isinstance(
        config_data.td_coarse_threshold,
        np.float64,
    )
    assert isinstance(config_data.high_gain, np.int64)
    assert isinstance(config_data.low_gain, np.int64)
    assert isinstance(
        config_data.high_shape_time,
        np.float64,
    )
    assert isinstance(
        config_data.low_shape_time,
        np.float64,
    )
    assert isinstance(config_data.hold_delay, np.int64)
    assert isinstance(config_data.hv_bias, np.float64)
    assert isinstance(
        config_data.hv_individual_adj,
        np.ndarray,
    )

    assert config_data.hv_individual_adj.dtype == np.int64
    assert config_data.hv_individual_adj.shape == (64,)

    assert config_data.td_coarse_threshold == 350.0
    assert config_data.high_gain == 50
    assert config_data.low_gain == 30
    assert config_data.high_shape_time == 87.5
    assert config_data.low_shape_time == 87.5
    assert config_data.hold_delay == 100
    assert config_data.hv_bias == 42.0

    expected_adjustments = np.zeros(
        64,
        dtype=np.int64,
    )
    expected_adjustments[27] = 255
    expected_adjustments[61] = 255

    np.testing.assert_array_equal(
        config_data.hv_individual_adj,
        expected_adjustments,
    )
