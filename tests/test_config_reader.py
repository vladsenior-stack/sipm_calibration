import numpy as np
import pytest
from pathlib import Path

from sipmcal.io import read_config


TEST_DATA_DIRECTORY = Path(__file__).parent / "data" / "sample_config_data"


def test_read_config_reads_config_file():

    config = read_config(
        path=TEST_DATA_DIRECTORY / "Run181_Info.txt",
    )

    assert config.trigger_logic == "OR64"
    assert config.td_coarse_threshold == 350.0

    assert config.high_gain == 50
    assert config.low_gain == 30

    assert config.high_shape_time == 87.5
    assert config.low_shape_time == 87.5
    assert config.hold_delay == 100

    # Board-specific HV_Vbias[0] overrides the global value.
    assert config.hv_bias == 42.0

    assert isinstance(config.hv_individual_adj, np.ndarray)

    assert config.hv_individual_adj.dtype == np.int64
    assert config.hv_individual_adj.shape == (64,)

    expected_adjustments = np.zeros(64, dtype=np.int64)
    expected_adjustments[27] = 255
    expected_adjustments[61] = 255

    np.testing.assert_array_equal(
        config.hv_individual_adj,
        expected_adjustments,
    )
