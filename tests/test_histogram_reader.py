import numpy as np
import pytest
from pathlib import Path

from sipmcal import HistogramData
from sipmcal.io import GainMode, read_histograms


TEST_DATA_DIRECTORY = Path(__file__).parent / "data" / "sample_histograms_data"


def test_read_histogram_reads_data_file():

    histograms = read_histograms(
        path=TEST_DATA_DIRECTORY,
        run_number=43,
        gain_mode=GainMode.HIGH,
        board_number=0,
    )

    assert len(histograms) == 2
    np.testing.assert_array_equal(histograms[0].counts, [10, 15, 20])
    np.testing.assert_array_equal(histograms[0].bin_center, [0, 1, 2])
