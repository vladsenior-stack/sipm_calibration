import numpy as np
import pytest
from pathlib import Path

#from sipmcal import HistogramData
from sipmcal.io import sync_backup


TEST_DATA_DIRECTORY = Path(__file__).parent / "data" / "sample_histograms_data"


def test_sync_backup_connection():


    error_catcher = sync_backup(
        local_path = "/home/vlad/Documents/KRANOS/sipm_calibration/tests/data/test_connection.txt",
        cloud_path = "/KRANOSDoc/Data/Configurations/"
    )

    assert error_catcher == True

    
