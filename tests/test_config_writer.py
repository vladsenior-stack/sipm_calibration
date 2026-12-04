import numpy as np
import pytest
from pathlib import Path
import os

from sipmcal.io import write_config, read_config
from sipmcal import ConfigData
from sipmcal.templates import default_config_template

TEST_DATA_DIRECTORY = Path(__file__).parent / "data" / "sample_config_data"


def test_write_config_writes_config_file(tmp_path):

    adjustments = np.zeros(64, dtype=np.int64)
    adjustments[27] = 128
    adjustments[61] = 140

    config = ConfigData(
        trigger_logic="OR64",
        td_coarse_threshold=350,
        high_gain=50,
        low_gain=30,
        high_shape_time=87.5,
        low_shape_time=87.5,
        hold_delay=100,
        hv_bias=42.0,
        hv_individual_adj=adjustments,
    )

    output = tmp_path / "Auto_Config.txt"

    with default_config_template() as template_path:
        write_config(
            config=config,
            template_path=template_path,
            output_path=output,
        )

    assert output.is_file()


def test_write_config_file_can_read_config(tmp_path):

    adjustments = np.zeros(64, dtype=np.int64)
    adjustments[27] = 128
    adjustments[61] = 140

    config = ConfigData(
        trigger_logic="AND2_32",
        td_coarse_threshold=350,
        high_gain=20,
        low_gain=30,
        high_shape_time=32,
        low_shape_time=32,
        hold_delay=200,
        hv_bias=41.0,
        hv_individual_adj=adjustments,
    )

    output = tmp_path / "Auto_Config.txt"

    with default_config_template() as template_path:
        write_config(
            config=config,
            template_path=template_path,
            output_path=output,
        )

    config_valid = read_config(
        path=TEST_DATA_DIRECTORY / "Run181_Info.txt",
    )

    config_generated = read_config(
        path=output,
    )

    assert config_valid.td_coarse_threshold == config_generated.td_coarse_threshold
    assert config_valid.high_gain != config_generated.high_gain
    assert config_valid.hv_bias == 42.0 and config_generated.hv_bias == 41.0


def test_write_config_additional_settings_can_read_config(tmp_path):

    adjustments = np.zeros(64, dtype=np.int64)

    config = ConfigData(
        trigger_logic="OR64",
        td_coarse_threshold=350,
        high_gain=50,
        low_gain=30,
        high_shape_time=87.5,
        low_shape_time=87.5,
        hold_delay=100,
        hv_bias=42.0,
        hv_individual_adj=adjustments,
        additional_settings={
            "AcquisitionMode": "SPECT_TIMING",
            "StopRunMode": "PRESET_TIME",
            "PresetTime": "100",
            "OF_RunInfo": "1",
            "OF_SpectHisto": "0",
            "OF_ListCSV": "1",
            "EHistoNbin": "4K",
        },
    )

    output = tmp_path / "Auto_Config.txt"

    with default_config_template() as template_path:
        write_config(
            config=config,
            template_path=template_path,
            output_path=output,
        )

    config_generated = read_config(
        path=output,
        additional_setting_names=config.additional_settings.keys(),
    )

    additional_config = config_generated.additional_settings

    assert additional_config["AcquisitionMode"] == "SPECT_TIMING"

    assert additional_config["OF_RunInfo"] == "1"
    assert additional_config["PresetTime"] == "100"

    assert additional_config == config.additional_settings
