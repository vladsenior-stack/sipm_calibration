import pytest

from sipmcal.analysis_led import (
    LedAnalysisConfig,
    PeakFindingConfig,
)


def test_default_peak_finding_config_is_created():

    config = PeakFindingConfig()

    assert config.initial_smoothing_window == 20
    assert config.final_smoothing_window == 2
    assert config.initial_peak_minimum_height == 30.0
    assert config.initial_peak_minimum_distance == 30
    assert config.final_peak_minimum_height == 30.0
    assert config.initial_search_minimum_bin == 270
    assert config.initial_search_maximum_bin == 7000
    assert config.spacing_search_minimum_bin == 255
    assert config.spacing_search_maximum_bin == 7000
    assert config.peak_distance_divisor == 1.5
    assert config.spacing_outlier_mad_threshold == 3.5


def test_peak_finding_config_can_be_customized():

    config = PeakFindingConfig(
        initial_smoothing_window=15,
        final_smoothing_window=3,
        final_peak_minimum_height=45.0,
        spacing_outlier_mad_threshold=None,
    )

    assert config.initial_smoothing_window == 15
    assert config.final_smoothing_window == 3
    assert config.final_peak_minimum_height == 45.0
    assert config.spacing_outlier_mad_threshold is None


def test_invalid_smoothing_window_raises_error():

    with pytest.raises(
        ValueError,
        match="Initial smoothing window must be positive",
    ):
        PeakFindingConfig(
            initial_smoothing_window=0,
        )


def test_invalid_search_range_raises_error():

    with pytest.raises(
        ValueError,
        match="Initial search maximum bin",
    ):
        PeakFindingConfig(
            initial_search_minimum_bin=7000,
            initial_search_maximum_bin=270,
        )


def test_led_analysis_config_contains_peak_configuration():

    config = LedAnalysisConfig()

    assert isinstance(
        config.peak_finding,
        PeakFindingConfig,
    )
