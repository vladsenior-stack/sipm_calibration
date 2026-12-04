"""Tests for gain-versus-effective-bias analysis."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import sipmcal.analysis_led.gain_sweeper as gain_sweeper
from sipmcal.analysis_led.exceptions import PeakFindingError
from sipmcal.analysis_led.gain_sweeper import (
    analyze_gain_sweep,
    analyze_gain_sweep_channels,
    calculate_effective_bias,
    fit_gain_vs_bias,
)
from sipmcal.data_format import HistogramData


def test_effective_bias_at_dac_255_equals_global_bias():
    result = calculate_effective_bias(
        global_bias=42.0,
        individual_adjustment=255,
        adjustment_range=4.5,
    )

    assert result == pytest.approx(42.0)


def test_effective_bias_at_dac_zero_uses_full_range():
    result = calculate_effective_bias(
        global_bias=42.0,
        individual_adjustment=0,
        adjustment_range=4.5,
    )

    assert result == pytest.approx(37.5)


def test_effective_bias_at_intermediate_dac():
    result = calculate_effective_bias(
        global_bias=42.0,
        individual_adjustment=128,
        adjustment_range=4.5,
    )

    expected = 42.0 - 4.5 * 127.0 / 255.0

    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "dac_value",
    [-1, 256],
)
def test_effective_bias_rejects_invalid_dac(dac_value):
    with pytest.raises(
        ValueError,
        match="between 0 and 255",
    ):
        calculate_effective_bias(
            global_bias=42.0,
            individual_adjustment=dac_value,
            adjustment_range=4.5,
        )


def test_effective_bias_rejects_negative_range():
    with pytest.raises(
        ValueError,
        match="cannot be negative",
    ):
        calculate_effective_bias(
            global_bias=42.0,
            individual_adjustment=100,
            adjustment_range=-4.5,
        )


def test_linear_fit_recovers_slope_and_intercept():
    result = fit_gain_vs_bias(
        effective_biases=[40.0, 41.0, 42.0, 43.0],
        gains=[85.0, 87.0, 89.0, 91.0],
    )

    assert result.slope == pytest.approx(2.0)
    assert result.intercept == pytest.approx(5.0)
    assert result.r_squared == pytest.approx(1.0)


def test_linear_fit_rejects_insufficient_points():
    with pytest.raises(
        ValueError,
        match="At least 3 points",
    ):
        fit_gain_vs_bias(
            effective_biases=[40.0, 41.0],
            gains=[10.0, 20.0],
        )


def test_linear_fit_requires_unique_bias_values():
    with pytest.raises(
        ValueError,
        match="unique bias values",
    ):
        fit_gain_vs_bias(
            effective_biases=[40.0, 40.0, 40.0],
            gains=[10.0, 11.0, 12.0],
        )


def test_linear_fit_rejects_non_finite_values():
    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        fit_gain_vs_bias(
            effective_biases=[40.0, 41.0, np.nan],
            gains=[10.0, 20.0, 30.0],
        )


def test_analyze_gain_sweep_groups_repeated_biases(
    tmp_path,
    monkeypatch,
):
    biases = {
        1: 40.0,
        2: 40.0,
        3: 41.0,
        4: 42.0,
    }

    def fake_read_config(path, **kwargs):
        run_number = int(Path(path).stem.replace("Run", "").replace("_Info", ""))

        adjustments = np.full(
            64,
            255,
            dtype=np.int64,
        )

        return SimpleNamespace(
            hv_bias=biases[run_number],
            hv_individual_adj=adjustments,
            additional_settings={
                "HV_Adjust_Range": "4.5",
            },
        )

    def fake_read_histograms(**kwargs):
        return [
            HistogramData(
                channel=3,
                bin_center=[0],
                counts=[1],
            )
        ]

    peak_results = iter(
        [
            SimpleNamespace(gain=10.0),
            SimpleNamespace(gain=12.0),
            SimpleNamespace(gain=20.0),
            SimpleNamespace(gain=30.0),
        ]
    )

    def fake_find_peaks(**kwargs):
        return next(peak_results)

    monkeypatch.setattr(
        gain_sweeper,
        "read_config",
        fake_read_config,
    )
    monkeypatch.setattr(
        gain_sweeper,
        "read_histograms",
        fake_read_histograms,
    )
    monkeypatch.setattr(
        gain_sweeper,
        "find_photoelectron_peaks",
        fake_find_peaks,
    )

    result = analyze_gain_sweep(
        path=tmp_path,
        run_numbers=[1, 2, 3, 4],
        channel=3,
    )

    np.testing.assert_allclose(
        result.bias_points,
        np.array([40.0, 41.0, 42.0]),
    )

    np.testing.assert_allclose(
        result.mean_gains,
        np.array([11.0, 20.0, 30.0]),
    )

    np.testing.assert_array_equal(
        result.measurement_counts,
        np.array([2, 1, 1]),
    )

    assert result.gain_standard_deviations[0] == (pytest.approx(np.sqrt(2.0)))

    assert result.gain_standard_errors[0] == (pytest.approx(1.0))


def test_analyze_gain_sweep_adds_run_and_channel_context_on_peak_finding_error(
    tmp_path,
    monkeypatch,
):
    adjustments = np.full(
        64,
        255,
        dtype=np.int64,
    )

    monkeypatch.setattr(
        gain_sweeper,
        "read_config",
        lambda **kwargs: SimpleNamespace(
            hv_bias=42.0,
            hv_individual_adj=adjustments,
            additional_settings={
                "HV_Adjust_Range": "4.5",
            },
        ),
    )

    monkeypatch.setattr(
        gain_sweeper,
        "read_histograms",
        lambda **kwargs: [
            HistogramData(
                channel=4,
                bin_center=[0],
                counts=[1],
            )
        ],
    )

    def fail_peak_finding(**kwargs):
        raise PeakFindingError("No suitable peaks")

    monkeypatch.setattr(
        gain_sweeper,
        "find_photoelectron_peaks",
        fail_peak_finding,
    )

    with pytest.raises(
        PeakFindingError,
        match="run 1, channel 4",
    ):
        analyze_gain_sweep(
            path=tmp_path,
            run_numbers=[1, 2, 3],
            channel=4,
        )


def test_multi_channel_analysis_records_failure(
    tmp_path,
    monkeypatch,
    gain_sweep_result_factory,
):
    received_runs = []

    def fake_analyze_gain_sweep(run_numbers, channel, **kwargs):
        received_runs.append(list(run_numbers))

        if channel == 2:
            raise PeakFindingError("Peak fit failed")

        return gain_sweep_result_factory(channel=channel)

    monkeypatch.setattr(
        gain_sweeper,
        "analyze_gain_sweep",
        fake_analyze_gain_sweep,
    )

    result = analyze_gain_sweep_channels(
        path=tmp_path,
        run_numbers=(run_number for run_number in [10, 11, 12]),
        channels=[0, 2],
    )

    assert list(result.channel_results) == [0]
    assert 2 in result.failed_channels

    assert received_runs == [
        [10, 11, 12],
        [10, 11, 12],
    ]


def test_multi_channel_analysis_can_fail_fast(
    tmp_path,
    monkeypatch,
):
    def fake_analyze_gain_sweep(**kwargs):
        raise PeakFindingError("Peak fit failed")

    monkeypatch.setattr(
        gain_sweeper,
        "analyze_gain_sweep",
        fake_analyze_gain_sweep,
    )

    with pytest.raises(PeakFindingError):
        analyze_gain_sweep_channels(
            path=tmp_path,
            run_numbers=[10, 11, 12],
            channels=[0],
            fail_fast=True,
        )


def test_analyze_gain_sweep_computes_expected_slope(
    tmp_path,
    monkeypatch,
):
    biases = {
        1: 40.0,
        2: 41.0,
        3: 42.0,
        4: 43.0,
    }

    # gain = 2.5 * bias - 90
    expected_gains = {
        1: 10.0,
        2: 12.5,
        3: 15.0,
        4: 17.5,
    }

    adjustments = np.full(
        64,
        255,
        dtype=np.int64,
    )

    def fake_read_config(path, **kwargs):
        run_number = int(Path(path).stem.replace("Run", "").replace("_Info", ""))

        return SimpleNamespace(
            hv_bias=biases[run_number],
            hv_individual_adj=adjustments,
            additional_settings={
                "HV_Adjust_Range": "4.5",
            },
        )

    def fake_read_histograms(
        path,
        run_number,
        gain_mode,
    ):
        # Store the integer run number so the fake peak finder
        # can identify which synthetic gain to return.
        return [
            HistogramData(
                channel=3,
                bin_center=np.array(
                    [0],
                    dtype=np.int64,
                ),
                counts=np.array(
                    [run_number],
                    dtype=np.int64,
                ),
            )
        ]

    def fake_find_photoelectron_peaks(
        histogram,
        config,
    ):
        run_number = int(histogram.counts[0])

        return SimpleNamespace(gain=expected_gains[run_number])

    monkeypatch.setattr(
        gain_sweeper,
        "read_config",
        fake_read_config,
    )
    monkeypatch.setattr(
        gain_sweeper,
        "read_histograms",
        fake_read_histograms,
    )
    monkeypatch.setattr(
        gain_sweeper,
        "find_photoelectron_peaks",
        fake_find_photoelectron_peaks,
    )

    result = analyze_gain_sweep(
        path=tmp_path,
        run_numbers=[1, 2, 3, 4],
        channel=3,
    )

    np.testing.assert_allclose(
        result.effective_biases,
        np.array([40.0, 41.0, 42.0, 43.0]),
    )

    np.testing.assert_allclose(
        result.gains,
        np.array([10.0, 12.5, 15.0, 17.5]),
    )

    assert result.fit.slope == pytest.approx(2.5)
    assert result.fit.intercept == pytest.approx(-90.0)
