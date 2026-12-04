"""Tests for multi-channel gain analysis."""

from types import SimpleNamespace

import numpy as np
import pytest

import sipmcal.analysis_led.channel_gain_analyzer as analyzer
from sipmcal.analysis_led.channel_gain_analyzer import (
    analyze_channel_gains,
)
from sipmcal.analysis_led.exceptions import PeakFindingError
from sipmcal.data_format import HistogramData


def make_histogram(channel, encoded_gain):
    """Create a histogram carrying a test gain value."""

    return HistogramData(
        channel=channel,
        bin_center=[0],
        counts=[encoded_gain],
    )


def fake_peak_finder(histogram, config):
    """Return the gain encoded in the histogram counts."""

    return SimpleNamespace(gain=float(histogram.counts[0]))


def test_channel_analyzer_reads_each_run_once(
    tmp_path,
    monkeypatch,
):
    read_runs = []

    histogram_data = {
        1: [
            make_histogram(0, 10),
            make_histogram(1, 20),
        ],
        2: [
            make_histogram(0, 12),
            make_histogram(1, 22),
        ],
    }

    def fake_reader(run_number, **kwargs):
        read_runs.append(run_number)
        return histogram_data[run_number]

    monkeypatch.setattr(
        analyzer,
        "read_histograms",
        fake_reader,
    )
    monkeypatch.setattr(
        analyzer,
        "find_photoelectron_peaks",
        fake_peak_finder,
    )

    result = analyze_channel_gains(
        path=tmp_path,
        run_numbers=[1, 2],
        channels=[0, 1],
    )

    np.testing.assert_allclose(
        result.gains,
        np.array(
            [
                [10.0, 20.0],
                [12.0, 22.0],
            ]
        ),
    )

    assert read_runs == [1, 2]


def test_channel_analyzer_records_missing_histogram(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        analyzer,
        "read_histograms",
        lambda **kwargs: [make_histogram(0, 10)],
    )

    monkeypatch.setattr(
        analyzer,
        "find_photoelectron_peaks",
        fake_peak_finder,
    )

    result = analyze_channel_gains(
        path=tmp_path,
        run_numbers=[1],
        channels=[0, 1],
    )

    assert result.gains[0, 0] == pytest.approx(10.0)
    assert np.isnan(result.gains[0, 1])
    assert (1, 1) in result.failures


def test_channel_analyzer_records_peak_failure(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        analyzer,
        "read_histograms",
        lambda **kwargs: [make_histogram(0, 10)],
    )

    def fail_peak_finding(**kwargs):
        raise PeakFindingError("No peaks")

    monkeypatch.setattr(
        analyzer,
        "find_photoelectron_peaks",
        fail_peak_finding,
    )

    with pytest.raises(
        RuntimeError,
        match="failed for every measurement",
    ):
        analyze_channel_gains(
            path=tmp_path,
            run_numbers=[1],
            channels=[0],
        )


def test_channel_analyzer_fail_fast_propagates_error(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        analyzer,
        "read_histograms",
        lambda **kwargs: [make_histogram(0, 10)],
    )

    def fail_peak_finding(**kwargs):
        raise PeakFindingError("No peaks")

    monkeypatch.setattr(
        analyzer,
        "find_photoelectron_peaks",
        fail_peak_finding,
    )

    with pytest.raises(PeakFindingError):
        analyze_channel_gains(
            path=tmp_path,
            run_numbers=[1],
            channels=[0],
            fail_fast=True,
        )
