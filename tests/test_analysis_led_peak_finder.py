import numpy as np
import pytest

from sipmcal.analysis_led import find_photoelectron_peaks
from sipmcal.data_format import HistogramData


def _make_histogram(peak_positions):

    bin_centers = np.arange(1200, dtype=np.int64)
    counts = np.zeros(1200, dtype=np.float64)

    peak_heights = [80, 120, 110, 70]

    for position, height in zip(
        peak_positions,
        peak_heights,
    ):
        counts += height * np.exp(-0.5 * ((bin_centers - position) / 4.0) ** 2)

    return HistogramData(
        channel=3,
        bin_center=bin_centers,
        counts=np.rint(counts).astype(np.int64),
    )


def test_peak_finder_calculates_gain():

    histogram = _make_histogram([400, 500, 600, 700])

    result = find_photoelectron_peaks(histogram)

    assert result.channel == 3

    np.testing.assert_allclose(
        result.peak_positions,
        [400, 500, 600, 700],
        atol=1,
    )

    np.testing.assert_allclose(
        result.peak_spacings,
        [100, 100, 100],
        atol=1,
    )

    assert result.gain == pytest.approx(
        100.0,
        abs=1.0,
    )


def test_peak_finder_rejects_spacing_outlier():

    histogram = _make_histogram([400, 500, 600, 900])

    result = find_photoelectron_peaks(histogram)

    np.testing.assert_allclose(
        result.peak_spacings,
        [100, 100, 300],
        atol=1,
    )

    np.testing.assert_allclose(
        result.accepted_peak_spacings,
        [100, 100],
        atol=1,
    )

    assert result.gain == pytest.approx(
        100.0,
        abs=1.0,
    )
