"""Photoelectron peak finding and SiPM gain calculation."""

from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks as scipy_find_peaks

from sipmcal.analysis_led.config import PeakFindingConfig
from sipmcal.analysis_led.results import PeakFindingResult
from sipmcal.data_format import HistogramData
from sipmcal.analysis_led.exceptions import PeakFindingError


def find_photoelectron_peaks(
    histogram: HistogramData,
    config: Optional[PeakFindingConfig] = None,
) -> PeakFindingResult:
    """Find photoelectron peaks and calculate the SiPM gain.

    The gain is defined as the mean spacing between accepted
    neighboring photoelectron peaks.

    Parameters
    ----------
    histogram:
        Histogram data for one SiPM channel.
    config:
        Parameters controlling smoothing, peak finding and spacing
        outlier rejection. Default settings are used when omitted.

    Returns
    -------
    PeakFindingResult
        Peak positions, smoothed peak heights, individual spacings
        and calculated gain.

    Raises
    ------
    ValueError
        If the histogram arrays are invalid.
    PeakFindingError
        If insufficient peaks are found.
    """
    if config is None:
        config = PeakFindingConfig()

    bin_centers, counts = _validate_histogram(histogram)

    initial_smoothed_counts = _rolling_mean(
        counts,
        config.initial_smoothing_window,
    )

    initial_peak_indices, _ = scipy_find_peaks(
        initial_smoothed_counts,
        height=config.initial_peak_minimum_height,
        distance=config.initial_peak_minimum_distance,
    )

    initial_peak_positions = bin_centers[initial_peak_indices]

    initial_search_mask = (
        initial_peak_positions >= config.initial_search_minimum_bin
    ) & (initial_peak_positions < config.initial_search_maximum_bin)

    initial_peak_indices = initial_peak_indices[initial_search_mask]

    if len(initial_peak_indices) < 2:
        raise PeakFindingError(
            "Fewer than two initial peaks were found "
            "for channel {}".format(histogram.channel)
        )

    # Preserve the original approach: use the two tallest initial
    # peaks to estimate the approximate peak separation.
    initial_peak_heights = initial_smoothed_counts[initial_peak_indices]

    tallest_peak_order = np.argsort(initial_peak_heights)[-2:]

    tallest_peak_indices = initial_peak_indices[tallest_peak_order]

    estimated_peak_distance = abs(
        int(tallest_peak_indices[1]) - int(tallest_peak_indices[0])
    )

    if estimated_peak_distance == 0:
        raise PeakFindingError(
            "Could not estimate the peak distance "
            "for channel {}".format(histogram.channel)
        )

    final_minimum_distance = max(
        1.0,
        estimated_peak_distance / config.peak_distance_divisor,
    )

    final_smoothed_counts = _rolling_mean(
        counts,
        config.final_smoothing_window,
    )

    final_peak_indices, peak_properties = scipy_find_peaks(
        final_smoothed_counts,
        height=config.final_peak_minimum_height,
        distance=final_minimum_distance,
    )

    peak_positions = bin_centers[final_peak_indices]
    peak_heights = peak_properties["peak_heights"]

    final_search_mask = (peak_positions >= config.spacing_search_minimum_bin) & (
        peak_positions <= config.spacing_search_maximum_bin
    )

    peak_positions = peak_positions[final_search_mask]
    peak_heights = peak_heights[final_search_mask]

    if len(peak_positions) < 2:
        raise PeakFindingError(
            "Fewer than two final peaks were found "
            "for channel {}".format(histogram.channel)
        )

    peak_spacings = np.diff(peak_positions)

    spacing_inlier_mask = _find_spacing_inliers(
        peak_spacings,
        config,
    )

    accepted_peak_spacings = peak_spacings[spacing_inlier_mask]

    if len(accepted_peak_spacings) == 0:
        raise PeakFindingError(
            "All peak spacings were rejected "
            "for channel {}".format(histogram.channel)
        )

    gain = float(np.mean(accepted_peak_spacings))

    return PeakFindingResult(
        channel=histogram.channel,
        peak_positions=peak_positions,
        peak_heights=peak_heights,
        peak_spacings=peak_spacings,
        spacing_inlier_mask=spacing_inlier_mask,
        gain=gain,
    )


def _rolling_mean(
    values: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """Calculate a trailing rolling mean.

    This reproduces the behavior of the original
    pandas ``rolling(window).mean()`` calculation.
    """
    if window > len(values):
        raise ValueError(
            "Smoothing window {} is larger than histogram "
            "length {}".format(window, len(values))
        )

    cumulative_sum = np.cumsum(
        np.insert(values, 0, 0.0),
        dtype=np.float64,
    )

    rolling_values = (cumulative_sum[window:] - cumulative_sum[:-window]) / window

    smoothed = np.full(
        values.shape,
        -np.inf,
        dtype=np.float64,
    )

    smoothed[window - 1 :] = rolling_values

    return smoothed


def _find_spacing_inliers(
    spacings: NDArray[np.float64],
    config: PeakFindingConfig,
) -> NDArray[np.bool_]:
    """Identify valid spacings using the median absolute deviation."""

    threshold = config.spacing_outlier_mad_threshold

    if (
        threshold is None
        or len(spacings) < config.minimum_spacings_for_outlier_rejection
    ):
        return np.ones(len(spacings), dtype=np.bool_)

    median_spacing = np.median(spacings)
    absolute_deviation = np.abs(spacings - median_spacing)
    median_absolute_deviation = np.median(absolute_deviation)

    if median_absolute_deviation == 0:
        return np.isclose(
            spacings,
            median_spacing,
        )

    modified_z_score = 0.67448975 * absolute_deviation / median_absolute_deviation

    return modified_z_score <= threshold


def _validate_histogram(
    histogram: HistogramData,
):
    """Validate and convert the histogram arrays."""

    bin_centers = np.asarray(
        histogram.bin_center,
        dtype=np.float64,
    )
    counts = np.asarray(
        histogram.counts,
        dtype=np.float64,
    )

    if bin_centers.ndim != 1 or counts.ndim != 1:
        raise ValueError("Histogram arrays must be one-dimensional")

    if len(bin_centers) != len(counts):
        raise ValueError("Bin centers and counts must have equal lengths")

    if len(counts) == 0:
        raise ValueError("Histogram cannot be empty")

    if not np.all(np.isfinite(bin_centers)):
        raise ValueError("Histogram contains non-finite bin centers")

    if not np.all(np.isfinite(counts)):
        raise ValueError("Histogram contains non-finite counts")

    if np.any(np.diff(bin_centers) <= 0):
        raise ValueError("Histogram bin centers must be increasing")

    if np.any(counts < 0):
        raise ValueError("Histogram counts cannot be negative")

    return bin_centers, counts
