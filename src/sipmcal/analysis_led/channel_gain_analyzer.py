"""Measure SiPM gain across multiple channels."""

from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple, Union

import numpy as np

from sipmcal.analysis_led.config import PeakFindingConfig
from sipmcal.analysis_led.exceptions import PeakFindingError
from sipmcal.analysis_led.peak_finder import (
    find_photoelectron_peaks,
)
from sipmcal.analysis_led.results import ChannelGainResult
from sipmcal.io import GainMode, read_histograms


PathInput = Union[str, Path]

NUMBER_OF_CHANNELS = 64


def analyze_channel_gains(
    path: PathInput,
    run_numbers: Iterable[int],
    channels: Iterable[int],
    gain_mode: GainMode = GainMode.HIGH,
    peak_config: Optional[PeakFindingConfig] = None,
    fail_fast: bool = False,
) -> ChannelGainResult:
    """Measure gain for multiple channels and runs.

    Each run should use the same SiPM bias configuration if the
    resulting gains will be averaged.
    """
    if peak_config is None:
        peak_config = PeakFindingConfig()

    input_directory = Path(path).expanduser().resolve()

    if not input_directory.is_dir():
        raise ValueError("Input path is not a directory: {}".format(input_directory))

    selected_runs = list(run_numbers)
    selected_channels = list(channels)

    if not selected_runs:
        raise ValueError("At least one run must be provided")

    if not selected_channels:
        raise ValueError("At least one channel must be provided")

    if len(selected_runs) != len(set(selected_runs)):
        raise ValueError("Run numbers cannot contain duplicates")

    if len(selected_channels) != len(set(selected_channels)):
        raise ValueError("Channel numbers cannot contain duplicates")

    for channel in selected_channels:
        if not 0 <= channel < NUMBER_OF_CHANNELS:
            raise ValueError(
                "Channel must be between 0 and {}".format(NUMBER_OF_CHANNELS - 1)
            )

    gains = np.full(
        (
            len(selected_runs),
            len(selected_channels),
        ),
        np.nan,
        dtype=np.float64,
    )

    failures = {}  # type: Dict[Tuple[int, int], str]

    for run_index, run_number in enumerate(selected_runs):
        try:
            histograms = read_histograms(
                path=input_directory,
                run_number=run_number,
                gain_mode=gain_mode,
            )
        except (FileNotFoundError, ValueError) as error:
            if fail_fast:
                raise

            for channel in selected_channels:
                failures[(run_number, channel)] = str(error)

            continue

        histograms_by_channel = {
            histogram.channel: histogram for histogram in histograms
        }

        for channel_index, channel in enumerate(selected_channels):
            histogram = histograms_by_channel.get(channel)

            if histogram is None:
                message = "No histogram found for run {}, " "channel {}".format(
                    run_number,
                    channel,
                )

                if fail_fast:
                    raise ValueError(message)

                failures[(run_number, channel)] = message
                continue

            try:
                peak_result = find_photoelectron_peaks(
                    histogram=histogram,
                    config=peak_config,
                )
            except (PeakFindingError, ValueError) as error:
                if fail_fast:
                    raise

                failures[(run_number, channel)] = str(error)
                continue

            gains[
                run_index,
                channel_index,
            ] = peak_result.gain

    if not np.any(np.isfinite(gains)):
        raise RuntimeError("Gain analysis failed for every measurement")

    return ChannelGainResult(
        run_numbers=np.asarray(
            selected_runs,
            dtype=np.int64,
        ),
        channels=np.asarray(
            selected_channels,
            dtype=np.int64,
        ),
        gains=gains,
        failures=failures,
    )
