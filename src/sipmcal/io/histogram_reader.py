import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Union
from sipmcal import HistogramData
from enum import Enum


class GainMode(str, Enum):
    HIGH = "HG"
    LOW = "LG"


PathInput = Union[str, Path]


def read_histograms(
    path: PathInput, run_number: int, gain_mode: GainMode, board_number: int = 0
) -> List[HistogramData]:
    """Read all channel histograms for one run and gain mode.

    Parameters
    ----------
    path:
        Directory containing the histogram text files.
    run_number:
        Acquisition run number.
    gain_mode:
        High-gain or low-gain acquisition mode.
    board_number:
        Board number appearing before the channel number in the
        filename.

    Returns
    -------
    list of HistogramData
        Histograms ordered by channel number.

    Raises
    ------
    FileNotFoundError
        If the input directory or matching files do not exist.
    NotADirectoryError
        If ``path`` does not identify a directory.
    ValueError
        If a filename or histogram file is malformed.
    """

    directory = Path(path).expanduser().resolve()

    if not directory.exists():
        raise FileNotFoundError("Input directory does not exist: {}".format(directory))

    if not directory.is_dir():
        raise NotADirectoryError(
            "Histogram input must be a directory: {}".format(directory)
        )
    if run_number < 0:
        raise ValueError("Run number cannot be negative")

    if board_number < 0:
        raise ValueError("Board number cannot be negative")

    if not isinstance(gain_mode, GainMode):
        raise TypeError(
            "gain_mode must be a GainMode value, received {!r}".format(gain_mode)
        )
    filename_pattern = "Run{}_PHA_{}_{}_*.txt".format(
        run_number,
        gain_mode.value,
        board_number,
    )

    file_records = _find_channel_files(
        directory=directory,
        filename_pattern=filename_pattern,
    )

    histograms = []

    for channel, file_path in file_records:
        histogram = _read_histogram_file(
            file_path=file_path,
            channel=channel,
        )
        histograms.append(histogram)

    return histograms


def _find_channel_files(
    directory: Path,
    filename_pattern: str,
) -> List[Tuple[int, Path]]:
    """Find matching files and extract their channel numbers."""

    file_paths = list(directory.glob(filename_pattern))

    if not file_paths:
        raise FileNotFoundError(
            "No histogram files matching {!r} were found in {}".format(
                filename_pattern,
                directory,
            )
        )

    file_records = []
    seen_channels = set()

    for file_path in file_paths:
        channel = _extract_channel_number(file_path)

        if channel in seen_channels:
            raise ValueError(
                "Multiple histogram files found for channel {}".format(channel)
            )

        seen_channels.add(channel)
        file_records.append((channel, file_path))

    # Numerical sorting is important because lexicographical sorting
    # would place channel 10 before channel 2.
    file_records.sort(key=lambda record: record[0])

    return file_records


def _extract_channel_number(file_path: Path) -> int:
    """Extract the final channel number from a histogram filename."""

    final_component = file_path.stem.rsplit("_", 1)[-1]

    try:
        channel = int(final_component)
    except ValueError as error:
        raise ValueError(
            "Could not extract a channel number from filename: {}".format(
                file_path.name
            )
        ) from error

    if channel < 0:
        raise ValueError(
            "Channel number cannot be negative in filename: {}".format(file_path.name)
        )

    return channel


def _read_histogram_file(
    file_path: Path,
    channel: int,
) -> HistogramData:
    """Read one single-column histogram count file."""

    try:
        data = np.loadtxt(
            file_path,
            dtype=np.float64,
            comments="#",
            ndmin=2,
        )
    except ValueError as error:
        raise ValueError(
            "Could not parse histogram file: {}".format(file_path)
        ) from error

    if data.size == 0:
        raise ValueError("Histogram file is empty: {}".format(file_path))

    if data.shape[1] != 1:
        raise ValueError(
            "Expected one count column in {}, received {}".format(
                file_path,
                data.shape[1],
            )
        )

    raw_counts = data[:, 0]

    if not np.all(np.isfinite(raw_counts)):
        raise ValueError("Histogram contains non-finite counts: {}".format(file_path))

    if np.any(raw_counts < 0):
        raise ValueError("Histogram contains negative counts: {}".format(file_path))

    if not np.all(raw_counts == np.floor(raw_counts)):
        raise ValueError("Histogram contains non-integer counts: {}".format(file_path))

    counts = raw_counts.astype(np.int64)

    bin_centers = np.arange(
        len(counts),
        dtype=np.float64,
    )

    return HistogramData(
        channel=channel,
        bin_center=bin_centers,
        counts=counts,
    )
