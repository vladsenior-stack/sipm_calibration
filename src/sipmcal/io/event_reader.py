import re
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from sipmcal.data_format import EventData


PathInput = Union[str, Path]


EXPECTED_COLUMNS = [
    "TStamp_us",
    "Trg_Id",
    "Board_Id",
    "Num_Hits",
    "ChannelMask",
    "Ch_Id",
    "DataType",
    "PHA_LG",
    "PHA_HG",
]


CHUNK_FILENAME_PATTERN = re.compile(
    r"^Run(?P<run_number>\d+)"
    r"_list\.csv-chunking-"
    r"(?P<upload_id>\d+)-"
    r"(?P<total_chunks>\d+)-"
    r"(?P<chunk_index>\d+)$"
)


def read_events(
    path: PathInput,
    run_number: int,
    upload_id: Optional[int] = None,
) -> EventData:
    """Read all chunks belonging to one event-data run.

    Parameters
    ----------
    path:
        Directory containing the chunk files.
    run_number:
        Run number appearing in the filenames.
    upload_id:
        Optional upload identifier. This is required if the directory
        contains multiple uploads of the same run.

    Returns
    -------
    EventData
        Concatenated event-level data.
    """

    directory = Path(path).expanduser().resolve()

    if not directory.exists():
        raise FileNotFoundError(
            "Event-data directory does not exist: {}".format(directory)
        )

    if not directory.is_dir():
        raise NotADirectoryError(
            "Event-data input must be a directory: {}".format(directory)
        )

    if run_number < 0:
        raise ValueError("Run number cannot be negative")

    chunk_paths = _find_event_chunks(
        directory=directory,
        run_number=run_number,
        upload_id=upload_id,
    )

    frame = _read_chunked_csv(chunk_paths)

    return _convert_frame_to_event_data(frame)


def _find_event_chunks(
    directory: Path,
    run_number: int,
    upload_id: Optional[int],
) -> List[Path]:
    """Find, validate, and numerically order one set of chunks."""

    groups = {}  # type: Dict[Tuple[int, int], Dict[int, Path]]

    for file_path in directory.iterdir():
        if not file_path.is_file():
            continue

        match = CHUNK_FILENAME_PATTERN.fullmatch(file_path.name)

        if match is None:
            continue

        file_run_number = int(match.group("run_number"))
        file_upload_id = int(match.group("upload_id"))
        total_chunks = int(match.group("total_chunks"))
        chunk_index = int(match.group("chunk_index"))

        if file_run_number != run_number:
            continue

        if upload_id is not None and file_upload_id != upload_id:
            continue

        if total_chunks <= 0:
            raise ValueError("Invalid total chunk count in {}".format(file_path.name))

        if not 0 <= chunk_index < total_chunks:
            raise ValueError("Invalid chunk index in {}".format(file_path.name))

        group_key = (file_upload_id, total_chunks)

        if group_key not in groups:
            groups[group_key] = {}

        if chunk_index in groups[group_key]:
            raise ValueError(
                "Duplicate chunk {} for upload {}".format(
                    chunk_index,
                    file_upload_id,
                )
            )

        groups[group_key][chunk_index] = file_path

    if not groups:
        raise FileNotFoundError(
            "No event chunks found for run {} in {}".format(
                run_number,
                directory,
            )
        )

    if len(groups) > 1:
        available_uploads = sorted(group_key[0] for group_key in groups)

        raise ValueError(
            "Multiple uploads found for run {}: {}. "
            "Specify upload_id.".format(
                run_number,
                available_uploads,
            )
        )

    group_key, chunk_mapping = next(iter(groups.items()))
    selected_upload_id, total_chunks = group_key

    expected_indices = set(range(total_chunks))
    actual_indices = set(chunk_mapping)

    missing_indices = sorted(expected_indices - actual_indices)

    if missing_indices:
        raise FileNotFoundError(
            "Upload {} is incomplete. Missing chunks: {}".format(
                selected_upload_id,
                missing_indices,
            )
        )

    return [chunk_mapping[index] for index in range(total_chunks)]


def _read_chunked_csv(
    chunk_paths: List[Path],
) -> pd.DataFrame:
    """Reconstruct and parse the original CSV stream."""

    with tempfile.SpooledTemporaryFile(
        max_size=64 * 1024 * 1024,
        mode="w+b",
    ) as reconstructed_file:

        for chunk_path in chunk_paths:
            with chunk_path.open("rb") as chunk_file:
                shutil.copyfileobj(
                    chunk_file,
                    reconstructed_file,
                )

        reconstructed_file.seek(0)

        try:
            frame = pd.read_csv(
                reconstructed_file,
                comment="/",
                dtype=str,
                keep_default_na=False,
            )
        except pd.errors.ParserError as error:
            raise ValueError("Could not parse reconstructed event CSV") from error

    frame.columns = [str(column).strip() for column in frame.columns]

    if list(frame.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            "Unexpected event-data columns.\n"
            "Expected: {}\n"
            "Received: {}".format(
                EXPECTED_COLUMNS,
                list(frame.columns),
            )
        )

    if frame.empty:
        raise ValueError("The event-data file contains no rows")

    return frame


def _convert_frame_to_event_data(
    frame: pd.DataFrame,
) -> EventData:
    """Convert CSV columns into validated NumPy arrays."""

    return EventData(
        time_stamp=_parse_float_column(
            frame["TStamp_us"],
            "TStamp_us",
        ),
        trigger_ID=_parse_integer_column(
            frame["Trg_Id"],
            "Trg_Id",
        ),
        board_ID=_parse_integer_column(
            frame["Board_Id"],
            "Board_Id",
        ),
        num_hits=_parse_integer_column(
            frame["Num_Hits"],
            "Num_Hits",
        ),
        channel_mask=_parse_unsigned_column(
            frame["ChannelMask"],
            "ChannelMask",
        ),
        channel_id=_parse_integer_column(
            frame["Ch_Id"],
            "Ch_Id",
        ),
        data_type=_parse_unsigned_column(
            frame["DataType"],
            "DataType",
        ),
        low_gain=_parse_integer_column(
            frame["PHA_LG"],
            "PHA_LG",
        ),
        high_gain=_parse_integer_column(
            frame["PHA_HG"],
            "PHA_HG",
        ),
    )


def _parse_float_column(
    column: pd.Series,
    column_name: str,
) -> np.ndarray:
    values = []

    for row_number, raw_value in enumerate(column):
        text = str(raw_value).strip()

        try:
            value = float(text)
        except ValueError as error:
            raise ValueError(
                "Invalid value {!r} in column {} at data row {}".format(
                    raw_value,
                    column_name,
                    row_number,
                )
            ) from error

        if not np.isfinite(value):
            raise ValueError(
                "Non-finite value in column {} at data row {}".format(
                    column_name,
                    row_number,
                )
            )

        values.append(value)

    return np.asarray(values, dtype=np.float64)


def _parse_integer_column(
    column: pd.Series,
    column_name: str,
) -> np.ndarray:
    values = []

    for row_number, raw_value in enumerate(column):
        text = str(raw_value).strip()

        try:
            value = int(text, 10)
        except ValueError as error:
            raise ValueError(
                "Invalid integer {!r} in column {} at data row {}".format(
                    raw_value,
                    column_name,
                    row_number,
                )
            ) from error

        values.append(value)

    return np.asarray(values, dtype=np.int64)


def _parse_unsigned_column(
    column: pd.Series,
    column_name: str,
) -> np.ndarray:
    """Parse decimal or 0x-prefixed hexadecimal values."""

    values = []
    maximum = np.iinfo(np.uint64).max

    for row_number, raw_value in enumerate(column):
        text = str(raw_value).strip()

        try:
            value = int(text, 0)
        except ValueError as error:
            raise ValueError(
                "Invalid bit-field value {!r} in column {} "
                "at data row {}".format(
                    raw_value,
                    column_name,
                    row_number,
                )
            ) from error

        if not 0 <= value <= maximum:
            raise ValueError(
                "Value in column {} at data row {} does not fit "
                "into uint64".format(
                    column_name,
                    row_number,
                )
            )

        values.append(value)

    return np.asarray(values, dtype=np.uint64)
