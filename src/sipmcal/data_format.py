import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class HistogramData:
    """Histogram data for one SiPM channel"""

    channel: int
    bin_center: NDArray[np.int64]
    counts: NDArray[np.float64]

    def __post_init__(self) -> None:
        self.bin_center = np.asarray(self.bin_center, dtype=np.int64)
        self.counts = np.asarray(self.counts, dtype=np.int64)


@dataclass
class EventData:
    """Event data for all SiPM channels"""

    time_stamp: NDArray[np.float64]
    trigger_ID: NDArray[np.int64]
    board_ID: NDArray[np.int64]
    num_hits: NDArray[np.int64]
    channel_mask: NDArray[np.int64]
    channel_id: NDArray[np.int64]
    data_type: NDArray[np.int64]
    low_gain: NDArray[np.int64]
    high_gain: NDArray[np.int64]

    def __post_init__(self) -> None:
        self.time_stamp = np.asarray(self.time_stamp, dtype=np.float64)
        self.trigger_ID = np.asarray(self.trigger_ID, dtype=np.int64)
        self.board_ID = np.asarray(self.board_ID, dtype=np.int64)
        self.num_hits = np.asarray(self.num_hits, dtype=np.int64)
        self.channel_mask = np.asarray(self.channel_mask, dtype=np.int64)
        self.channel_id = np.asarray(self.channel_id, dtype=np.int64)
        self.data_type = np.asarray(self.data_type, dtype=np.int64)
        self.low_gain = np.asarray(self.low_gain, dtype=np.int64)
        self.high_gain = np.asarray(self.high_gain, dtype=np.int64)


@dataclass
class ConfigData:

    "Config data for a run"

    trigger_logic: str
    td_coarse_threshold: np.float64
    high_gain: np.int64
    low_gain: np.int64
    high_shape_time: np.float64
    low_shape_time: np.float64
    hold_delay: np.int64
    hv_bias: np.float64
    hv_individual_adj: NDArray[np.int64]

    # Optional settings not yet represented by typed fields.
    additional_settings: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:

        self.trigger_logic = str(self.trigger_logic)
        self.td_coarse_threshold = np.float64(self.td_coarse_threshold)
        self.high_gain = np.int64(self.high_gain)
        self.low_gain = np.int64(self.low_gain)
        self.high_shape_time = np.float64(self.high_shape_time)
        self.low_shape_time = np.float64(self.low_shape_time)
        self.hold_delay = np.int64(self.hold_delay)
        self.hv_bias = np.float64(self.hv_bias)
        self.hv_individual_adj = np.asarray(self.hv_individual_adj, dtype=np.int64)
