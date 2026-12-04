import numpy as np
import pytest
from pathlib import Path

from sipmcal import EventData
from sipmcal.io import read_events

TEST_DATA_DIRECTORY = Path(__file__).parent / "data" / "sample_events_data"


def test_valid_event_is_created():

    events = read_events(
        path=TEST_DATA_DIRECTORY,
        run_number=1,
    )

    assert len(events.time_stamp) == 128

    assert events.channel_id[10] == 10

    assert events.high_gain[0] == 376 and events.high_gain[64] == 376

    assert [ch == 0 for ch in events.channel_id].count(1) == 2
