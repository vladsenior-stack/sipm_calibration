"""Read relevant settings from a Janus run information file."""

import re
from pathlib import Path
from typing import Dict, Iterable, Optional, Union

import numpy as np

from sipmcal.data_format import ConfigData


PathInput = Union[str, Path]

NUMBER_OF_CHANNELS = 64


HV_BIAS_PATTERN = re.compile(r"^HV_Vbias\[(?P<board>\d+)\]$")

HV_ADJUSTMENT_PATTERN = re.compile(
    r"^HV_IndivAdj" r"\[(?P<board>\d+)\]" r"\[(?P<channel>\d+)\]$"
)


REQUIRED_SETTINGS = {
    "TriggerLogic",
    "TD_CoarseThreshold",
    "HG_Gain",
    "LG_Gain",
    "HG_ShapingTime",
    "LG_ShapingTime",
    "HoldDelay",
    "HV_Vbias",
    "HV_IndivAdj",
}


def read_config(
    path: PathInput,
    board_id: int = 0,
    additional_setting_names: Optional[Iterable[str]] = None,
) -> ConfigData:
    """Read relevant settings from one run information file.
    Full config path required.

    Parameters
    ----------
    path:
        Path to the Janus run information file.
    board_id:
        Board whose bias and channel adjustments should be read.

    Returns
    -------
    ConfigData
        Parsed and validated run configuration.
    """
    requested_additional_settings = set(additional_setting_names or [])

    typed_setting_overlap = requested_additional_settings & REQUIRED_SETTINGS

    if typed_setting_overlap:
        raise ValueError(
            "These settings already have typed ConfigData fields: {}".format(
                sorted(typed_setting_overlap)
            )
        )

    additional_settings = {}  # type: Dict[str, str]

    input_path = Path(path).expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(
            "Configuration file does not exist: {}".format(input_path)
        )

    if not input_path.is_file():
        raise ValueError("Configuration input is not a file: {}".format(input_path))

    if board_id < 0:
        raise ValueError("Board ID cannot be negative")

    settings = {}  # type: Dict[str, str]
    channel_adjustments = {}  # type: Dict[int, int]
    board_hv_bias = None

    with input_path.open(
        "r",
        encoding="utf-8",
    ) as input_file:

        for line_number, raw_line in enumerate(
            input_file,
            start=1,
        ):
            entry = _parse_config_line(raw_line)

            if entry is None:
                continue

            setting_name, setting_value = entry
            if setting_name in requested_additional_settings:
                additional_settings[setting_name] = setting_value

            if setting_name in REQUIRED_SETTINGS:
                settings[setting_name] = setting_value
                continue

            bias_match = HV_BIAS_PATTERN.fullmatch(setting_name)

            if bias_match is not None:
                setting_board = int(bias_match.group("board"))

                if setting_board == board_id:
                    board_hv_bias = _parse_float(
                        setting_value,
                        setting_name,
                        line_number,
                    )

                continue

            adjustment_match = HV_ADJUSTMENT_PATTERN.fullmatch(setting_name)

            if adjustment_match is not None:
                setting_board = int(adjustment_match.group("board"))

                if setting_board != board_id:
                    continue

                channel = int(adjustment_match.group("channel"))

                if not 0 <= channel < NUMBER_OF_CHANNELS:
                    raise ValueError(
                        "Invalid channel {} at line {}".format(
                            channel,
                            line_number,
                        )
                    )

                adjustment = _parse_integer(
                    setting_value,
                    setting_name,
                    line_number,
                )

                if not 0 <= adjustment <= 255:
                    raise ValueError(
                        "{} must be between 0 and 255 "
                        "at line {}".format(
                            setting_name,
                            line_number,
                        )
                    )

                channel_adjustments[channel] = adjustment

    missing_settings = sorted(REQUIRED_SETTINGS - set(settings))

    if missing_settings:
        raise ValueError(
            "Missing required configuration settings: {}".format(missing_settings)
        )

    missing_additional_settings = sorted(
        requested_additional_settings - set(additional_settings)
    )

    if missing_additional_settings:
        raise ValueError(
            "Requested additional settings were not found: {}".format(
                missing_additional_settings
            )
        )

    default_adjustment = _parse_integer(
        settings["HV_IndivAdj"],
        "HV_IndivAdj",
        line_number=0,
    )

    hv_individual_adj = np.full(
        NUMBER_OF_CHANNELS,
        default_adjustment,
        dtype=np.int64,
    )

    for channel, adjustment in channel_adjustments.items():
        hv_individual_adj[channel] = adjustment

    # Use the board-specific bias when present. Otherwise, use the
    # global default HV_Vbias value.
    if board_hv_bias is None:
        board_hv_bias = _parse_float(
            settings["HV_Vbias"],
            "HV_Vbias",
            line_number=0,
        )

    return ConfigData(
        trigger_logic=settings["TriggerLogic"],
        td_coarse_threshold=np.float64(settings["TD_CoarseThreshold"]),
        high_gain=np.int64(settings["HG_Gain"]),
        low_gain=np.int64(settings["LG_Gain"]),
        high_shape_time=np.float64(settings["HG_ShapingTime"]),
        low_shape_time=np.float64(settings["LG_ShapingTime"]),
        hold_delay=np.int64(settings["HoldDelay"]),
        hv_bias=np.float64(board_hv_bias),
        hv_individual_adj=hv_individual_adj,
        additional_settings=additional_settings,
    )


def _parse_config_line(
    raw_line: str,
):
    """Extract a setting name and value from one line."""

    # Remove inline comments. Lines beginning with # become empty.
    line = raw_line.split("#", 1)[0].strip()

    if not line:
        return None

    fields = line.split()

    if len(fields) < 2:
        return None

    setting_name = fields[0]
    setting_value = fields[1]

    return setting_name, setting_value


def _parse_integer(
    value: str,
    setting_name: str,
    line_number: int,
) -> int:
    """Parse an integer setting with a useful error message."""

    try:
        return int(value)
    except ValueError as error:
        raise ValueError(
            "Invalid integer {!r} for {} at line {}".format(
                value,
                setting_name,
                line_number,
            )
        ) from error


def _parse_float(
    value: str,
    setting_name: str,
    line_number: int,
) -> float:
    """Parse a floating-point setting."""

    try:
        return float(value)
    except ValueError as error:
        raise ValueError(
            "Invalid number {!r} for {} at line {}".format(
                value,
                setting_name,
                line_number,
            )
        ) from error
