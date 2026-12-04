"""Generate a complete Janus configuration from a template."""

import re
from pathlib import Path
from typing import Dict, Optional, Union

from sipmcal.data_format import ConfigData


PathInput = Union[str, Path]


SETTING_LINE_PATTERN = re.compile(
    r"^(?P<prefix>\s*\S+\s+)" r"(?P<value>\S+)" r"(?P<remainder>.*)$"
)


def write_config(
    config: ConfigData,
    template_path: PathInput,
    output_path: PathInput,
    board_id: int = 0,
    overwrite: bool = False,
) -> Path:
    """Generate a complete Janus configuration file.

    Parameters
    ----------
    config:
        Values that should be written into the configuration.
    template_path:
        Complete, known-good Janus configuration file.
    output_path:
        Destination of the generated configuration.
    board_id:
        Board to which the HV settings belong.
    overwrite:
        Permit replacement of an existing output file.

    Returns
    -------
    Path
        Absolute path of the generated configuration file.
    """

    template = Path(template_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()

    if not template.is_file():
        raise FileNotFoundError(
            "Configuration template does not exist: {}".format(template)
        )

    if output.exists() and not overwrite:
        raise FileExistsError("Output configuration already exists: {}".format(output))

    if board_id < 0:
        raise ValueError("Board ID cannot be negative")

    replacements = _build_replacements(
        config=config,
        board_id=board_id,
    )

    core_setting_names = {
        "TriggerLogic",
        "TD_CoarseThreshold",
        "HG_Gain",
        "LG_Gain",
        "HG_ShapingTime",
        "LG_ShapingTime",
        "HoldDelay",
    }

    additional_setting_names = set(config.additional_settings)

    required_in_template = core_setting_names | additional_setting_names

    board_setting_names = {"HV_Vbias[{}]".format(board_id)}

    board_setting_names.update(
        "HV_IndivAdj[{}][{}]".format(
            board_id,
            channel,
        )
        for channel in range(64)
    )

    with template.open(
        "r",
        encoding="utf-8",
    ) as template_file:
        template_lines = template_file.readlines()

    replacement_counts = {setting_name: 0 for setting_name in replacements}

    output_lines = []

    for line in template_lines:
        setting_name = _extract_setting_name(line)

        if setting_name not in replacements:
            output_lines.append(line)
            continue

        replacement_counts[setting_name] += 1

        if replacement_counts[setting_name] > 1:
            raise ValueError(
                "Setting {} occurs more than once in the "
                "configuration template".format(setting_name)
            )

        output_lines.append(
            _replace_setting_value(
                line=line,
                new_value=replacements[setting_name],
            )
        )

    missing_required_settings = sorted(
        setting_name
        for setting_name in required_in_template
        if replacement_counts[setting_name] == 0
    )

    if missing_required_settings:
        raise ValueError(
            "Required settings are missing from the template: {}".format(
                missing_required_settings
            )
        )

    missing_board_settings = sorted(
        setting_name
        for setting_name in board_setting_names
        if replacement_counts[setting_name] == 0
    )

    if missing_board_settings:
        _append_board_settings(
            output_lines=output_lines,
            missing_setting_names=missing_board_settings,
            replacements=replacements,
        )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_mode = "w" if overwrite else "x"

    with output.open(
        write_mode,
        encoding="utf-8",
    ) as output_file:
        output_file.writelines(output_lines)

    return output


def _build_replacements(
    config: ConfigData,
    board_id: int,
) -> Dict[str, str]:
    """Convert ConfigData into Janus setting values."""

    replacements = {
        "TriggerLogic": config.trigger_logic,
        "TD_CoarseThreshold": str(int(config.td_coarse_threshold)),
        "HG_Gain": str(int(config.high_gain)),
        "LG_Gain": str(int(config.low_gain)),
        "HG_ShapingTime": _format_float(config.high_shape_time),
        "LG_ShapingTime": _format_float(config.low_shape_time),
        "HoldDelay": str(int(config.hold_delay)),
        "HV_Vbias[{}]".format(board_id): _format_float(config.hv_bias),
    }

    for channel, adjustment in enumerate(config.hv_individual_adj):
        setting_name = "HV_IndivAdj[{}][{}]".format(
            board_id,
            channel,
        )

        replacements[setting_name] = str(int(adjustment))

    overlap = set(replacements) & set(config.additional_settings)

    if overlap:
        raise ValueError(
            "Additional settings duplicate typed ConfigData "
            "fields: {}".format(sorted(overlap))
        )

    replacements.update(config.additional_settings)

    return replacements


def _extract_setting_name(
    line: str,
) -> Optional[str]:
    """Return the setting name from a configuration line."""

    uncommented_line = line.split("#", 1)[0].strip()

    if not uncommented_line:
        return None

    fields = uncommented_line.split()

    if len(fields) < 2:
        return None

    return fields[0]


def _replace_setting_value(
    line: str,
    new_value: str,
) -> str:
    """Replace only the value while preserving formatting."""

    body = line.rstrip("\r\n")
    line_ending = line[len(body) :]

    match = SETTING_LINE_PATTERN.fullmatch(body)

    if match is None:
        raise ValueError("Could not replace configuration line: {!r}".format(line))

    return "{}{}{}{}".format(
        match.group("prefix"),
        new_value,
        match.group("remainder"),
        line_ending,
    )


def _append_board_settings(
    output_lines,
    missing_setting_names,
    replacements,
) -> None:
    """Append missing board-specific settings."""

    if output_lines and not output_lines[-1].endswith("\n"):
        output_lines[-1] += "\n"

    output_lines.extend(
        [
            "\n",
            "# ******************************************************************************************\n",
            "# Settings generated by sipmcal\n",
            "# ******************************************************************************************\n",
        ]
    )

    for setting_name in missing_setting_names:
        output_lines.append(
            "{:<36} {}\n".format(
                setting_name,
                replacements[setting_name],
            )
        )


def _format_float(value: float) -> str:
    """Format a number without unnecessary trailing zeros."""

    return "{:g}".format(float(value))
