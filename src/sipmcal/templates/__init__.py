from importlib import resources
from pathlib import Path
from typing import ContextManager


def default_config_template() -> ContextManager[Path]:
    """Return access to the packaged Janus template."""

    return resources.path(
        "sipmcal.templates",
        "Janus_Config_template.txt",
    )
