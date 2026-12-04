"""Analysis tools for SiPM calibration."""

from sipmcal.analysis_led.config import (
    LedAnalysisConfig,
    PeakFindingConfig,
    GainSweepConfig,
)
from sipmcal.analysis_led.peak_finder import (
    find_photoelectron_peaks,
)

from sipmcal.analysis_led.gain_sweeper import (
    analyze_gain_sweep,
    analyze_gain_sweep_channels,
)

from sipmcal.analysis_led.channel_gain_analyzer import (
    analyze_channel_gains,
)

from sipmcal.analysis_led.results import (
    PeakFindingResult,
    DacTuningResult,
    ChannelGainResult,
    MultiChannelGainSweepResult,
)

from sipmcal.analysis_led.exceptions import PeakFindingError

from sipmcal.analysis_led.dac_tuner import (
    apply_dac_tuning,
    calculate_dac_tuning,
    format_dac_tuning_table,
    get_adjustment_range,
)

__all__ = [
    "LedAnalysisConfig",
    "PeakFindingConfig",
    "GainSweepConfig",
    "PeakFindingResult",
    "DacTuningResult",
    "ChannelGainResult",
    "MultiChannelGainSweepResult",
    "find_photoelectron_peaks",
    "PeakFindingError",
    "analyze_gain_sweep",
    "analyze_gain_sweep_channels",
    "analyze_channel_gains",
    "apply_dac_tuning",
    "calculate_dac_tuning",
    "format_dac_tuning_table",
    "get_adjustment_range",
]
