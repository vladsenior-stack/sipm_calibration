"""Configuration classes for SiPM calibration analyses."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class PeakFindingConfig:
    """Settings used to find photoelectron peaks and calculate gain.

    The defaults reproduce the numerical choices in the original
    analysis script.
    """

    initial_smoothing_window: int = 20
    final_smoothing_window: int = 2

    initial_peak_minimum_height: float = 30.0
    initial_peak_minimum_distance: int = 30
    final_peak_minimum_height: float = 30.0

    initial_search_minimum_bin: int = 270
    initial_search_maximum_bin: int = 7000

    spacing_search_minimum_bin: int = 255
    spacing_search_maximum_bin: int = 7000

    peak_distance_divisor: float = 1.5

    spacing_outlier_mad_threshold: Optional[float] = 3.5
    minimum_spacings_for_outlier_rejection: int = 3

    def __post_init__(self) -> None:
        if self.initial_smoothing_window <= 0:
            raise ValueError("Initial smoothing window must be positive")

        if self.final_smoothing_window <= 0:
            raise ValueError("Final smoothing window must be positive")

        if self.initial_peak_minimum_height < 0:
            raise ValueError("Initial peak minimum height cannot be negative")

        if self.final_peak_minimum_height < 0:
            raise ValueError("Final peak minimum height cannot be negative")

        if self.initial_peak_minimum_distance <= 0:
            raise ValueError("Initial peak minimum distance must be positive")

        if self.initial_search_minimum_bin < 0:
            raise ValueError("Initial search minimum bin cannot be negative")

        if self.initial_search_maximum_bin <= self.initial_search_minimum_bin:
            raise ValueError(
                "Initial search maximum bin must be greater " "than its minimum bin"
            )

        if self.spacing_search_minimum_bin < 0:
            raise ValueError("Spacing search minimum bin cannot be negative")

        if self.spacing_search_maximum_bin <= self.spacing_search_minimum_bin:
            raise ValueError(
                "Spacing search maximum bin must be greater " "than its minimum bin"
            )

        if self.peak_distance_divisor <= 0:
            raise ValueError("Peak distance divisor must be positive")

        if (
            self.spacing_outlier_mad_threshold is not None
            and self.spacing_outlier_mad_threshold <= 0
        ):
            raise ValueError("Spacing outlier threshold must be positive or None")

        if self.minimum_spacings_for_outlier_rejection < 3:
            raise ValueError(
                "At least three spacings are required for " "outlier rejection"
            )


@dataclass(frozen=True)
class GainSweepConfig:
    """Configuration for gain-versus-bias sweeps."""

    adjustment_range_override: Optional[float] = None
    minimum_fit_points: int = 3

    def __post_init__(self) -> None:
        if (
            self.adjustment_range_override is not None
            and self.adjustment_range_override <= 0
        ):
            raise ValueError("Adjustment range override must be positive")

        if self.minimum_fit_points < 3:
            raise ValueError(
                "At least three effective-bias points are " "required for a linear fit"
            )


@dataclass(frozen=True)
class LedAnalysisConfig:
    """Complete configuration for LED calibration analysis."""

    peak_finding: PeakFindingConfig = field(default_factory=PeakFindingConfig)

    gain_sweep: GainSweepConfig = field(default_factory=GainSweepConfig)
