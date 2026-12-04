"""Shared pytest fixtures for SiPM calibration tests."""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from sipmcal.analysis_led.results import (
    GainSweepResult,
    LinearFitResult,
)
from sipmcal.data_format import ConfigData


@pytest.fixture
def config_data():
    """Return a representative 64-channel configuration."""

    return ConfigData(
        trigger_logic="OR64",
        td_coarse_threshold=350,
        high_gain=50,
        low_gain=30,
        high_shape_time=87.5,
        low_shape_time=87.5,
        hold_delay=100,
        hv_bias=42.0,
        hv_individual_adj=np.full(
            64,
            255,
            dtype=np.int64,
        ),
        additional_settings={
            "HV_Adjust_Range": "4.5",
        },
    )


@pytest.fixture
def gain_sweep_result_factory():
    """Create GainSweepResult objects for tests."""

    def create(
        channel=0,
        slope=10.0,
        run_numbers=None,
        effective_biases=None,
        gains=None,
    ):
        if run_numbers is None:
            run_numbers = [10, 11, 12]

        if effective_biases is None:
            effective_biases = [40.0, 41.0, 42.0]

        if gains is None:
            gains = [10.0, 20.0, 30.0]

        run_numbers_array = np.asarray(
            run_numbers,
            dtype=np.int64,
        )
        bias_array = np.asarray(
            effective_biases,
            dtype=np.float64,
        )
        gain_array = np.asarray(
            gains,
            dtype=np.float64,
        )

        intercept = float(gain_array[0] - slope * bias_array[0])

        return GainSweepResult(
            channel=channel,
            run_numbers=run_numbers_array,
            global_biases=bias_array.copy(),
            individual_adjustments=np.full(
                len(run_numbers_array),
                255,
                dtype=np.int64,
            ),
            effective_biases=bias_array,
            gains=gain_array,
            bias_points=bias_array.copy(),
            mean_gains=gain_array.copy(),
            gain_standard_deviations=np.zeros(
                len(run_numbers_array),
                dtype=np.float64,
            ),
            gain_standard_errors=np.zeros(
                len(run_numbers_array),
                dtype=np.float64,
            ),
            measurement_counts=np.ones(
                len(run_numbers_array),
                dtype=np.int64,
            ),
            fit=LinearFitResult(
                slope=slope,
                intercept=intercept,
                slope_uncertainty=0.1,
                intercept_uncertainty=0.2,
                r_squared=0.99,
            ),
        )

    return create
