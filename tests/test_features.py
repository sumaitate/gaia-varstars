import numpy as np
import pytest

from gaia_variable_stars.config import MIN_POINTS
from gaia_variable_stars.features import fourier_fit, period_search


def test_period_recovery():
    rng = np.random.default_rng(42)
    time = np.sort(rng.uniform(0, 100, 200))
    period = 2.5
    mag = 15 + 0.4 * np.sin(2 * np.pi * time / period)

    result = period_search(time, mag)

    assert result is not None
    assert result["period"] == pytest.approx(period, rel=0.01)
    assert result["false_alarm_probability"] < 0.01


def test_insufficient_observations():
    time = np.arange(MIN_POINTS - 1, dtype=float)
    mag = 15 + np.sin(time)

    assert period_search(time, mag) is None


def test_fourier_fit():
    time = np.linspace(0, 20, 200)
    period = 2.5
    phase = 2 * np.pi * time / period

    mag = 15 + 0.4 * np.cos(phase) + 0.1 * np.cos(2 * phase)

    result = fourier_fit(time, mag, period)

    assert result is not None
    assert result["amps"][1] == pytest.approx(0.4)
    assert result["amps"][2] == pytest.approx(0.1)
    assert result["R21"] == pytest.approx(0.25)