"""Same input -> identical output, for the windowing, the baselines and TimesFM itself."""

import numpy as np
import pandas as pd
import pytest

from tfmlab.models import StatsBaselines, TimesFMForecaster
from tfmlab.windows import make_window, rolling_origins


def _synthetic(n: int = 1500, seed: int = 7) -> pd.Series:
    idx = pd.date_range("2021-01-01", periods=n, freq="h")
    t = np.arange(n)
    rng = np.random.default_rng(seed)
    y = 10 + 3 * np.sin(2 * np.pi * t / 24) + 1.5 * np.sin(2 * np.pi * t / 168) + rng.normal(0, 0.3, n)
    return pd.Series(y, index=idx, name="y")


def test_windows_are_deterministic():
    s = _synthetic()
    a = [make_window(s, o, 256, 24) for o in rolling_origins(len(s), 24, 5, 24, 256)]
    b = [make_window(s, o, 256, 24) for o in rolling_origins(len(s), 24, 5, 24, 256)]
    for wa, wb in zip(a, b):
        assert wa.origin == wb.origin
        np.testing.assert_array_equal(wa.context, wb.context)
        np.testing.assert_array_equal(wa.target, wb.target)


def test_baselines_are_deterministic_and_seasonal_naive_is_exact():
    s = _synthetic()
    w = make_window(s, 1400, 480, 48)
    f1 = StatsBaselines(season_length=24).forecast(w.context, w.context_index[0], 48)
    f2 = StatsBaselines(season_length=24).forecast(w.context, w.context_index[0], 48)
    for name in StatsBaselines.names:
        assert f1[name].shape == (48,)
        np.testing.assert_array_equal(f1[name], f2[name])
    # seasonal naive must repeat the last 24 context values exactly (hand-checkable oracle)
    np.testing.assert_allclose(f1["SeasonalNaive"], np.tile(w.context[-24:], 2))


@pytest.mark.slow
def test_timesfm_forecast_is_deterministic_and_well_shaped():
    s = _synthetic()
    w = make_window(s, 1400, 512, 48)
    tfm = TimesFMForecaster(context_len=512, max_horizon=64)
    p1, q1 = tfm.forecast([w.context], 48)
    p2, q2 = tfm.forecast([w.context], 48)
    assert p1.shape == (1, 48) and q1.shape == (1, 48, 9)
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_array_equal(q1, q2)
    assert np.all(np.isfinite(p1)) and np.all(np.isfinite(q1))
    # deciles are non-decreasing after quantile-crossing fix
    assert np.all(np.diff(q1[0], axis=1) >= -1e-6)
    # a sensible zero-shot forecast on a clean sinusoid: well inside the series' range
    assert float(np.abs(p1[0] - w.target).mean()) < 2.0
