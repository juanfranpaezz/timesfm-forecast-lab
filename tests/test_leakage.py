"""The leakage guard must PASS on the real windowing code and FAIL on a planted leak."""

import numpy as np
import pandas as pd
import pytest

from tfmlab.windows import LeakageError, Window, check_no_leakage, make_window, rolling_origins

CONTEXT_LEN = 96
HORIZON = 24


@pytest.fixture(scope="module")
def series() -> pd.Series:
    idx = pd.date_range("2020-01-01", periods=2000, freq="h")
    rng = np.random.default_rng(123)
    return pd.Series(rng.normal(size=len(idx)).cumsum(), index=idx, name="y")


def test_real_windows_have_no_leak(series):
    origins = rolling_origins(len(series), HORIZON, n_origins=20, step=24, context_len=CONTEXT_LEN)
    assert len(origins) == 20
    assert origins[-1] + HORIZON == len(series)
    for origin in origins:
        w = make_window(series, origin, CONTEXT_LEN, HORIZON)
        check_no_leakage(w, CONTEXT_LEN, HORIZON)  # must not raise
        assert w.context_index[-1] < w.target_index[0]
        assert w.origin_time == series.index[origin]
        # values are the real ones at those positions
        np.testing.assert_array_equal(w.context, series.iloc[origin - CONTEXT_LEN : origin].to_numpy())
        np.testing.assert_array_equal(w.target, series.iloc[origin : origin + HORIZON].to_numpy())


def _planted_leak_window(series: pd.Series, origin: int) -> Window:
    """A window whose context is shifted one step forward, so it contains target[0]."""
    ctx = series.iloc[origin - CONTEXT_LEN + 1 : origin + 1]
    tgt = series.iloc[origin : origin + HORIZON]
    return Window(
        origin=origin,
        context=ctx.to_numpy(),
        target=tgt.to_numpy(),
        context_index=pd.DatetimeIndex(ctx.index),
        target_index=pd.DatetimeIndex(tgt.index),
    )


def test_guard_rejects_planted_one_step_leak(series):
    w = _planted_leak_window(series, origin=1500)
    with pytest.raises(LeakageError):
        check_no_leakage(w, CONTEXT_LEN, HORIZON)


def test_guard_rejects_context_that_swallows_the_target(series):
    origin = 1500
    ctx = series.iloc[origin - CONTEXT_LEN : origin + HORIZON]  # includes the whole target
    tgt = series.iloc[origin : origin + HORIZON]
    w = Window(origin, ctx.to_numpy(), tgt.to_numpy(), pd.DatetimeIndex(ctx.index), pd.DatetimeIndex(tgt.index))
    with pytest.raises(LeakageError):
        check_no_leakage(w, CONTEXT_LEN, HORIZON)


def test_guard_rejects_truncated_context_that_still_precedes_target(series):
    # Same end point as a correct window but wrong length: the length check must catch it.
    origin = 1500
    ctx = series.iloc[origin - CONTEXT_LEN + 5 : origin]
    tgt = series.iloc[origin : origin + HORIZON]
    w = Window(origin, ctx.to_numpy(), tgt.to_numpy(), pd.DatetimeIndex(ctx.index), pd.DatetimeIndex(tgt.index))
    with pytest.raises(LeakageError):
        check_no_leakage(w, CONTEXT_LEN, HORIZON)


def test_make_window_refuses_out_of_range(series):
    with pytest.raises(ValueError):
        make_window(series, origin=10, context_len=CONTEXT_LEN, horizon=HORIZON)
    with pytest.raises(ValueError):
        make_window(series, origin=len(series) - 5, context_len=CONTEXT_LEN, horizon=HORIZON)


def test_rolling_origins_refuses_short_series():
    with pytest.raises(ValueError):
        rolling_origins(n=300, horizon=24, n_origins=20, step=24, context_len=96)
