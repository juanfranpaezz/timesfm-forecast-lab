"""Rolling-origin windows and the leakage guard.

A window at integer position ``origin`` uses
  context = series[origin - context_len : origin]      (ends strictly BEFORE origin)
  target  = series[origin : origin + horizon]          (starts AT origin)
so the last context timestamp is always earlier than the first target timestamp.
``check_no_leakage`` re-derives that property from the timestamps themselves and is
called on every window inside the backtest loop, not only in the tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class LeakageError(AssertionError):
    """Raised when a context window overlaps or touches its forecast target."""


@dataclass(frozen=True)
class Window:
    origin: int
    context: np.ndarray
    target: np.ndarray
    context_index: pd.DatetimeIndex
    target_index: pd.DatetimeIndex

    @property
    def origin_time(self) -> pd.Timestamp:
        return self.target_index[0]


def rolling_origins(n: int, horizon: int, n_origins: int, step: int, context_len: int) -> list[int]:
    """Forecast origins in the most recent part of a series of length ``n``.

    The last origin leaves exactly ``horizon`` points for its target; earlier origins are
    spaced ``step`` points apart. Returned in chronological order.
    """
    if n_origins < 1 or step < 1 or horizon < 1 or context_len < 1:
        raise ValueError("n_origins, step, horizon and context_len must be positive")
    last = n - horizon
    origins = [last - k * step for k in range(n_origins)]
    if min(origins) - context_len < 0:
        raise ValueError(
            f"series too short: need {context_len + (n_origins - 1) * step + horizon} points, have {n}"
        )
    return sorted(origins)


def make_window(series: pd.Series, origin: int, context_len: int, horizon: int) -> Window:
    if origin - context_len < 0 or origin + horizon > len(series):
        raise ValueError(f"origin {origin} out of range for context {context_len}, horizon {horizon}")
    ctx = series.iloc[origin - context_len : origin]
    tgt = series.iloc[origin : origin + horizon]
    return Window(
        origin=origin,
        context=ctx.to_numpy(dtype="float64"),
        target=tgt.to_numpy(dtype="float64"),
        context_index=pd.DatetimeIndex(ctx.index),
        target_index=pd.DatetimeIndex(tgt.index),
    )


def check_no_leakage(window: Window, context_len: int, horizon: int) -> None:
    """Raise LeakageError unless the context ends strictly before the target starts.

    Three independent checks, each derived from the window's own timestamps/values:
      1. the last context timestamp is earlier than the first target timestamp;
      2. the two timestamp sets are disjoint;
      3. lengths equal the requested context_len / horizon (a shifted slice that also
         changed length would otherwise slip through checks 1-2).
    """
    if len(window.context) != context_len or len(window.context_index) != context_len:
        raise LeakageError(f"context length {len(window.context)} != {context_len}")
    if len(window.target) != horizon or len(window.target_index) != horizon:
        raise LeakageError(f"target length {len(window.target)} != {horizon}")
    if not window.context_index[-1] < window.target_index[0]:
        raise LeakageError(
            f"context ends at {window.context_index[-1]} which is not before target start "
            f"{window.target_index[0]} (origin {window.origin})"
        )
    overlap = window.context_index.intersection(window.target_index)
    if len(overlap) > 0:
        raise LeakageError(f"context and target share {len(overlap)} timestamps (origin {window.origin})")
