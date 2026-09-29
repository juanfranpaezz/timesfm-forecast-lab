"""The rolling-origin backtest loop. The leakage guard runs on every window."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .metrics import mase, paired_bootstrap_ci, pinball_loss, smape, win_rate
from .models import QUANTILES, StatsBaselines, TimesFMForecaster
from .windows import Window, check_no_leakage, make_window, rolling_origins


@dataclass
class BacktestConfig:
    context_len: int = 1024
    horizons: tuple[int, ...] = (24, 168)
    n_origins: int = 20
    step: int = 72
    season_length: int = 24
    n_boot: int = 5000
    seed: int = 0


@dataclass
class BacktestResult:
    per_origin: pd.DataFrame
    summary: pd.DataFrame
    paired: pd.DataFrame
    last_window: Window
    last_forecasts: dict[str, np.ndarray]  # model -> (h_max,) point; plus "TimesFM_q" -> (h_max, 9)
    wall_seconds: float
    origins: list[int] = field(default_factory=list)


def run_backtest(
    series: pd.Series,
    cfg: BacktestConfig,
    tfm: TimesFMForecaster,
    baselines: StatsBaselines,
    log=print,
) -> BacktestResult:
    t0 = time.perf_counter()
    h_max = max(cfg.horizons)
    origins = rolling_origins(len(series), h_max, cfg.n_origins, cfg.step, cfg.context_len)
    log(f"{len(origins)} origins from {series.index[origins[0]]} to {series.index[origins[-1]]}")

    # Windows at the longest horizon; shorter horizons are prefixes of the same target.
    windows = [make_window(series, o, cfg.context_len, h_max) for o in origins]
    for w in windows:
        check_no_leakage(w, cfg.context_len, h_max)

    # Baselines: one fit per origin, forecast h_max, slice per horizon.
    base_fc: dict[int, dict[str, np.ndarray]] = {}
    for i, w in enumerate(windows):
        base_fc[w.origin] = baselines.forecast(w.context, w.context_index[0], h_max)
        log(f"  baselines fitted at origin {i + 1}/{len(windows)} ({w.origin_time})")

    rows = []
    last_forecasts: dict[str, np.ndarray] = {}
    for h in cfg.horizons:
        # Re-derive the windows at this horizon and run the guard again (cheap, explicit).
        hw = [make_window(series, o, cfg.context_len, h) for o in origins]
        for w in hw:
            check_no_leakage(w, cfg.context_len, h)
        point, quant = tfm.forecast([w.context for w in hw], h)
        log(f"  TimesFM forecast done for horizon {h}")
        for i, w in enumerate(hw):
            preds = {tfm.name: point[i]}
            preds.update({k: v[:h] for k, v in base_fc[w.origin].items()})
            for name, yhat in preds.items():
                rows.append(
                    {
                        "origin": w.origin,
                        "origin_time": w.origin_time,
                        "horizon": h,
                        "model": name,
                        "mase": mase(w.target, yhat, w.context, m=cfg.season_length),
                        "smape": smape(w.target, yhat),
                        "pinball": pinball_loss(w.target, quant[i], QUANTILES) if name == tfm.name else np.nan,
                    }
                )
            if h == h_max and i == len(hw) - 1:
                last_forecasts = dict(preds)
                last_forecasts["TimesFM_q"] = quant[i]

    per_origin = pd.DataFrame(rows)
    summary = (
        per_origin.groupby(["horizon", "model"], sort=False)[["mase", "smape", "pinball"]]
        .mean()
        .reset_index()
    )
    summary = summary.sort_values(["horizon", "mase"]).reset_index(drop=True)

    paired_rows = []
    for h in cfg.horizons:
        sub = per_origin[per_origin["horizon"] == h].pivot(index="origin", columns="model", values="mase")
        a = sub[tfm.name].to_numpy()
        for name in baselines.names:
            b = sub[name].to_numpy()
            mean_d, lo, hi = paired_bootstrap_ci(a, b, n_boot=cfg.n_boot, seed=cfg.seed)
            paired_rows.append(
                {
                    "horizon": h,
                    "baseline": name,
                    "n_origins": len(a),
                    "timesfm_win_rate": win_rate(a, b),
                    "mase_diff_mean": mean_d,
                    "ci95_low": lo,
                    "ci95_high": hi,
                }
            )
    paired = pd.DataFrame(paired_rows)
    return BacktestResult(
        per_origin=per_origin,
        summary=summary,
        paired=paired,
        last_window=windows[-1],
        last_forecasts=last_forecasts,
        wall_seconds=time.perf_counter() - t0,
        origins=origins,
    )
