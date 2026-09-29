"""Run the rolling-origin backtest and write results/*.csv, results/*.png, results/run_info.json.

Usage:  python scripts/run_backtest.py [--n-origins 20] [--context-len 1024] [--step 72]
                                       [--horizons 24 168] [--checkpoint google/timesfm-2.5-200m-pytorch]
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tfmlab.backtest import BacktestConfig, run_backtest  # noqa: E402
from tfmlab.data import RAW_PATH, load_series, verify_checksum  # noqa: E402
from tfmlab.models import DEFAULT_CHECKPOINT, StatsBaselines, TimesFMForecaster  # noqa: E402

RESULTS = ROOT / "results"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-origins", type=int, default=20)
    p.add_argument("--context-len", type=int, default=1024)
    p.add_argument("--step", type=int, default=72, help="hours between consecutive origins")
    p.add_argument("--horizons", type=int, nargs="+", default=[24, 168])
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target", default="OT")
    return p.parse_args()


def plot_mase_by_origin(per_origin, path: Path) -> None:
    horizons = sorted(per_origin["horizon"].unique())
    fig, axes = plt.subplots(len(horizons), 1, figsize=(10, 3.2 * len(horizons)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, h in zip(axes, horizons):
        sub = per_origin[per_origin["horizon"] == h]
        for name, g in sub.groupby("model", sort=False):
            ax.plot(g["origin_time"], g["mase"], marker="o", ms=3, lw=1, label=name)
        ax.axhline(1.0, color="grey", lw=0.8, ls="--")
        ax.set_ylabel(f"MASE, h={h}")
        ax.grid(alpha=0.3)
    axes[0].legend(ncol=4, fontsize=8)
    axes[-1].set_xlabel("forecast origin")
    fig.suptitle("Per-origin MASE (lower is better; dashed = seasonal naive in-sample level)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_example(result, path: Path, tfm_name: str) -> None:
    w = result.last_window
    fc = result.last_forecasts
    fig, ax = plt.subplots(figsize=(11, 4))
    tail = 24 * 7
    ax.plot(w.context_index[-tail:], w.context[-tail:], color="black", lw=1, label="context (last 7 days)")
    ax.plot(w.target_index, w.target, color="black", lw=1.5, ls=":", label="actual")
    q = fc["TimesFM_q"]
    ax.fill_between(w.target_index, q[:, 0], q[:, -1], color="tab:blue", alpha=0.15, label="TimesFM 10-90%")
    ax.plot(w.target_index, fc[tfm_name], color="tab:blue", lw=1.5, label="TimesFM median")
    for name, color in (("SeasonalNaive", "tab:grey"), ("AutoETS", "tab:orange"), ("AutoTheta", "tab:green")):
        ax.plot(w.target_index, fc[name], lw=1, color=color, label=name)
    ax.axvline(w.origin_time, color="red", lw=0.8)
    ax.set_title(f"Last origin {w.origin_time}: {len(w.target)} h ahead")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    if not RAW_PATH.exists():
        print("data missing: run scripts/download_data.py first", file=sys.stderr)
        return 2
    if not verify_checksum():
        print("data checksum mismatch: re-run scripts/download_data.py", file=sys.stderr)
        return 2
    series = load_series(RAW_PATH, column=args.target)
    cfg = BacktestConfig(
        context_len=args.context_len,
        horizons=tuple(args.horizons),
        n_origins=args.n_origins,
        step=args.step,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    tfm = TimesFMForecaster(context_len=cfg.context_len, max_horizon=max(cfg.horizons), checkpoint=args.checkpoint)
    baselines = StatsBaselines(season_length=cfg.season_length)
    RESULTS.mkdir(exist_ok=True)

    result = run_backtest(series, cfg, tfm, baselines)

    result.per_origin.to_csv(RESULTS / "backtest_per_origin.csv", index=False)
    result.summary.to_csv(RESULTS / "summary.csv", index=False)
    result.paired.to_csv(RESULTS / "paired_comparison.csv", index=False)
    plot_mase_by_origin(result.per_origin, RESULTS / "mase_by_origin.png")
    plot_example(result, RESULTS / "example_forecast.png", tfm.name)

    from importlib.metadata import version as pkg_version

    import statsforecast
    import torch

    info = {
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "wall_seconds": round(result.wall_seconds, 1),
        "n_origins": len(result.origins),
        "context_len": cfg.context_len,
        "horizons": list(cfg.horizons),
        "step_hours": cfg.step,
        "season_length": cfg.season_length,
        "n_boot": cfg.n_boot,
        "seed": cfg.seed,
        "target": args.target,
        "checkpoint": args.checkpoint,
        "first_origin": str(series.index[result.origins[0]]),
        "last_origin": str(series.index[result.origins[-1]]),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "timesfm": pkg_version("timesfm"),
        "statsforecast": statsforecast.__version__,
    }
    (RESULTS / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    print("\nSummary (mean over origins):")
    print(result.summary.to_string(index=False))
    print("\nPaired comparison (TimesFM - baseline, MASE):")
    print(result.paired.to_string(index=False))
    print(f"\nwall time {result.wall_seconds / 60:.1f} min; outputs in {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
