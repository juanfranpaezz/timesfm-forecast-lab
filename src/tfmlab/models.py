"""Model wrappers: zero-shot TimesFM 2.5 and the statsforecast baselines.

Both expose plain NumPy in / NumPy out so the backtest loop does not depend on either
library's data-frame conventions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

QUANTILES = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
DEFAULT_CHECKPOINT = "google/timesfm-2.5-200m-pytorch"  # Apache-2.0 weights


class TimesFMForecaster:
    """Zero-shot TimesFM 2.5 (200M, PyTorch, CPU). The checkpoint is loaded lazily once."""

    name = "TimesFM-2.5-200M"

    def __init__(self, context_len: int, max_horizon: int, checkpoint: str = DEFAULT_CHECKPOINT):
        self.context_len = context_len
        self.max_horizon = max_horizon
        self.checkpoint = checkpoint
        self._model = None

    def _load(self):
        if self._model is None:
            import timesfm
            import torch

            torch.manual_seed(0)
            model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(self.checkpoint)
            model.compile(
                timesfm.ForecastConfig(
                    max_context=self.context_len,
                    max_horizon=self.max_horizon,
                    normalize_inputs=True,
                    use_continuous_quantile_head=True,
                    force_flip_invariance=True,
                    infer_is_positive=False,
                    fix_quantile_crossing=True,
                )
            )
            self._model = model
        return self._model

    def forecast(self, contexts: list[np.ndarray], horizon: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (point (B, h), quantiles (B, h, 9)) for the 0.1 .. 0.9 deciles."""
        if horizon > self.max_horizon:
            raise ValueError(f"horizon {horizon} > max_horizon {self.max_horizon}")
        for c in contexts:
            if len(c) > self.context_len:
                raise ValueError(f"context length {len(c)} > configured {self.context_len}")
        model = self._load()
        inputs = [np.asarray(c, dtype="float32") for c in contexts]
        point, quant = model.forecast(horizon=horizon, inputs=inputs)
        point = np.asarray(point, dtype="float64")[:, :horizon]
        quant = np.asarray(quant, dtype="float64")[:, :horizon, :]
        if quant.shape[-1] == 10:  # column 0 is the mean, columns 1..9 are the deciles
            quant = quant[:, :, 1:]
        if quant.shape != (len(contexts), horizon, 9):
            raise RuntimeError(f"unexpected quantile shape {quant.shape}")
        return point, quant


class StatsBaselines:
    """Seasonal naive, AutoETS and AutoTheta fitted on each context window."""

    names = ("SeasonalNaive", "AutoETS", "AutoTheta")

    def __init__(self, season_length: int = 24, freq: str = "h"):
        self.season_length = season_length
        self.freq = freq

    def forecast(self, context: np.ndarray, start: pd.Timestamp, horizon: int) -> dict[str, np.ndarray]:
        from statsforecast import StatsForecast
        from statsforecast.models import AutoETS, AutoTheta, SeasonalNaive

        m = self.season_length
        models = [SeasonalNaive(season_length=m), AutoETS(season_length=m), AutoTheta(season_length=m)]
        df = pd.DataFrame(
            {
                "unique_id": "y",
                "ds": pd.date_range(start, periods=len(context), freq=self.freq),
                "y": np.asarray(context, dtype="float64"),
            }
        )
        sf = StatsForecast(models=models, freq=self.freq, n_jobs=1, fallback_model=SeasonalNaive(season_length=m))
        out = sf.forecast(df=df, h=horizon)
        return {name: out[name].to_numpy(dtype="float64") for name in self.names}
