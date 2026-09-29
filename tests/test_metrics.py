import numpy as np
import pytest

from tfmlab.metrics import mae, mase, paired_bootstrap_ci, pinball_loss, smape, win_rate


def test_mae_known_value():
    assert mae([1, 2, 3], [1, 4, 0]) == pytest.approx((0 + 2 + 3) / 3)


def test_smape_known_values():
    assert smape([100, 100], [100, 100]) == 0.0
    # |100-50| / (100+50) = 1/3 -> 200 * (1/3) / 2 terms averaged with an exact term (0)
    assert smape([100, 100], [50, 100]) == pytest.approx(200 * (1 / 3) / 2)
    assert smape([0.0], [0.0]) == 0.0  # zero/zero term counts as exact


def test_mase_is_one_for_seasonal_naive_on_repeating_pattern():
    # Context: a pure 24-periodic pattern plus one step of size 1 at the seam -> scale from context.
    m = 4
    insample = np.array([1, 2, 3, 4, 2, 3, 4, 5], dtype=float)  # seasonal diffs all = 1
    y = np.array([3, 4, 5, 6], dtype=float)
    yhat = y + 1.0  # MAE = 1 -> MASE = 1 / scale(1) = 1
    assert mase(y, yhat, insample, m=m) == pytest.approx(1.0)
    assert mase(y, y + 2.0, insample, m=m) == pytest.approx(2.0)


def test_mase_uses_only_the_context_for_scale():
    insample = np.array([0, 0, 0, 10, 0, 0, 0, 10], dtype=float)  # m=4 diffs all 0 -> undefined
    with pytest.raises(ValueError):
        mase([1.0], [2.0], insample, m=4)
    with pytest.raises(ValueError):
        mase([1.0], [2.0], np.array([1.0, 2.0]), m=4)  # too short


def test_pinball_loss_known_value():
    y = np.array([10.0])
    q = np.array([0.1, 0.5, 0.9])
    q_pred = np.array([[8.0, 10.0, 14.0]])
    # q=0.1, pred 8 <= y: loss 0.1*(10-8)=0.2 ; q=0.5 exact: 0 ; q=0.9, pred 14 > y: (1-0.9)*4=0.4
    assert pinball_loss(y, q_pred, q) == pytest.approx((0.2 + 0.0 + 0.4) / 3)
    with pytest.raises(ValueError):
        pinball_loss(y, np.array([[1.0, 2.0]]), q)


def test_win_rate_and_bootstrap_direction():
    a = np.array([1.0, 1.0, 1.0, 3.0])
    b = np.array([2.0, 2.0, 2.0, 2.0])
    assert win_rate(a, b) == 0.75
    mean_d, lo, hi = paired_bootstrap_ci(a, b, n_boot=2000, seed=1)
    assert mean_d == pytest.approx(-0.5)
    assert lo <= mean_d <= hi
    # deterministic under a fixed seed
    assert paired_bootstrap_ci(a, b, n_boot=2000, seed=1) == (mean_d, lo, hi)
    # a clearly worse method gives a CI entirely above zero
    _, lo2, _ = paired_bootstrap_ci(b + 5, b, n_boot=500, seed=2)
    assert lo2 > 0
