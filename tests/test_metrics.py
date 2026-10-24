import numpy as np

from btvlm.evaluation import metrics as M
from btvlm.evaluation.stats import bootstrap_ci, paired_bootstrap_diff


def cube(n=20, a=5, b=15):
    m = np.zeros((n, n, n), bool)
    m[a:b, a:b, a:b] = True
    return m


def test_dice_identical_and_disjoint_and_empty():
    g = cube()
    assert M.dice(g, g) == 1.0
    assert M.dice(g, ~g) == 0.0
    e = np.zeros_like(g)
    assert M.dice(e, e) == 1.0 and M.dice(g, e) == 0.0


def test_hd95():
    g = cube()
    assert M.hd95(g, g) == 0.0
    shifted = np.roll(g, 3, axis=0)
    assert 2.5 <= M.hd95(shifted, g) <= 3.5
    assert M.hd95(g, np.zeros_like(g)) == M.HD95_PENALTY
    assert M.hd95(np.zeros_like(g), np.zeros_like(g)) == 0.0


def test_sens_prec_nan_conventions():
    g, e = cube(), np.zeros((20, 20, 20), bool)
    assert np.isnan(M.sensitivity(g, e)) and np.isnan(M.precision(e, g))
    assert M.sensitivity(g, g) == 1.0 and M.precision(g, g) == 1.0


def test_segmentation_metrics_keys():
    g = np.stack([cube(), cube(a=7, b=13), np.zeros((20,) * 3, bool)])
    out = M.segmentation_metrics(g, g)
    assert out["dice_WT"] == 1.0 and out["dice_ET"] == 1.0 and out["hd95_ET"] == 0.0


def test_bootstrap():
    rng = np.random.default_rng(0)
    x = rng.normal(0.8, 0.1, 200)
    lo, hi = bootstrap_ci(np.mean, x, n_boot=300)
    assert lo < x.mean() < hi
    y = rng.integers(0, 2, 200)
    from sklearn.metrics import roc_auc_score
    s = y + rng.normal(0, 1, 200)
    r = paired_bootstrap_diff(roc_auc_score, y, s, rng.normal(size=200), n_boot=200)
    assert r["diff"] > 0
