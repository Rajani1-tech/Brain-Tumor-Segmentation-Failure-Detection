"""Patient-level bootstrap confidence intervals and paired comparisons."""
import numpy as np


def bootstrap_ci(fn, *arrays, n_boot=2000, alpha=0.05, seed=0):
    """CI of fn(*arrays) resampling patients. Resamples where fn fails (e.g. one class) are skipped."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    n, vals = len(arrays[0]), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            v = fn(*[a[idx] for a in arrays])
        except ValueError:
            continue
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return tuple(np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)]).tolist())


def paired_bootstrap_diff(fn, y, score_a, score_b, n_boot=2000, alpha=0.05, seed=0):
    """CI + two-sided bootstrap p-value for fn(y, a) - fn(y, b) on the SAME resampled patients."""
    rng = np.random.default_rng(seed)
    y, a, b = map(np.asarray, (y, score_a, score_b))
    n, diffs = len(y), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            diffs.append(fn(y[idx], a[idx]) - fn(y[idx], b[idx]))
        except ValueError:
            continue
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return dict(diff=float(np.mean(diffs)), ci_low=float(lo), ci_high=float(hi), p_boot=float(min(p, 1)))
