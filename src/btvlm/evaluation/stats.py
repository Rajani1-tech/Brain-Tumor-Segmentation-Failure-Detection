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

def paired_bootstrap_diff(fn, y, score_a, score_b,
                          n_boot=2000, alpha=0.05, seed=0):
    """Paired patient-bootstrap CI for metric(a) - metric(b)."""
    rng = np.random.default_rng(seed)
    y, a, b = map(np.asarray, (y, score_a, score_b))

    # Actual observed difference on the original test set.
    observed = float(fn(y, a) - fn(y, b))

    n = len(y)
    diffs = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            d = fn(y[idx], a[idx]) - fn(y[idx], b[idx])
        except ValueError:
            continue

        if np.isfinite(d):
            diffs.append(d)

    if not diffs:
        return {
            "diff": observed,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_boot": float("nan"),
            "n_valid": 0,
            "n_requested": n_boot,
        }

    diffs = np.asarray(diffs)

    lo, hi = np.percentile(
        diffs,
        [100 * alpha / 2, 100 * (1 - alpha / 2)]
    )

    n_valid = len(diffs)

    p_lower = (np.count_nonzero(diffs <= 0) + 1) / (n_valid + 1)
    p_upper = (np.count_nonzero(diffs >= 0) + 1) / (n_valid + 1)

    p = min(1.0, 2 * min(p_lower, p_upper))

    return {
        "diff": observed,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_boot": float(min(p, 1)),
        "n_valid": len(diffs),
        "n_requested": n_boot,
    }