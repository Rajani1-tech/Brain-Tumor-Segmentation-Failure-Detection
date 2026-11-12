"""Failure detectors with preregistered fixed logistic-regression settings."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from btvlm.evaluation.stats import bootstrap_ci


def sens_at_fpr(y, s, fpr_target):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_target, fpr, tpr))


def feature_columns(df, kind):
    unc = [c for c in df.columns if c.startswith("feat_unc_")]
    vlm = [
        "feat_vlm_glioma_logodds",
        "feat_vlm_class_entropy",
        "feat_vlm_p_other_tumour",
    ]

    missing = [c for c in vlm if c not in df.columns]
    if kind in ("vlm", "combined") and missing:
        raise ValueError(f"Missing preregistered VLM features: {missing}")

    if kind == "uncertainty":
        return unc
    if kind == "vlm":
        return vlm
    if kind == "combined":
        return ["feat_unc_WT_ent_in"] + vlm
    if kind == "size":
        return [c for c in unc if c.endswith("_log_vox")]
    raise ValueError(f"Unknown detector kind: {kind}")


def fit_detector(X, y, seed=42):
    pipe = Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=5000,
            random_state=seed,
        )),
    ])
    return pipe.fit(X, y)


def score_metrics(y, s, fpr_targets, n_boot=2000, seed=0):
    out = {}
    fns = {
        "auroc": roc_auc_score,
        "auprc": average_precision_score,
        **{
            f"sens@fpr{int(t * 100)}": (
                lambda y_, s_, t=t: sens_at_fpr(y_, s_, t)
            )
            for t in fpr_targets
        },
    }
    for name, fn in fns.items():
        lo, hi = bootstrap_ci(fn, y, s, n_boot=n_boot, seed=seed)
        out[name] = dict(
            value=float(fn(y, s)),
            ci_low=lo,
            ci_high=hi,
        )
    return out
