"""Failure detector: fit on the DETECT split only, evaluate once on TEST."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from btvlm.evaluation.stats import bootstrap_ci


def sens_at_fpr(y, s, fpr_target):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_target, fpr, tpr))


def feature_columns(df, kind):
    unc = [c for c in df.columns if c.startswith("feat_unc_")]
    vlm = [c for c in df.columns if c.startswith("feat_vlm_")]
    return {"uncertainty": unc, "vlm": vlm, "combined": unc + vlm}[kind]


def fit_detector(X, y, seed=42):
    pipe = Pipeline([("sc", StandardScaler()),
                     ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))])
    n_splits = int(min(5, y.sum(), (1 - y).sum()))
    if n_splits < 2:
        raise ValueError("Too few positives/negatives in DETECT split to tune the detector.")
    gs = GridSearchCV(pipe, {"clf__C": [0.01, 0.1, 1, 10]}, scoring="roc_auc",
                      cv=StratifiedKFold(n_splits, shuffle=True, random_state=seed))
    gs.fit(X, y)
    return gs.best_estimator_


def score_metrics(y, s, fpr_targets, n_boot=2000, seed=0):
    out = {}
    fns = {"auroc": roc_auc_score, "auprc": average_precision_score,
           **{f"sens@fpr{int(t * 100)}": (lambda y_, s_, t=t: sens_at_fpr(y_, s_, t)) for t in fpr_targets}}
    for name, fn in fns.items():
        lo, hi = bootstrap_ci(fn, y, s, n_boot=n_boot, seed=seed)
        out[name] = dict(value=float(fn(y, s)), ci_low=lo, ci_high=hi)
    return out
