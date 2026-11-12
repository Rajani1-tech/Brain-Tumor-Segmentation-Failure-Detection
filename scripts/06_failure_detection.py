"""Failure detection: fit on DETECT + VAL, evaluate on TEST once."""
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from btvlm.cli import get_cfg
from btvlm.evaluation.stats import paired_bootstrap_diff
from btvlm.failure.detector import feature_columns, fit_detector, score_metrics

cfg, _ = get_cfg(__doc__)

fdir = Path(cfg.paths.results) / cfg.run_name / "features"
out = Path(cfg.paths.results) / cfg.run_name / "failure"
out.mkdir(parents=True, exist_ok=True)


def load(split):
    unc = pd.read_csv(fdir / f"unc_{split}.csv")
    vlm = pd.read_csv(fdir / f"vlm_{split}.csv")

    for name, df in [("uncertainty", unc), ("VLM", vlm)]:
        if df["patient_id"].duplicated().any():
            raise ValueError(f"Duplicate patient IDs in {name} {split}")

    df = unc.merge(
        vlm,
        on="patient_id",
        how="inner",
        validate="one_to_one",
        suffixes=("", "_vlm"),
    )

    if len(df) != len(unc) or len(df) != len(vlm):
        raise ValueError(f"Patient mismatch while merging {split}")

    return df


# Fit data: DETECT + VAL only.
dd = pd.concat(
    [load(sp) for sp in cfg.failure.fit_splits],
    ignore_index=True,
)

if dd["patient_id"].duplicated().any():
    raise ValueError("Duplicate patient IDs across fitting splits")

# Test data is loaded only for the final evaluation.
import os, subprocess
from datetime import datetime
assert "test" not in list(cfg.failure.fit_splits), "test must never be in the fit splits"
lock = out / "RUN_ONCE.lock"
if lock.exists() and os.environ.get("ALLOW_RERUN") != "1":
    raise SystemExit(f"{lock} exists: the test evaluation was already run. Re-running turns the test set "
                     "into a development set. If a run crashed before printing any metrics, delete the lock "
                     "and say so in the paper.")
if subprocess.check_output(["git", "status", "--porcelain"]).decode().strip():
    raise SystemExit("Uncommitted changes: commit and tag the final code before the one-shot run.")
lock.write_text(json.dumps({"time": datetime.now().isoformat(),
                            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()}, indent=2))
dt = load("test")

# Confirm exact feature definitions.
expected_vlm = [
    "feat_vlm_glioma_logodds",
    "feat_vlm_class_entropy",
    "feat_vlm_p_other_tumour",
]
assert feature_columns(dd, "vlm") == expected_vlm
assert feature_columns(dd, "combined") == [
    "feat_unc_WT_ent_in",
    *expected_vlm,
]

kinds = ["uncertainty", "vlm", "combined", "size"]

print("Fit splits:", cfg.failure.fit_splits)
print("Fit patients:", len(dd))
print("Test patients:", len(dt))
print("VLM features:", expected_vlm)
print("Combined features:", feature_columns(dd, "combined"))
print("Logistic regression: fixed C=0.1")

primary = cfg.failure.dice_threshold
thresholds = list(dict.fromkeys(
    [primary, *cfg.failure.sensitivity_thresholds]
))

for thr in thresholds:
    yd = (dd.gt_dice_WT < thr).astype(int).to_numpy()
    yt = (dt.gt_dice_WT < thr).astype(int).to_numpy()

    print(
        f"\n=== Failure := WT Dice < {thr} "
        f"{'(PRIMARY)' if thr == primary else '(sensitivity)'} ==="
    )
    print(f"Fit: {yd.sum()}/{len(yd)} failures")
    print(f"Test: {yt.sum()}/{len(yt)} failures")

    if yd.sum() < 10 or (1 - yd).sum() < 10:
        print("Skipping: insufficient class representation in fitting data.")
        continue

    if yt.sum() == 0 or yt.sum() == len(yt):
        print("Skipping: test set contains only one class.")
        continue

    if yt.sum() < 10:
        print("WARNING: Fewer than 10 test failures; CIs may be wide.")

    scores = {}

    # Training-free baseline: raw WT predictive entropy.
    scores["raw_entropy"] = dt["feat_unc_WT_ent_in"].to_numpy()

    # Learned detectors: fixed logistic regression, C=0.1.
    for kind in kinds:
        cols = feature_columns(dd, kind)
        model = fit_detector(dd[cols].to_numpy(), yd, cfg.seed)
        scores[kind] = model.decision_function(
            dt[cols].to_numpy()
        )

    res = {}

    for name, values in scores.items():
        res[name] = score_metrics(
            yt,
            values,
            list(cfg.failure.fpr_targets),
            cfg.failure.n_boot,
            cfg.seed,
        )

        print(
            f"{name:18s} "
            f"AUROC {res[name]['auroc']['value']:.3f} "
            f"[{res[name]['auroc']['ci_low']:.3f},"
            f"{res[name]['auroc']['ci_high']:.3f}]  "
            f"AUPRC {res[name]['auprc']['value']:.3f}"
        )

    # Paired comparisons on the same held-out test patients.
    for comparator in ["raw_entropy", "uncertainty", "vlm"]:
        for metric, fn in [
            ("auroc", roc_auc_score),
            ("auprc", average_precision_score),
        ]:
            key = f"paired_combined_vs_{comparator}_{metric}"
            res[key] = paired_bootstrap_diff(
                fn, yt, scores["combined"], scores[comparator],
                cfg.failure.n_boot,
            )

    tag = f"thr{thr}"

    (out / f"summary_{tag}.json").write_text(
        json.dumps(res, indent=2)
    )

    pd.DataFrame({
        "patient_id": dt.patient_id,
        "y_fail": yt,
        **scores,
    }).to_csv(out / f"scores_{tag}.csv", index=False)

print("\nEvaluation complete.")
