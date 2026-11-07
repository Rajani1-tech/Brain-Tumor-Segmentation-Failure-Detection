"""Phase 5/6: uncertainty-only vs VLM-only vs combined failure detection.
Fit/tune on DETECT only; evaluate on TEST. Failure := WT Dice < threshold (from config)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from btvlm.cli import get_cfg
from btvlm.evaluation.stats import paired_bootstrap_diff
from btvlm.failure.detector import feature_columns, fit_detector, score_metrics

cfg, _ = get_cfg(__doc__)
fdir = Path(cfg.paths.results) / cfg.run_name / "features"
out = Path(cfg.paths.results) / cfg.run_name / "failure"; out.mkdir(parents=True, exist_ok=True)

def load(split):
    df = pd.read_csv(fdir / f"unc_{split}.csv")
    v = fdir / f"vlm_{split}.csv"
    return df.merge(pd.read_csv(v), on="patient_id") if v.exists() else df

dd = pd.concat([load(sp) for sp in cfg.failure.fit_splits], ignore_index=True)
dt = load("test")
kinds = ["uncertainty"] + (["vlm", "combined"] if feature_columns(dd, "vlm") else [])
if len(kinds) == 1:
    print("No VLM features found (features/vlm_*.csv) -> running uncertainty-only.")

primary = cfg.failure.dice_threshold
for thr in [primary, *cfg.failure.sensitivity_thresholds]:
    yd = (dd.gt_dice_WT < thr).astype(int).to_numpy()
    yt = (dt.gt_dice_WT < thr).astype(int).to_numpy()
    print(f"\n=== failure := WT Dice < {thr} {'(PRIMARY)' if thr == primary else '(sensitivity)'} ===")
    print(f"detect: {yd.sum()}/{len(yd)} failures | test: {yt.sum()}/{len(yt)} failures")
    if yt.sum() < 10:
        print("WARNING: <10 test failures -> wide CIs, interpret with great caution.")
    if yd.sum() < 10:
        print("Skipping: too few failures in DETECT to fit a detector."); continue

    scores, res = {}, {}
    # training-free baseline: mean predictive entropy inside predicted WT
    scores["baseline_entropy"] = dt["feat_unc_WT_ent_in"].to_numpy()
    for k in kinds:
        cols = feature_columns(dd, k)
        est = fit_detector(dd[cols].to_numpy(), yd, cfg.seed)
        scores[k] = est.decision_function(dt[cols].to_numpy())
    for k, s in scores.items():
        res[k] = score_metrics(yt, s, list(cfg.failure.fpr_targets), cfg.failure.n_boot)
        print(f"{k:18s} AUROC {res[k]['auroc']['value']:.3f} "
              f"[{res[k]['auroc']['ci_low']:.3f},{res[k]['auroc']['ci_high']:.3f}]  "
              f"AUPRC {res[k]['auprc']['value']:.3f}")
    if "combined" in scores:
        for name, fn in (("auroc", roc_auc_score), ("auprc", average_precision_score)):
            res[f"paired_combined_vs_uncertainty_{name}"] = paired_bootstrap_diff(
                fn, yt, scores["combined"], scores["uncertainty"], cfg.failure.n_boot)
        print("paired combined-uncertainty:", res["paired_combined_vs_uncertainty_auroc"])
    tag = f"thr{thr}"
    (out / f"summary_{tag}.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame({"patient_id": dt.patient_id, "y_fail": yt, **scores}).to_csv(out / f"scores_{tag}.csv", index=False)
