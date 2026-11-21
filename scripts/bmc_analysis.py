"""EXPLORATORY BiomedCLIP vs HLIP analysis by repeated cross-validation (see paper/biomedclip_plan.md).
Run in the project .venv:  python scripts/bmc_analysis.py
Never fits a model on test labels in a final-evaluation sense: pooled scores are out-of-fold. Reports both
pool A (val+detect+test, n=439) and pool B (detect+val, n=282). Writes JSON next to the frozen results."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from btvlm.evaluation.stats import paired_bootstrap_diff
from btvlm.failure.detector import fit_detector, score_metrics

FEAT = Path("results/unet3d_seed42/features")
OUT = Path("results/unet3d_seed42/failure")
BMC = ["feat_bmc_tumour_margin", "feat_bmc_prompt_entropy", "feat_bmc_margin_sd"]
HLIP = ["feat_vlm_glioma_logodds", "feat_vlm_class_entropy", "feat_vlm_p_other_tumour"]
ENT = "feat_unc_WT_ent_in"
N_REPEATS, N_BOOT, SEED = 10, 2000, 42


def load(split):
    unc = pd.read_csv(FEAT / f"unc_{split}.csv")
    df = unc.merge(pd.read_csv(FEAT / f"vlm_{split}.csv"), on="patient_id", validate="one_to_one")
    df = df.merge(pd.read_csv(FEAT / f"bmc_{split}.csv"), on="patient_id", validate="one_to_one")
    if len(df) != len(unc) or df.patient_id.duplicated().any():
        raise ValueError(f"patient mismatch in {split}")
    return df.assign(split=split)


def oof_scores(X, y):
    s = np.zeros(len(y))
    for r in range(N_REPEATS):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(X, y):
            s[te] += fit_detector(X[tr], y[tr], SEED).decision_function(X[te])
    return s / N_REPEATS


def analyse(df, name, thr):
    y = (df.gt_dice_WT < thr).astype(int).to_numpy()
    print(f"\n=== pool {name} | WT Dice < {thr} | n={len(y)} | failures={y.sum()} ===")
    sets = {"raw_entropy": None, "bmc_only": BMC, "combined_bmc": [ENT] + BMC,
            "hlip_only": HLIP, "combined_hlip": [ENT] + HLIP}
    sc = {k: (df[ENT].to_numpy() if c is None else oof_scores(df[c].to_numpy(), y)) for k, c in sets.items()}
    res = {}
    for k, s in sc.items():
        res[k] = score_metrics(y, s, [0.05, 0.10], N_BOOT, SEED)
        a = res[k]["auroc"]
        print(f"{k:14s} AUROC {a['value']:.3f} [{a['ci_low']:.3f},{a['ci_high']:.3f}]  AUPRC {res[k]['auprc']['value']:.3f}")
    for comp, ref in (("combined_bmc", "raw_entropy"), ("combined_hlip", "raw_entropy"), ("combined_bmc", "combined_hlip")):
        for mname, fn in (("auroc", roc_auc_score), ("auprc", average_precision_score)):
            d = paired_bootstrap_diff(fn, y, sc[comp], sc[ref], N_BOOT, seed=SEED)
            res[f"paired_{comp}_vs_{ref}_{mname}"] = d
            if mname == "auroc":
                print(f"  {comp} - {ref}: AUROC diff {d['diff']:+.3f} [{d['ci_low']:+.3f},{d['ci_high']:+.3f}] "
                      f"p={d['p_boot']:.3f} ({d['n_valid']}/{d['n_requested']})")
    (OUT / f"exploratory_bmc_pool{name}_thr{thr}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    splits = json.load(open("splits/splits.json"))
    frames = {s: load(s) for s in ("val", "detect", "test")}
    for s, f in frames.items():
        assert set(f.patient_id) == set(splits[s]), f"{s}: ids do not match the frozen split"
        feats = [c for c in f.columns if c.startswith("feat_bmc_")]
        print(s, len(f), "NaN:", int(f[feats].isna().sum().sum()), "| SD:", f[feats].std().round(2).to_dict())
    OUT.mkdir(parents=True, exist_ok=True)
    for thr in (0.85, 0.90):
        analyse(pd.concat(frames.values(), ignore_index=True), "A", thr)
        analyse(pd.concat([frames["detect"], frames["val"]], ignore_index=True), "B", thr)
    print("\nEXPLORATORY: report with the plan in paper/biomedclip_plan.md; two VLMs examined, no multiplicity correction.")
