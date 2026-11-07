"""DEV ONLY: cross-validated failure detection on detect+val. Never reads the test file."""
import sys
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

thr = float(sys.argv[1]) if len(sys.argv) > 1 else 0.85
f = "results/unet3d_seed42/features/"
d = pd.concat([pd.read_csv(f + "unc_detect.csv"), pd.read_csv(f + "unc_val.csv")], ignore_index=True)
y = (d.gt_dice_WT < thr).astype(int).to_numpy()
print(f"threshold {thr} | pool {len(d)} | failures {y.sum()}")
unc = [c for c in d.columns if c.startswith("feat_unc_")]
sets = {"raw WT entropy (no training)": None,
        "simple: predicted volumes": [c for c in unc if c.endswith("log_vox")],
        "uncertainty: WT features only": [c for c in unc if "_WT_" in c],
        "uncertainty: all": unc}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
for name, cols in sets.items():
    if cols is None:
        s = d["feat_unc_WT_ent_in"].to_numpy()
    else:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
        s = cross_val_predict(m, d[cols].to_numpy(), y, cv=cv, method="decision_function")
    print(f"{name:32s} AUROC {roc_auc_score(y, s):.3f}   AUPRC {average_precision_score(y, s):.3f}")
