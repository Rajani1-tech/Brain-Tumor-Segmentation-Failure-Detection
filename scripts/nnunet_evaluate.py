"""Score nnU-Net predictions (label maps 1=ED,2=NCR,3=ET) against original BraTS GT on a split."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm

from btvlm.cli import get_cfg
from btvlm.data.splits import load_split_ids
from btvlm.data.validate import index_patients, patient_files
from btvlm.evaluation.evaluate import summarize
from btvlm.evaluation.metrics import REGIONS, segmentation_metrics

def extra(ap):
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--split", required=True, choices=["detect", "test", "val"])
    ap.add_argument("--tag", default="nnunet_3d_fullres")

cfg, args = get_cfg(__doc__, extra)
idx = index_patients(cfg.paths.data_root)
def regions(m):  # nnU-Net labels (1=ED,2=NCR,3=ET) -> channels in REGIONS order
    d = {"WT": m > 0, "TC": np.isin(m, [2, 3]), "ET": m == 3}
    return np.stack([d[r] for r in REGIONS])
rows = []
for pid in tqdm(load_split_ids(cfg.paths.splits_dir, args.split)):
    pred = regions(np.asarray(nib.load(str(Path(args.pred_dir) / f"{pid}.nii.gz")).dataobj).astype(np.uint8))
    g = np.asarray(nib.load(str(patient_files(idx[pid])["seg"])).dataobj)
    gd = {"WT": g > 0, "TC": np.isin(g, [1, 4]), "ET": g == 4}
    gt = np.stack([gd[r] for r in REGIONS])
    rows.append({"patient_id": pid, "split": args.split, **segmentation_metrics(pred, gt)})
df = pd.DataFrame(rows)
out = Path(cfg.paths.results) / args.tag; out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / f"metrics_{args.split}.csv", index=False)
(out / f"summary_{args.split}.json").write_text(json.dumps(summarize(df, cfg.failure.n_boot), indent=2))
print(df[[c for c in df.columns if c.startswith(("dice_", "hd95_"))]].agg(["mean", "std"]).round(3).T)
