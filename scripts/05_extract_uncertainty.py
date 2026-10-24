"""Phase 5: TTA uncertainty features (+ GT-derived labels for evaluation only) for detect/test."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from btvlm.cli import get_cfg
from btvlm.data.dataset import get_loader
from btvlm.evaluation.infer import load_model
from btvlm.evaluation.metrics import segmentation_metrics
from btvlm.failure.uncertainty import tta_probs, uncertainty_features

def extra(ap):
    ap.add_argument("--splits", nargs="+", default=["detect", "test"])
    ap.add_argument("--ckpt", default="best.pt")

cfg, args = get_cfg(__doc__, extra)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model(cfg, Path(cfg.paths.checkpoints) / cfg.run_name / args.ckpt, device)
out = Path(cfg.paths.results) / cfg.run_name / "features"; out.mkdir(parents=True, exist_ok=True)

for split in args.splits:
    rows = []
    for b in tqdm(get_loader(cfg, split), desc=split):
        probs_t = tta_probs(model, b["image"], cfg, device)
        feats = uncertainty_features(probs_t, cfg.infer.threshold)
        pred = (probs_t[0] > cfg.infer.threshold).cpu().numpy()
        gt = segmentation_metrics(pred, b["label"][0].numpy().astype(bool), with_hd95=False)
        # `gt_*` columns are labels for evaluation ONLY; the detector never receives them as inputs.
        rows.append({"patient_id": b["id"][0], "split": split, **feats,
                     **{f"gt_{k}": v for k, v in gt.items()}})
    pd.DataFrame(rows).to_csv(out / f"unc_{split}.csv", index=False)
    print("saved", out / f"unc_{split}.csv")
