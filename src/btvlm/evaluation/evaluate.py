"""Per-patient evaluation: accuracy metrics + inference time + peak GPU memory."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from btvlm.data.dataset import get_loader
from btvlm.evaluation.infer import load_model, predict_probs
from btvlm.evaluation.metrics import segmentation_metrics
from btvlm.evaluation.stats import bootstrap_ci


def evaluate_loader(model, loader, cfg, device, with_hd95=True, desc="eval"):
    rows, cuda = [], device.type == "cuda"
    for batch in tqdm(loader, desc=desc, leave=False):
        gt = batch["label"][0].numpy().astype(bool)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        probs = predict_probs(model, batch["image"], cfg, device)
        if cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if not torch.isfinite(probs).all():
            raise RuntimeError(f"Non-finite predictions for {batch['id'][0]}")
        pred = (probs[0] > cfg.infer.threshold).cpu().numpy()
        rows.append({"patient_id": batch["id"][0], "infer_time_s": dt,
                     "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if cuda else np.nan,
                     **segmentation_metrics(pred, gt, with_hd95=with_hd95)})
    return pd.DataFrame(rows)


def summarize(df, n_boot=2000):
    out = {}
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) or c.startswith(("gt_vox", "pred_vox")):
            continue
        v = df[c].to_numpy(float)
        v = v[np.isfinite(v)]
        if len(v):
            lo, hi = bootstrap_ci(np.mean, v, n_boot=n_boot)
            out[c] = dict(mean=float(v.mean()), ci_low=lo, ci_high=hi, n=int(len(v)))
    return out


def evaluate_split(cfg, split, ckpt="best.pt", with_hd95=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(cfg, Path(cfg.paths.checkpoints) / cfg.run_name / ckpt, device)
    df = evaluate_loader(model, get_loader(cfg, split), cfg, device, with_hd95, desc=split)
    df.insert(1, "split", split)
    out = Path(cfg.paths.results) / cfg.run_name
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"metrics_{split}.csv", index=False)
    (out / f"summary_{split}.json").write_text(json.dumps(summarize(df, cfg.failure.n_boot), indent=2))
    return df
