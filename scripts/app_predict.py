"""Display data for ONE patient (runs in the training .venv; called by the Streamlit app).

Saves results/app_cache/<pid>.npz with, in the cropped RAS space used for evaluation:
  img    uint8 (4,D,H,W)  T1,T1ce,T2,FLAIR windowed for display
  gt     uint8 (3,D,H,W)  ground truth, channels [TC, WT, ET]
  unet   uint8 (3,D,H,W)  3D U-Net prediction (unless --no-unet)
  ent    float16 (D,H,W)  WT predictive entropy from 4 flip-TTA passes (with --entropy)
  nnunet uint8 (3,D,H,W)  nnU-Net prediction (with --nnunet-pred)
Existing arrays in the file are kept, so runs can add layers one at a time.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from monai import transforms as T

from btvlm.config import load_config
from btvlm.data.dataset import make_records
from btvlm.data.validate import MODS
from btvlm.evaluation.infer import load_model, predict_probs

ap = argparse.ArgumentParser()
ap.add_argument("--pid", required=True)
ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
ap.add_argument("--entropy", action="store_true")
ap.add_argument("--fast", action="store_true", help="sliding-window overlap 0.25 instead of the evaluated 0.5")
ap.add_argument("--no-unet", action="store_true")
ap.add_argument("--nnunet-pred", default="")
ap.add_argument("-c", "--config", nargs="+", default=["configs/default.yaml", "configs/unet3d.yaml"])
args = ap.parse_args()

t0 = time.time()
cfg = load_config(args.config)
if args.fast:
    cfg.infer.overlap = 0.25
device = torch.device(args.device)

rec = make_records(cfg.paths.data_root, [args.pid])[0]
use_pred = bool(args.nnunet_pred)
if use_pred:
    rec["pred"] = args.nnunet_pred
keys = MODS + ["label"] + (["pred"] if use_pred else [])
spatial = ["image", "label"] + (["pred"] if use_pred else [])
base = T.Compose([
    T.LoadImaged(keys=keys, image_only=True),
    T.EnsureChannelFirstd(keys=keys),
    T.ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),   # channels [TC, WT, ET]
    T.ConcatItemsd(keys=MODS, name="image", dim=0),
    T.Orientationd(keys=spatial, axcodes="RAS"),
    T.CropForegroundd(keys=spatial, source_key="image", allow_smaller=True),
])
d = base(rec)
img = np.asarray(d["image"], dtype=np.float32)
out = {"gt": (np.asarray(d["label"]) > 0.5).astype(np.uint8)}
disp = np.zeros(img.shape, np.uint8)
for c in range(img.shape[0]):
    x = img[c]
    nz = x[x > 0]
    hi = float(np.percentile(nz, 99.5)) if nz.size else 1.0
    disp[c] = (np.clip(x / max(hi, 1e-6), 0, 1) * 255).astype(np.uint8)
out["img"] = disp

if use_pred:   # nnU-Net labels: 1=edema, 2=necrotic core, 3=enhancing
    p = np.rint(np.asarray(d["pred"])[0]).astype(np.int16)
    out["nnunet"] = np.stack([np.isin(p, [2, 3]), p > 0, p == 3]).astype(np.uint8)

info = {"pid": args.pid, "device": args.device, "overlap": float(cfg.infer.overlap)}
if not args.no_unet:
    norm = T.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True)({"image": d["image"]})
    x = torch.as_tensor(np.asarray(norm["image"]), dtype=torch.float32)[None]
    model = load_model(cfg, Path(cfg.paths.checkpoints) / cfg.run_name / "best.pt", device)
    if args.entropy:
        from btvlm.failure.uncertainty import binary_entropy, tta_probs, uncertainty_features
        probs_t = tta_probs(model, x, cfg, device)                      # (T,3,D,H,W); T[0] = deterministic
        out["unet"] = (probs_t[0] > cfg.infer.threshold).cpu().numpy().astype(np.uint8)
        out["ent"] = binary_entropy(probs_t.mean(0))[1].cpu().numpy().astype(np.float16)   # index 1 = WT
        info["unc_features"] = uncertainty_features(probs_t, cfg.infer.threshold)
    else:
        probs = predict_probs(model, x, cfg, device)
        out["unet"] = (probs[0] > cfg.infer.threshold).cpu().numpy().astype(np.uint8)

cache = Path(cfg.paths.results) / "app_cache"
cache.mkdir(parents=True, exist_ok=True)
path = cache / f"{args.pid}.npz"
merged = dict(np.load(path)) if path.exists() else {}
merged.update(out)
np.savez_compressed(path, **merged)
if "unc_features" in info:
    (cache / f"{args.pid}_unc.json").write_text(json.dumps(info["unc_features"], indent=2))
info["seconds"] = round(time.time() - t0, 1)
info["saved"] = sorted(merged)
print(json.dumps({k: v for k, v in info.items() if k != "unc_features"}))
