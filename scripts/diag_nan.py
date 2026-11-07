"""Locate the NaN: short training run with per-step checks, then fp16-vs-fp32 validation check.

Usage (from project root):
    python scripts/diag_nan.py -c configs/default.yaml configs/unet3d.yaml --dtype fp16 --steps 150
    python scripts/diag_nan.py -c configs/default.yaml configs/unet3d.yaml --dtype bf16 --steps 150
    python scripts/diag_nan.py -c configs/default.yaml configs/unet3d.yaml --dtype fp32 --steps 150
"""
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from btvlm.cli import get_cfg
from btvlm.data.dataset import get_loader
from btvlm.evaluation.infer import predict_probs
from btvlm.models.factory import build_model
from btvlm.training.trainer import DiceBCELoss
from btvlm.utils.seed import set_seed


def extra(ap):
    ap.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    ap.add_argument("--steps", type=int, default=150)


cfg, args = get_cfg(__doc__, extra)
set_seed(cfg.seed)
dev = torch.device("cuda")
dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[args.dtype]
model = build_model(cfg).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
scaler = torch.amp.GradScaler("cuda", enabled=args.dtype == "fp16")
loss_fn = DiceBCELoss()
print(f"--- training check: dtype={args.dtype}, lr={cfg.train.lr}, steps={args.steps}")

n_skipped = 0
for step, b in enumerate(get_loader(cfg, "train", train=True)):
    x, y = b["image"].to(dev), b["label"].to(dev)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=dt or torch.float16, enabled=dt is not None):
        logits = model(x)
    loss = loss_fn(logits.float(), y)
    logits_ok = bool(torch.isfinite(logits).all())
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    gn = nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip).item()
    old_scale = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    skipped = args.dtype == "fp16" and scaler.get_scale() < old_scale
    n_skipped += int(skipped)
    params_ok = all(torch.isfinite(p).all() for p in model.parameters())
    bad = (not torch.isfinite(loss)) or (not logits_ok) or (not params_ok)
    if step % 10 == 0 or bad:
        print(f"step {step:3d} {b['id'][0]} loss={loss.item():.4f} gradnorm={gn:.2f} "
              f"logit_absmax={logits.float().abs().max().item():.1f} logits_finite={logits_ok} "
              f"params_finite={params_ok} scale={scaler.get_scale():.0f} step_skipped={skipped}")
    if not params_ok:
        print(">>> WEIGHTS BECAME NON-FINITE at this step (training diverged)."); break
    if step + 1 >= args.steps:
        break
print(f"skipped optimizer steps (fp16 overflow): {n_skipped}")

print("\n--- validation check on 1 val case (sliding window)")
model.eval()
b = next(iter(get_loader(cfg, "val", max_cases=1)))
for amp in (True, False):
    c = OmegaConf.merge(cfg, {"train": {"amp": amp}})
    p = predict_probs(model, b["image"], c, dev)
    print(f"amp={amp}: nonfinite probs={(~torch.isfinite(p)).sum().item()} "
          f"max={p.nan_to_num().max().item():.3f} frac>0.5={(p > 0.5).float().mean().item():.4f}")