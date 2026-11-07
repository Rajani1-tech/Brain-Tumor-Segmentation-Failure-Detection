"""Training loop: bf16/fp16 AMP, warmup+cosine LR, NaN guard, periodic validation, resume."""
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from monai.losses import DiceLoss
from tqdm import tqdm

from btvlm.data.dataset import get_loader
from btvlm.evaluation.evaluate import evaluate_loader
from btvlm.evaluation.infer import amp_dtype
from btvlm.models.factory import build_model
from btvlm.utils.experiment import create_run_dir
from btvlm.utils.seed import set_seed

MAX_CONSECUTIVE_BAD = 20


class DiceBCELoss(nn.Module):
    """Soft Dice + BCE on independent sigmoid channels (WT/TC/ET are overlapping labels)."""

    def __init__(self):
        super().__init__()
        self.dice = DiceLoss(sigmoid=True, smooth_nr=1e-5, smooth_dr=1e-5, batch=True)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, target):
        return self.dice(logits, target) + self.bce(logits, target)


def _atomic_save(state, path):
    """Write to a temp file, then rename: a power cut can never leave a half-written checkpoint."""
    tmp = Path(str(path) + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def _make_scheduler(cfg, opt):
    warm = int(cfg.train.get("warmup_epochs", 0))
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.train.max_epochs - warm, 1))
    if warm == 0:
        return cosine
    lin = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=warm)
    return torch.optim.lr_scheduler.SequentialLR(opt, [lin, cosine], milestones=[warm])


def train(cfg):
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = create_run_dir(cfg)
    ckpt_dir = Path(cfg.paths.checkpoints) / cfg.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    sched = _make_scheduler(cfg, opt)
    dtype = amp_dtype(cfg, device)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    loss_fn = DiceBCELoss()

    start, best = 0, -1.0
    last = ckpt_dir / "last.pt"
    if cfg.train.resume and last.exists():
        s = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        start, best = s["epoch"] + 1, s["best"]
        print(f"Resumed from epoch {start}, best={best:.4f}")

    tr = get_loader(cfg, "train", train=True)
    va = get_loader(cfg, "val", train=False, max_cases=cfg.train.val_max_cases)
    log_path = run_dir / "train_log.csv"
    new_log = not log_path.exists()
    f = open(log_path, "a", newline="")
    w = csv.writer(f)
    if new_log:
        w.writerow(["epoch", "loss", "lr", "n_bad_batches", "val_dice_WT", "val_dice_TC", "val_dice_ET",
                    "val_mean", "sec"])
    bad_log = run_dir / "nonfinite_batches.txt"

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Run '{cfg.run_name}' | {n_params:.2f}M params | device={device} | precision={dtype}")

    for epoch in range(start, cfg.train.max_epochs):
        model.train()
        t0, tot, n, n_bad, consec = time.time(), 0.0, 0, 0, 0
        for b in tqdm(tr, desc=f"epoch {epoch}", leave=False):
            x, y = b["image"].to(device, non_blocking=True), b["label"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            ok = bool(torch.isfinite(loss))
            if ok:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gn = nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                ok = bool(torch.isfinite(gn))
                if ok:
                    scaler.step(opt)
                scaler.update()
            if ok:
                tot, n, consec = tot + loss.item(), n + 1, 0
            else:                                   # NaN guard: skip batch, record it, abort if persistent
                n_bad, consec = n_bad + 1, consec + 1
                opt.zero_grad(set_to_none=True)
                with open(bad_log, "a") as bf:
                    bf.write(f"epoch {epoch}\t{b['id'][0]}\n")
                if consec >= MAX_CONSECUTIVE_BAD:
                    raise RuntimeError(f"{consec} consecutive non-finite batches at epoch {epoch}; "
                                       f"aborting (see {bad_log}). Try lower lr / precision=fp32.")
        sched.step()
        if n_bad:
            print(f"WARNING epoch {epoch}: skipped {n_bad} non-finite batches (see {bad_log})")

        vd = [float("nan")] * 3
        vm = float("nan")
        do_val = (epoch + 1) % cfg.train.val_interval == 0 or epoch + 1 == cfg.train.max_epochs
        if do_val:
            df = evaluate_loader(model, va, cfg, device, with_hd95=False, desc="val")
            vd = [df[f"dice_{r}"].mean() for r in ("WT", "TC", "ET")]
            vm = sum(vd) / 3
        state = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                     epoch=epoch, best=max(best, vm) if do_val else best)
        if do_val and vm > best:
            best = vm
            _atomic_save(state, ckpt_dir / "best.pt")
        _atomic_save(state, last)
        w.writerow([epoch, tot / max(n, 1), sched.get_last_lr()[0], n_bad, *vd, vm, time.time() - t0])
        f.flush()
        print(f"epoch {epoch:3d} loss {tot / max(n, 1):.4f} bad {n_bad} "
              f"val {[round(float(v), 3) for v in vd]} best {best:.4f} ({time.time() - t0:.0f}s)")
    f.close()
