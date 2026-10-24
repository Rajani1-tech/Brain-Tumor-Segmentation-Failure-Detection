"""Training loop: AMP, cosine LR, periodic validation, best/last checkpoints, resume."""
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from monai.losses import DiceLoss
from tqdm import tqdm

from btvlm.data.dataset import get_loader
from btvlm.evaluation.evaluate import evaluate_loader
from btvlm.models.factory import build_model
from btvlm.utils.experiment import create_run_dir
from btvlm.utils.seed import set_seed


class DiceBCELoss(nn.Module):
    """Soft Dice + BCE on independent sigmoid channels (WT/TC/ET are overlapping labels)."""

    def __init__(self):
        super().__init__()
        self.dice = DiceLoss(sigmoid=True, smooth_nr=1e-5, smooth_dr=1e-5, batch=True)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, target):
        return self.dice(logits, target) + self.bce(logits, target)


def train(cfg):
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = create_run_dir(cfg)
    ckpt_dir = Path(cfg.paths.checkpoints) / cfg.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.train.max_epochs)
    amp = bool(cfg.train.amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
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
        w.writerow(["epoch", "loss", "lr", "val_dice_WT", "val_dice_TC", "val_dice_ET", "val_mean", "sec"])

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Run '{cfg.run_name}' | {n_params:.2f}M params | device={device} | AMP={amp}")

    for epoch in range(start, cfg.train.max_epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for b in tqdm(tr, desc=f"epoch {epoch}", leave=False):
            x, y = b["image"].to(device, non_blocking=True), b["label"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(opt); scaler.update()
            tot, n = tot + loss.item(), n + 1
        sched.step()

        vd = [float("nan")] * 3
        do_val = (epoch + 1) % cfg.train.val_interval == 0 or epoch + 1 == cfg.train.max_epochs
        if do_val:
            df = evaluate_loader(model, va, cfg, device, with_hd95=False, desc="val")
            vd = [df[f"dice_{r}"].mean() for r in ("WT", "TC", "ET")]
            vm = sum(vd) / 3
            state = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                         epoch=epoch, best=max(best, vm))
            if vm > best:
                best = vm
                torch.save(state, ckpt_dir / "best.pt")
        else:
            vm = float("nan")
            state = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                         epoch=epoch, best=best)
        torch.save(state, last)
        w.writerow([epoch, tot / max(n, 1), sched.get_last_lr()[0], *vd, vm, time.time() - t0]); f.flush()
        print(f"epoch {epoch:3d} loss {tot / max(n, 1):.4f} val {vd} best {best:.4f}")
    f.close()
