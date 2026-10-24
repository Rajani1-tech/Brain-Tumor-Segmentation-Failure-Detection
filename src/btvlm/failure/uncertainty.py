"""Uncertainty features from flip test-time augmentation (TTA). NEVER uses ground truth.

The prediction under audit is the deterministic (un-flipped) prediction. Features summarise
how uncertain / inconsistent the model is inside and around that predicted region.
All feature columns are prefixed `feat_unc_`.
"""
import torch
import torch.nn.functional as F

from btvlm.evaluation.infer import predict_probs
from btvlm.evaluation.metrics import REGIONS

FLIPS = [(), (2,), (3,), (4,)]  # tensor dims of (B, C, D, H, W)


@torch.no_grad()
def tta_probs(model, image, cfg, device):
    """-> (T, 3, D, H, W) probabilities, un-flipped to the original orientation. T=len(FLIPS)."""
    outs = []
    for f in FLIPS:
        x = torch.flip(image, f) if f else image
        p = predict_probs(model, x, cfg, device)
        outs.append(torch.flip(p, f)[0] if f else p[0])
    return torch.stack(outs)


def binary_entropy(p, eps=1e-6):
    p = p.clamp(eps, 1 - eps)
    return -(p * p.log() + (1 - p) * (1 - p).log())


def _band(mask, radius=2):
    m = mask.float()[None, None]
    k = 2 * radius + 1
    dil = F.max_pool3d(m, k, 1, radius)
    ero = 1 - F.max_pool3d(1 - m, k, 1, radius)
    return (dil - ero).bool()[0, 0]


def _dice_t(a, b):
    s = a.sum() + b.sum()
    return torch.tensor(1.0, device=a.device) if s == 0 else 2 * (a & b).sum() / s


def uncertainty_features(probs_t, thr=0.5) -> dict:
    pred = probs_t[0] > thr                      # deterministic prediction, (3, D, H, W)
    mean_p, var_p = probs_t.mean(0), probs_t.var(0, unbiased=False)
    ent = binary_entropy(mean_p)
    ens = mean_p > thr
    feats = {}
    for i, r in enumerate(REGIONS):
        inside = pred[i]
        band = _band(inside) if inside.any() else inside
        for name, m in (("in", inside), ("band", band)):
            ok = bool(m.any())
            feats[f"feat_unc_{r}_ent_{name}"] = ent[i][m].mean().item() if ok else 0.0
            feats[f"feat_unc_{r}_var_{name}"] = var_p[i][m].mean().item() if ok else 0.0
        feats[f"feat_unc_{r}_conf_in"] = mean_p[i][inside].mean().item() if inside.any() else 0.0
        d = [_dice_t(probs_t[t, i] > thr, ens[i]).item() for t in range(probs_t.shape[0])]
        feats[f"feat_unc_{r}_tta_dice_mean"] = sum(d) / len(d)
        feats[f"feat_unc_{r}_tta_dice_min"] = min(d)
        feats[f"feat_unc_{r}_log_vox"] = float(torch.log1p(inside.sum().float()).item())
    return feats
