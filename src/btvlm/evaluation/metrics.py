"""Segmentation metrics on boolean (3, D, H, W) arrays: channels = WT, TC, ET.

Conventions (documented for the paper):
- Dice: 1.0 if both empty, 0.0 if exactly one empty.
- HD95: 0.0 if both empty; BraTS penalty (373.13) if exactly one empty.
- Sensitivity undefined (NaN) if GT empty; precision undefined (NaN) if prediction empty.
  Aggregate with nan-aware means and report how many cases were undefined.
"""
import numpy as np
from scipy import ndimage

# MUST match channel order of MONAI ConvertToMultiChannelBasedOnBratsClasses: [TC, WT, ET]
REGIONS = ["TC", "WT", "ET"]
HD95_PENALTY = 373.13
_STRUCT = ndimage.generate_binary_structure(3, 1)


def dice(p, g):
    s = p.sum() + g.sum()
    return 1.0 if s == 0 else float(2.0 * np.logical_and(p, g).sum() / s)


def sensitivity(p, g):
    return float("nan") if g.sum() == 0 else float(np.logical_and(p, g).sum() / g.sum())


def precision(p, g):
    return float("nan") if p.sum() == 0 else float(np.logical_and(p, g).sum() / p.sum())


def _surface(m):
    return m & ~ndimage.binary_erosion(m, structure=_STRUCT)


def hd95(p, g, spacing=(1.0, 1.0, 1.0)):
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        return HD95_PENALTY
    sp, sg = _surface(p), _surface(g)
    d_to_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    d_to_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    return float(np.percentile(np.concatenate([d_to_g[sp], d_to_p[sg]]), 95))


def segmentation_metrics(pred, gt, spacing=(1.0, 1.0, 1.0), with_hd95=True) -> dict:
    out = {}
    for i, r in enumerate(REGIONS):
        p, g = pred[i].astype(bool), gt[i].astype(bool)
        out[f"dice_{r}"] = dice(p, g)
        out[f"sens_{r}"] = sensitivity(p, g)
        out[f"prec_{r}"] = precision(p, g)
        out[f"gt_vox_{r}"] = int(g.sum())
        out[f"pred_vox_{r}"] = int(p.sum())
        if with_hd95:
            out[f"hd95_{r}"] = hd95(p, g, spacing)
    return out
