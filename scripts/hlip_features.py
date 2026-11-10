"""Extract the 3 pre-registered HLIP zero-shot features (see paper/vlm_feature_plan.md).

Run inside the `hlip` venv, from the brain-tumor-vlm folder:
    pip install nibabel pandas matplotlib          # one-off, in the hlip venv
    python scripts/hlip_features.py --preview      # check orientation/scaling on one val patient
    python scripts/hlip_features.py --compare      # pick the intensity scaling (label-free rule, val images only)
    python scripts/hlip_features.py --extract --splits val --limit 3     # smoke test, prints only
    python scripts/hlip_features.py --extract --splits val detect test   # real run (~30-60 min)

Features use ONLY the MRI images. No labels, no segmentation outputs.
Orientation (--axes/--flips) must be chosen by looking at the preview picture, never by detector results.
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ID = "zch0414/hlip-2025_10_08"
MODEL_NAME = "ablate_seqposemb_clip_vit_base_multiscan_h2_dinotxt1568"
NUM_SLICES = 48
# (our sequence, BraTS23 name): fixed order (alphabetical by BraTS23 name), identical for every study
SEQS = [("t1ce", "t1c"), ("t1", "t1n"), ("flair", "t2f"), ("t2", "t2w")]


# ---------------------------------------------------------------- pure numpy helpers
QS = np.array([0.5, 1, 5, 10, 25, 50, 75, 90, 95, 99, 99.5])


def load_vol(path):
    import nibabel as nib
    return np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)


def reference_quantiles(demo_scans):
    """Brain-voxel (non-zero) intensity quantiles of each demo scan (uint8 arrays), in SEQS order."""
    return [np.percentile(a[a > 0].astype(np.float64), QS) for a in demo_scans]


def to_uint8(vol, axes=(2, 0, 1), flips=(), ref_q=None):
    """NIfTI volume (X,Y,Z) -> uint8 (slices, H, W) in 0..254 like the HLIP demo tensors.
    ref_q=None : clip to the 99.5th percentile of non-zero voxels, min-max scale ('p995').
    ref_q=array: map this volume's non-zero quantiles onto the reference quantiles ('match')."""
    nz = vol > 0
    if ref_q is None:
        v = vol[nz]
        hi = max(float(np.percentile(v, 99.5)) if v.size else 1.0, 1e-6)
        x = np.clip(vol, 0, hi) / hi * 254.999
    else:
        x = np.zeros(vol.shape, np.float32)
        if nz.any():
            src = np.percentile(vol[nz].astype(np.float64), QS)
            x[nz] = np.interp(vol[nz], src, ref_q)
    x = np.clip(x, 0, 254.999)
    x = np.transpose(x, axes)
    for ax in flips:
        x = np.flip(x, axis=ax)
    return np.ascontiguousarray(np.floor(x).astype(np.uint8))


def nifti_to_uint8(path, axes=(2, 0, 1), flips=(), ref_q=None):
    return to_uint8(load_vol(path), axes, flips, ref_q)


def _idx(names, key):
    hits = [i for i, n in enumerate(names) if key in n.lower()]
    if len(hits) != 1:
        raise ValueError(f"expected exactly one class containing '{key}', got {hits} in {names}")
    return hits[0]


def features_from_probs(p, names):
    """The three pre-registered features from the zero-shot class probabilities."""
    p = np.asarray(p, dtype=np.float64)
    gi, mi, ti = _idx(names, "gliom"), _idx(names, "mening"), _idx(names, "metast")
    eps = 1e-6
    pg = float(np.clip(p[gi], eps, 1 - eps))
    return {
        "feat_vlm_glioma_logodds": float(np.log(pg) - np.log(1 - pg)),
        "feat_vlm_class_entropy": float(-(p * np.log(np.clip(p, eps, 1))).sum()),
        "feat_vlm_p_other_tumour": float(p[mi] + p[ti]),
    }


# ---------------------------------------------------------------- torch / HLIP parts
def prep_study(scans_uint8, num_slices=NUM_SLICES):
    """Same steps as the official HF loader. scans_uint8: list of (S,H,W) uint8 arrays.
    Returns a tensor [1, n_scans, 1, D, H, W]."""
    import torch
    import torch.nn.functional as F
    from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    from torchvision.transforms import Normalize
    norm = Normalize(torch.as_tensor(IMAGENET_DEFAULT_MEAN).mean(),
                     torch.as_tensor(IMAGENET_DEFAULT_STD).mean())
    imgs = []
    for a in scans_uint8:
        img = torch.from_numpy(np.ascontiguousarray(a)).float() / 255.0   # [S,H,W]
        _, h, w = img.shape
        size = max(h, w)
        pad_h, pad_w = size - h, size - w
        left, right = pad_w // 2, pad_w - pad_w // 2
        top, bottom = pad_h // 2, pad_h - pad_h // 2
        img = F.pad(img, (left, right, top, bottom), mode="constant", value=0)
        img = F.interpolate(img[None, ...], size=(256, 256), mode="bilinear")[0]
        img = F.interpolate(img[None, None, ...], size=(num_slices, 256, 256), mode="nearest-exact")[0, 0]
        img = img[:, 16:240, 16:240]
        imgs.append(norm(img[None, ...]))
    return torch.stack(imgs, dim=0)[None, ...]


def load_hlip(device):
    import safetensors.torch as st
    import torch
    from huggingface_hub import snapshot_download
    from open_clip import build_zero_shot_classifier, create_model_and_transforms, get_tokenizer
    from open_clip.factory import _MODEL_CONFIGS
    repo = Path(snapshot_download(repo_id=REPO_ID))
    sys.path.append(str(repo))
    importlib.invalidate_caches()
    import hlip.visual_encoder  # noqa: F401  (registers the custom encoder)
    import hlip.visual_encoder_rope  # noqa: F401
    cfg = json.loads((repo / "hlip" / "model_configs" / f"{MODEL_NAME}.json").read_text())
    cfg.setdefault("text_cfg", {})
    cfg["text_cfg"]["hf_tokenizer_name"] = REPO_ID
    _MODEL_CONFIGS[MODEL_NAME] = cfg
    model, _, _ = create_model_and_transforms(MODEL_NAME, device=device, output_dict=True)
    tokenizer = get_tokenizer(MODEL_NAME)
    wp = next((p for p in (repo / "model.safetensors", repo / "pytorch_model.bin") if p.exists()), None)
    if wp is None:
        raise FileNotFoundError("no weights file in the HF snapshot")
    sd = st.load_file(str(wp)) if wp.suffix == ".safetensors" else torch.load(str(wp), map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"weights {wp.name}: missing={len(missing)} unexpected={len(unexpected)}")
    from hlip.zeroshot_metadata_pubbrain5 import PROMPTS, TEMPLATES
    classifier = build_zero_shot_classifier(model, tokenizer=tokenizer, classnames=PROMPTS["prompt"],
                                            templates=TEMPLATES["template"], num_classes_per_batch=None,
                                            device=device, use_tqdm=False)
    model.eval()
    return model, classifier, [str(n) for n in PROMPTS["prompt"]], repo


def zero_shot_probs(model, classifier, image, device):
    import torch
    with torch.no_grad():
        out = model(image=image.to(device))
        f = out["image_features"][:, 0, :]
        logits = out["logit_scale"] * (f @ classifier)
        return logits.softmax(dim=-1)[0].float().cpu().numpy()


# ---------------------------------------------------------------- data access
def index_patients(root):
    return {p.name: p for p in sorted(Path(root).rglob("BraTS2021_*")) if p.is_dir()}


def load_vols(pdir):
    return [load_vol(pdir / f"{pdir.name}_{ours}.nii.gz") for ours, _ in SEQS]


def study_from_vols(vols, axes, flips, ref=None):
    return [to_uint8(v, axes, flips, None if ref is None else ref[i]) for i, v in enumerate(vols)]


def study_from_patient(pdir, axes, flips, ref=None):
    return study_from_vols(load_vols(pdir), axes, flips, ref)


def load_reference(repo):
    import torch
    files = sorted((repo / "docs" / "BraTS-GLI-00459-000").glob("*.pt"))   # t1c, t1n, t2f, t2w = SEQS order
    return reference_quantiles([torch.load(f, weights_only=True).numpy() for f in files])


def parse_ints(s):
    return tuple(int(v) for v in s.split(",") if v != "")


# ---------------------------------------------------------------- modes
def run_preview(args, device, model, classifier, names, repo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    axes, flips = parse_ints(args.axes), parse_ints(args.flips)
    demo_files = sorted((repo / "docs" / "BraTS-GLI-00459-000").glob("*.pt"))
    demo = [torch.load(f, weights_only=True).numpy() for f in demo_files]
    idx = index_patients(args.data)
    pid = json.loads((Path(args.splits_dir) / "splits.json").read_text())["val"][0]
    ref = load_reference(repo) if args.scaling == "match" else None
    ours = study_from_patient(idx[pid], axes, flips, ref)
    print("scaling:", args.scaling)
    print("classes:", names)
    for tag, study, labels in (("DEMO", demo, [f.name.split("-")[-1][:3] for f in demo_files]),
                               (f"OURS {pid}", ours, [b for _, b in SEQS])):
        print(tag, "| shapes", [a.shape for a in study], "| mean (all voxels)",
              [round(float(a.mean()), 1) for a in study], "| order", labels)
        p = zero_shot_probs(model, classifier, prep_study(study), device)
        print("   probs:", {n: round(float(v), 3) for n, v in zip(names, p)})
        print("   features:", {k: round(v, 3) for k, v in features_from_probs(p, names).items()})
    fig, ax = plt.subplots(4, 3, figsize=(9, 12))
    for r, (title, arr) in enumerate([("demo t1c", demo[0]), ("ours t1ce", ours[0]),
                                      ("demo t2f", demo[2]), ("ours flair", ours[2])]):
        for c, fr in enumerate((0.35, 0.5, 0.65)):
            ax[r, c].imshow(arr[int(arr.shape[0] * fr)], cmap="gray", origin="upper")
            ax[r, c].set_title(f"{title} slice {int(arr.shape[0] * fr)}", fontsize=8)
            ax[r, c].axis("off")
    out = Path("results/hlip_preview.png")
    out.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    print("saved", out, "| axes", axes, "flips", flips)


def run_extract(args, device, model, classifier, names, repo):
    import pandas as pd
    from tqdm import tqdm
    axes, flips = parse_ints(args.axes), parse_ints(args.flips)
    idx = index_patients(args.data)
    ref = load_reference(repo) if args.scaling == "match" else None
    splits = json.loads((Path(args.splits_dir) / "splits.json").read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        ids = splits[split][: args.limit] if args.limit else splits[split]
        rows = []
        for pid in tqdm(ids, desc=split):
            p = zero_shot_probs(model, classifier, prep_study(study_from_patient(idx[pid], axes, flips, ref)), device)
            row = {"patient_id": pid, **features_from_probs(p, names)}
            row.update({f"raw_vlm_p_{i}": float(v) for i, v in enumerate(p)})
            rows.append(row)
        df = pd.DataFrame(rows)
        if args.limit:
            print(df.round(3).to_string(index=False))
            continue
        df.to_csv(out / f"vlm_{split}.csv", index=False)
        print("saved", out / f"vlm_{split}.csv")
    if not args.limit:
        (out / "vlm_extract_meta.json").write_text(json.dumps(
            {"repo": REPO_ID, "model": MODEL_NAME, "num_slices": NUM_SLICES, "classes": names,
             "axes": axes, "flips": flips, "scaling": args.scaling, "seq_order": SEQS}, indent=2))


def run_compare(args, device, model, classifier, names, repo):
    """Label-free choice of intensity scaling: all BraTS patients have gliomas, so prefer the scaling
    under which the zero-shot model calls more validation patients 'glioma'. Never uses Dice/failures."""
    from tqdm import tqdm
    axes, flips = parse_ints(args.axes), parse_ints(args.flips)
    idx = index_patients(args.data)
    ids = json.loads((Path(args.splits_dir) / "splits.json").read_text())["val"][: args.n]
    ref = load_reference(repo)
    gi = _idx(names, "gliom")
    res = {"p995": [], "match": []}
    for pid in tqdm(ids, desc="compare"):
        vols = load_vols(idx[pid])
        for key, r in (("p995", None), ("match", ref)):
            res[key].append(zero_shot_probs(model, classifier,
                                            prep_study(study_from_vols(vols, axes, flips, r)), device))
    for key, arr in res.items():
        P = np.array(arr)
        pg = np.clip(P[:, gi], 1e-6, 1 - 1e-6)
        lo = np.log(pg) - np.log(1 - pg)
        counts = {n: int((P.argmax(1) == i).sum()) for i, n in enumerate(names)}
        print(f"{key:6s} n={len(P)} | argmax=glioma {100 * (P.argmax(1) == gi).mean():.0f}% | "
              f"mean p(glioma) {pg.mean():.3f} | logodds mean {lo.mean():.2f} sd {lo.std():.2f}")
        print("       predicted classes:", counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--compare", action="store_true", help="compare the two scalings on val images")
    ap.add_argument("--n", type=int, default=40, help="patients used by --compare")
    ap.add_argument("--scaling", choices=["p995", "match"], default="p995")
    ap.add_argument("--splits", nargs="+", default=["val", "detect", "test"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--axes", default="2,0,1", help="transpose of the NIfTI (X,Y,Z) -> (slices,H,W)")
    ap.add_argument("--flips", default="", help="axes of the transposed array to flip, e.g. '1' or '1,2'")
    ap.add_argument("--data", default="data/brats2021")
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--out", default="results/unet3d_seed42/features")
    args = ap.parse_args()
    if not (args.preview or args.extract or args.compare):
        ap.error("choose --preview, --extract or --compare")
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classifier, names, repo = load_hlip(device)
    if args.preview:
        run_preview(args, device, model, classifier, names, repo)
    if args.compare:
        run_compare(args, device, model, classifier, names, repo)
    if args.extract:
        run_extract(args, device, model, classifier, names, repo)


if __name__ == "__main__":
    main()