"""BiomedCLIP zero-shot features (EXPLORATORY; definitions fixed in paper/biomedclip_plan.md).
Run inside ~/venvs/biomedclip from the project root:
    python scripts/biomedclip_features.py --preview                 # montage + features for one val patient
    python scripts/biomedclip_features.py --extract --splits val --limit 3 --device cpu   # smoke test, prints only
    python scripts/biomedclip_features.py --extract --splits val detect test --device cuda
Images only: no labels, no segmentation outputs.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HUB = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
MODALITIES = ["flair", "t1ce"]
N_SLICES = 16
CENTRAL = (0.2, 0.8)
TEMPLATE = "this is a photo of "
LABELS = ["brain MRI showing a tumor", "normal brain MRI", "brain MRI showing edema",
          "brain MRI showing an enhancing lesion"]
CONTEXT_LENGTH = 256


# ----------------------------------------------------------------- numpy helpers (tested without torch)
def load_vol(path):
    import nibabel as nib
    # canonical RAS so that array axis 1 increases toward ANTERIOR, whatever the file's orientation
    return np.asarray(nib.as_closest_canonical(nib.load(str(path))).dataobj, dtype=np.float32)


def axial_indices(vol, n=N_SLICES, central=CENTRAL):
    counts = (vol > 0).sum(axis=(0, 1))
    valid = np.where(counts >= 0.01 * counts.max())[0]
    lo, hi = int(valid.min()), int(valid.max())
    a, b = lo + central[0] * (hi - lo), lo + central[1] * (hi - lo)
    return np.unique(np.round(np.linspace(a, b, n)).astype(int))


def slice_u8(vol, z, hi):
    s = np.clip(vol[:, :, z], 0, hi) / hi
    return (s.T[::-1] * 255).astype(np.uint8)          # anterior up


def patient_slices(pdir):
    """-> list (modality order, then slice order) of uint8 (H,W) arrays."""
    pid = pdir.name
    vols = {m: load_vol(pdir / f"{pid}_{m}.nii.gz") for m in MODALITIES}
    idx = axial_indices(vols["flair"])
    out = []
    for m in MODALITIES:
        v = vols[m]
        nz = v[v > 0]
        hi = max(float(np.percentile(nz, 99.5)) if nz.size else 1.0, 1e-6)
        out += [slice_u8(v, z, hi) for z in idx]
    return out, idx


def features_from_sims(sims, scale):
    """sims: (n_images, 4) cosine similarities -> the three pre-registered features."""
    sims = np.asarray(sims, dtype=np.float64)
    logits = scale * sims
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    margin = scale * (sims[:, 0] - sims[:, 1])
    ent = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
    return {"feat_bmc_tumour_margin": float(margin.mean()), "feat_bmc_prompt_entropy": float(ent.mean()),
            "feat_bmc_margin_sd": float(margin.std())}


def index_patients(root):
    return {p.name: p for p in sorted(Path(root).rglob("BraTS2021_*")) if p.is_dir()}


# ----------------------------------------------------------------- model parts
def load_bmc(device):
    import torch
    import torch.nn.functional as F
    from open_clip import create_model_from_pretrained, get_tokenizer
    model, preprocess = create_model_from_pretrained(HUB)
    tok = get_tokenizer(HUB)
    model.to(device).eval()
    with torch.no_grad():
        tf = F.normalize(model.encode_text(tok([TEMPLATE + l for l in LABELS], context_length=CONTEXT_LENGTH).to(device)), dim=-1)
    return model, preprocess, tf, float(model.logit_scale.exp().item())


def score_patient(arrs, model, preprocess, tf, device):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    batch = torch.stack([preprocess(Image.fromarray(a).convert("RGB")) for a in arrs]).to(device)
    with torch.no_grad():
        f = F.normalize(model.encode_image(batch), dim=-1)
        return (f @ tf.T).float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--splits", nargs="+", default=["val", "detect", "test"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--data", default="data/brats2021")
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--out", default="results/unet3d_seed42/features")
    args = ap.parse_args()
    if not (args.preview or args.extract):
        ap.error("choose --preview or --extract")
    model, preprocess, tf, scale = load_bmc(args.device)
    idx = index_patients(args.data)
    splits = json.loads((Path(args.splits_dir) / "splits.json").read_text())
    if args.preview:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pid = splits["val"][0]
        arrs, zs = patient_slices(idx[pid])
        sims = score_patient(arrs, model, preprocess, tf, args.device)
        print(pid, "| slice indices:", zs.tolist(), "| n images:", len(arrs), "| logit scale:", round(scale, 2))
        print("mean similarity per prompt:", dict(zip(LABELS, sims.mean(0).round(4).tolist())))
        print("features:", {k: round(v, 3) for k, v in features_from_sims(sims, scale).items()})
        fig, ax = plt.subplots(4, 8, figsize=(16, 8.4))
        for a, im, i in zip(ax.ravel(), arrs, range(len(arrs))):
            a.imshow(im, cmap="gray"); a.axis("off")
            a.set_title(f"{MODALITIES[i // len(zs)]} z={zs[i % len(zs)]}", fontsize=7)
        Path("results").mkdir(exist_ok=True)
        fig.tight_layout(); fig.savefig("results/bmc_preview.png", dpi=90)
        print("saved results/bmc_preview.png")
    if args.extract:
        import pandas as pd
        from tqdm import tqdm
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for split in args.splits:
            ids = splits[split][: args.limit] if args.limit else splits[split]
            rows = []
            for pid in tqdm(ids, desc=split):
                arrs, _ = patient_slices(idx[pid])
                sims = score_patient(arrs, model, preprocess, tf, args.device)
                rows.append({"patient_id": pid, **features_from_sims(sims, scale),
                             **{f"raw_bmc_sim_{i}": float(v) for i, v in enumerate(sims.mean(0))}})
            df = pd.DataFrame(rows)
            if args.limit:
                print(df.round(3).to_string(index=False)); continue
            df.to_csv(out / f"bmc_{split}.csv", index=False)
            print("saved", out / f"bmc_{split}.csv")
        if not args.limit:
            (out / "bmc_extract_meta.json").write_text(json.dumps(
                {"hub": HUB, "modalities": MODALITIES, "n_slices": N_SLICES, "central": CENTRAL, "template": TEMPLATE,
                 "labels": LABELS, "context_length": CONTEXT_LENGTH, "logit_scale": scale,
                 "plan_sha256": hashlib.sha256(Path("paper/biomedclip_plan.md").read_bytes()).hexdigest()
                 if Path("paper/biomedclip_plan.md").exists() else None}, indent=2))


if __name__ == "__main__":
    main()
