"""Convert BraTS2021 to nnU-Net v2 raw format using OUR frozen splits.
imagesTr/labelsTr = train+val   |   imagesTs = detect+test (never seen by nnU-Net training).
nnU-Net label convention (as in the official BraTS21 converter): 1=edema, 2=necrotic core, 3=enhancing.
Images are symlinked (no extra disk). Check against the current nnU-Net docs before use."""
import json
import os
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np

from btvlm.cli import get_cfg
from btvlm.data.splits import load_split_ids
from btvlm.data.validate import MODS, index_patients, patient_files

DATASET_ID, NAME = 501, "BraTS2021"
cfg, _ = get_cfg(__doc__)
root = Path(cfg.paths.nnunet_raw) / f"Dataset{DATASET_ID}_{NAME}"
for d in ("imagesTr", "labelsTr", "imagesTs"):
    (root / d).mkdir(parents=True, exist_ok=True)
idx = index_patients(cfg.paths.data_root)
sp = {s: load_split_ids(cfg.paths.splits_dir, s) for s in ("train", "val", "detect", "test")}

def link_images(pid, dest):
    f = patient_files(idx[pid])
    for c, m in enumerate(MODS):
        link = root / dest / f"{pid}_{c:04d}.nii.gz"
        if not link.exists():
            os.symlink(f[m].resolve(), link)

for pid in sp["train"] + sp["val"]:
    link_images(pid, "imagesTr")
    img = nib.load(str(patient_files(idx[pid])["seg"]))
    old = np.asarray(img.dataobj).astype(np.uint8)
    new = np.zeros_like(old)
    new[old == 2], new[old == 1], new[old == 4] = 1, 2, 3
    nib.save(nib.Nifti1Image(new, img.affine, img.header), str(root / "labelsTr" / f"{pid}.nii.gz"))
for pid in sp["detect"] + sp["test"]:
    link_images(pid, "imagesTs")

n_tr = len(sp["train"]) + len(sp["val"])
(root / "dataset.json").write_text(json.dumps({
    "channel_names": {"0": "T1", "1": "T1ce", "2": "T2", "3": "FLAIR"},
    "labels": {"background": 0, "whole tumor": [1, 2, 3], "tumor core": [2, 3], "enhancing tumor": [3]},
    "regions_class_order": [1, 2, 3],
    "numTraining": n_tr, "file_ending": ".nii.gz"}, indent=2))
shutil.copy(Path(cfg.paths.splits_dir) / "nnunet_splits_final.json", root / "splits_final.json")
print(f"Wrote {root}  (train+val={n_tr}, held-out={len(sp['detect']) + len(sp['test'])})")
print("Next: see README section 'nnU-Net'.")
