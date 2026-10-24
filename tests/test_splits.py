import json

import nibabel as nib
import numpy as np
import pytest

from btvlm.data.splits import SPLITS, build_splits
from btvlm.data.validate import MODS


@pytest.fixture(scope="module")
def fake_brats(tmp_path_factory):
    root = tmp_path_factory.mktemp("brats")
    rng = np.random.default_rng(0)
    for i in range(240):
        pid = f"BraTS2021_{i:05d}"
        d = root / pid
        d.mkdir()
        aff = np.eye(4)
        for m in MODS:
            nib.save(nib.Nifti1Image(rng.random((12, 12, 12), dtype=np.float32), aff), str(d / f"{pid}_{m}.nii.gz"))
        seg = np.zeros((12, 12, 12), np.uint8)
        s = int(rng.integers(1, 7))
        seg[:s, :s, :s] = 2
        if s > 2:
            seg[1:s - 1, 1:s - 1, 1:s - 1] = 1
        if rng.random() < 0.7 and s > 3:
            seg[2:s - 1, 2:s - 1, 2:s - 1] = 4
        nib.save(nib.Nifti1Image(seg, aff), str(d / f"{pid}_seg.nii.gz"))
    return root


def test_no_leakage_and_complete(fake_brats, tmp_path):
    df, meta = build_splits(fake_brats, tmp_path, num_workers=2)
    sp = json.loads((tmp_path / "splits.json").read_text())
    allids = [p for s in SPLITS for p in sp[s]]
    assert len(allids) == len(set(allids)) == 240           # disjoint + nothing lost
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            assert not set(sp[a]) & set(sp[b])


def test_nnunet_folds_exclude_heldout(fake_brats, tmp_path):
    build_splits(fake_brats, tmp_path, num_workers=2)
    sp = json.loads((tmp_path / "splits.json").read_text())
    held = set(sp["detect"]) | set(sp["test"])
    for fold in json.loads((tmp_path / "nnunet_splits_final.json").read_text()):
        assert not (set(fold["train"]) | set(fold["val"])) & held
        assert not set(fold["train"]) & set(fold["val"])


def test_deterministic(fake_brats, tmp_path):
    _, m1 = build_splits(fake_brats, tmp_path / "a", num_workers=2)
    _, m2 = build_splits(fake_brats, tmp_path / "b", num_workers=2)
    assert m1["splits_sha256"] == m2["splits_sha256"]
