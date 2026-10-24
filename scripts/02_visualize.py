"""Phase 1 QC: save mask-overlay montages for a few patients to results/qc/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from btvlm.cli import get_cfg
from btvlm.data.validate import MODS, index_patients, patient_files

cfg, args = get_cfg(__doc__, lambda ap: ap.add_argument("--n", type=int, default=4))
idx = index_patients(cfg.paths.data_root)
out = Path(cfg.paths.results) / "qc"; out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(cfg.seed)
for pid in rng.choice(sorted(idx), args.n, replace=False):
    f = patient_files(idx[pid])
    seg = np.asarray(nib.load(str(f["seg"])).dataobj)
    z = int(np.argmax((seg > 0).sum((0, 1))))            # axial slice with most tumour
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.2))
    for a, m in zip(ax, MODS):
        img = np.asarray(nib.load(str(f[m])).dataobj)[:, :, z].T
        a.imshow(img, cmap="gray", origin="lower")
        ov = np.ma.masked_where(seg[:, :, z].T == 0, seg[:, :, z].T)
        a.imshow(ov, cmap="jet", alpha=0.45, vmin=0, vmax=4, origin="lower")
        a.set_title(f"{pid} {m} z={z}"); a.axis("off")
    fig.tight_layout(); fig.savefig(out / f"{pid}.png", dpi=110); plt.close(fig)
print("saved to", out)
