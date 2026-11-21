"""Local brain-tumor segmentation dashboard (Streamlit).

Runs in ~/venvs/app (no torch). Heavy inference is delegated to scripts/app_predict.py
through the training .venv; this app only reads results/app_cache/<pid>.npz and <pid>_unc.json.
"""
import json
import os
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "app_cache"
NNUNET_PRED = ROOT / "results" / "nnunet_pred"
TRAIN_PY = ROOT / ".venv" / "bin" / "python"
MODS = ["T1", "T1ce", "T2", "FLAIR"]
REGIONS = ["TC", "WT", "ET"]
COLORS = {"TC": "#ffd400", "WT": "#00c8ff", "ET": "#ff3b30"}
AXES = {"Axial": 0, "Coronal": 1, "Sagittal": 2}

st.set_page_config(page_title="Brain Tumor Segmentation", layout="wide")


# ---------- helpers ----------
def cached_pids():
    CACHE.mkdir(parents=True, exist_ok=True)
    return sorted(p.stem for p in CACHE.glob("*.npz"))


@st.cache_data(show_spinner=False)
def load_npz(path: str, mtime: float):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def load_unc(pid):
    f = CACHE / f"{pid}_unc.json"
    return json.loads(f.read_text()) if f.exists() else None


def find_nnunet_pred(pid):
    if not NNUNET_PRED.exists():
        return None
    hits = sorted(NNUNET_PRED.rglob(f"{pid}*.nii*"))
    return hits[0] if hits else None


def take(a, axis, i):
    """Slice the last three dims (D,H,W) of an array along `axis` (0,1,2)."""
    return np.take(a, i, axis=a.ndim - 3 + axis)


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


def run_predict(pid, device, unet, entropy, fast, use_nnunet):
    if not TRAIN_PY.exists():
        return False, f"Training venv python not found: {TRAIN_PY}"
    cmd = [str(TRAIN_PY), "scripts/app_predict.py", "--pid", pid, "--device", device]
    if not unet:
        cmd.append("--no-unet")
    if entropy:
        cmd.append("--entropy")
    if fast:
        cmd.append("--fast")
    if use_nnunet:
        p = find_nnunet_pred(pid)
        if p is None:
            return False, f"No nnU-Net prediction for {pid} under {NNUNET_PRED}"
        cmd += ["--nnunet-pred", str(p)]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(ROOT / "src"), env.get("PYTHONPATH", "")]
    )
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    ok = r.returncode == 0
    return ok, (r.stdout[-1500:] if ok else (r.stderr or r.stdout)[-3000:])


def draw(ax, base, mask3=None, ent=None, title=""):
    ax.imshow(base.T, cmap="gray", origin="lower", vmin=0, vmax=255)
    if ent is not None:
        im = ax.imshow(ent.T, cmap="inferno", origin="lower", alpha=0.65,
                       vmin=0, vmax=max(float(ent.max()), 1e-6))
    if mask3 is not None:
        for c, name in enumerate(REGIONS):
            m = mask3[c]
            if m.any() and not m.all():
                ax.contour(m.T.astype(float), levels=[0.5], colors=COLORS[name], linewidths=1.4)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


# ---------- sidebar ----------
st.sidebar.title("Patient")
pids = cached_pids()
sel = st.sidebar.selectbox("Cached patient", pids) if pids else None
new_pid = st.sidebar.text_input("…or compute a new patient ID")
pid = new_pid.strip() or sel

st.sidebar.divider()
st.sidebar.subheader("Compute layers")
device = st.sidebar.radio("Device", ["cuda", "cpu"], horizontal=True)
opt_unet = st.sidebar.checkbox("3D U-Net", True)
opt_ent = st.sidebar.checkbox("Entropy (4 flip-TTA)", False)
opt_nn = st.sidebar.checkbox("nnU-Net prediction", False)
opt_fast = st.sidebar.checkbox("Fast (overlap 0.25)", False)

if st.sidebar.button("Compute / update", disabled=not pid, type="primary"):
    with st.spinner(f"Running app_predict.py for {pid} …"):
        ok, msg = run_predict(pid, device, opt_unet, opt_ent, opt_fast, opt_nn)
    (st.success if ok else st.error)(msg if not ok else "Done.")
    if ok:
        st.cache_data.clear()
        st.rerun()

# ---------- main ----------
st.title("Brain tumor segmentation viewer")
st.caption("Local-only: patient data stays on this machine.")

f = CACHE / f"{pid}.npz" if pid else None
if not pid or not f.exists():
    st.info("Select a cached patient, or enter a patient ID and press **Compute / update**.")
    st.stop()

Z = load_npz(str(f), f.stat().st_mtime)
img, gt = Z["img"], Z["gt"]
layers = [("Ground truth", gt)]
if "unet" in Z:
    layers.append(("3D U-Net", Z["unet"]))
if "nnunet" in Z:
    layers.append(("nnU-Net", Z["nnunet"]))
ent = Z.get("ent")

c1, c2, c3 = st.columns([1, 1, 2])
mod = c1.selectbox("Modality", MODS, index=3)
view = c2.selectbox("Plane", list(AXES))
ax_i = AXES[view]
n = img.shape[1 + ax_i]
default = int(np.argmax(gt[1].sum(axis=tuple(a for a in range(3) if a != ax_i)))) if gt[1].any() else n // 2
idx = c3.slider("Slice", 0, n - 1, default)

base = take(img[MODS.index(mod)], ax_i, idx)
panels = [(t, m) for t, m in layers]
ncols = len(panels) + (1 if ent is not None else 0)
fig, axs = plt.subplots(1, ncols, figsize=(4.2 * ncols, 4.4), facecolor="black")
axs = np.atleast_1d(axs)
for a, (t, m) in zip(axs, panels):
    draw(a, base, take(m, ax_i, idx), title=t)
    a.title.set_color("white")
if ent is not None:
    draw(axs[-1], base, ent=take(ent.astype(np.float32), ax_i, idx), title="WT entropy")
    axs[-1].title.set_color("white")
fig.tight_layout()
st.pyplot(fig, clear_figure=True)
st.caption("Contours: " + "  ".join(f":{'' }**{r}**" for r in REGIONS)
           + " — yellow = TC, cyan = WT, red = ET")

# ---------- metrics ----------
st.subheader("Volumes and Dice")
rows = []
for name, m in layers:
    row = {"Source": name}
    for c, r in enumerate(REGIONS):
        row[f"{r} voxels"] = int(m[c].sum())
        if name != "Ground truth":
            row[f"{r} Dice"] = round(dice(m[c], gt[c]), 4)
    rows.append(row)
st.dataframe(rows, use_container_width=True, hide_index=True)

unc = load_unc(pid)
if unc:
    st.subheader("Uncertainty features")
    st.json(unc, expanded=False)
elif ent is None:
    st.caption("Enable **Entropy** and recompute to add the uncertainty map and features.")