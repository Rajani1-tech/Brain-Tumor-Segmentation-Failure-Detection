"""Phase 1: validate every patient (files, geometry, labels). Writes results/data_validation.csv."""
from pathlib import Path

from btvlm.cli import get_cfg
from btvlm.data.splits import inspect_all

cfg, _ = get_cfg(__doc__)
df = inspect_all(cfg.paths.data_root, cfg.splits.num_workers)
out = Path(cfg.paths.results); out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "data_validation.csv", index=False)
ok = df[df.ok]
print(f"\nPatients: {len(df)} | valid: {len(ok)} | problems: {(~df.ok).sum()}")
print(df[~df.ok][["patient_id", "problem"]].to_string(index=False))
print("shapes:", ok["shape"].value_counts().to_dict())
print("spacing:", ok["spacing"].value_counts().to_dict())
print("cases without enhancing tumour:", int((ok.has_et == 0).sum()))
print(ok[["wt_ml"]].describe().round(1).T)
