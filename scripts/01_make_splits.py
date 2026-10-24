"""Phase 2: create frozen patient-level splits (refuses to overwrite existing ones)."""
from pathlib import Path

from btvlm.cli import get_cfg
from btvlm.data.splits import build_splits

cfg, args = get_cfg(__doc__, lambda ap: ap.add_argument("--force", action="store_true"))
if (Path(cfg.paths.splits_dir) / "splits.json").exists() and not args.force:
    raise SystemExit("splits.json already exists. Splits are frozen; use --force only before any training.")
df, meta = build_splits(cfg.paths.data_root, cfg.paths.splits_dir, tuple(cfg.splits.fractions),
                        cfg.seed, cfg.splits.num_workers)
print(meta["counts"])
print(df.groupby("split").agg(n=("patient_id", "size"), wt_ml=("wt_ml", "mean"),
                              pct_et=("has_et", "mean")).round(3))
