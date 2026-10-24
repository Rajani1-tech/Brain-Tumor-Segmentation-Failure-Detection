"""Phase 3/6: per-patient Dice/HD95/sensitivity/precision/time/memory on a split."""
import json

from btvlm.cli import get_cfg
from btvlm.evaluation.evaluate import evaluate_split

def extra(ap):
    ap.add_argument("--split", default="val", choices=["val", "detect", "test"])
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--no-hd95", action="store_true")

cfg, args = get_cfg(__doc__, extra)
if args.split == "test":
    print("NOTE: the test split must only be used for final reporting.")
df = evaluate_split(cfg, args.split, args.ckpt, with_hd95=not args.no_hd95)
cols = [c for c in df.columns if c.startswith(("dice_", "hd95_", "sens_", "prec_"))] + ["infer_time_s", "peak_gpu_mb"]
print(df[cols].agg(["mean", "std"]).round(3).T)
