"""HLIP zero-shot scoring of ONE patient with user-typed text prompts (runs in the `hlip` venv).
Uses the frozen preprocessing (p995 scaling, axes 2,1,0, 48 slices). EXPLORATORY: writes only to --out."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import torch

import hlip_features as H

ap = argparse.ArgumentParser()
ap.add_argument("--pid", required=True)
ap.add_argument("--spec", required=True, help='JSON file: {"prompts": [...], "template": "{c}"}')
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
ap.add_argument("--data", default="data/brats2021")
args = ap.parse_args()

t0 = time.time()
spec = json.loads(Path(args.spec).read_text())
prompts, template = spec["prompts"], spec.get("template", "{c}")
if len(prompts) < 2 or "{c}" not in template:
    raise SystemExit("need at least 2 prompts and a template containing {c}")

model, _default_classifier, _names, _repo = H.load_hlip(args.device)
from open_clip import build_zero_shot_classifier, get_tokenizer
classifier = build_zero_shot_classifier(model, tokenizer=get_tokenizer(H.MODEL_NAME), classnames=prompts,
                                        templates=[template], num_classes_per_batch=None,
                                        device=args.device, use_tqdm=False)
idx = H.index_patients(args.data)
study = H.study_from_patient(idx[args.pid], (2, 1, 0), ())      # frozen preprocessing
image = H.prep_study(study)
with torch.no_grad():
    o = model(image=image.to(args.device))
    f = o["image_features"][:, 0, :]
    sims = (f @ classifier)[0]
    probs = (o["logit_scale"] * (f @ classifier)).softmax(dim=-1)[0]
res = {"pid": args.pid, "prompts": prompts, "template": template, "device": args.device,
       "probs": [float(v) for v in probs.cpu()], "similarities": [float(v) for v in sims.cpu()],
       "seconds": round(time.time() - t0, 1)}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(res, indent=2))
print(json.dumps(res))
