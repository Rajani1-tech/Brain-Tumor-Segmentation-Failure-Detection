# Brain tumour segmentation failure detection (BraTS 2021)

Can VLM-derived semantic information improve detection of unreliable 3D brain-tumour
segmentations beyond conventional uncertainty estimates? See `paper/` for the research plan.

## Layout
```
configs/      YAML configs (layered: default.yaml + experiment override + --set key=val)
src/btvlm/    library code (data, models, training, evaluation, failure, vlm)
scripts/      numbered CLI entry points = the pipeline
tests/        pytest (leakage, metrics, bootstrap)
splits/       FROZEN patient-level splits (commit splits.json + split_meta.json)
checkpoints/  model weights            (git-ignored)
results/      per-run metrics/configs  (git-ignored except summaries if you wish)
notebooks/    exploration only; never the source of reported numbers
```

## Setup
```bash
source .venv/bin/activate
pip install -e ".[dev]"      # torch is not touched; keep your CUDA build
make test
```

## Pipeline
| Step | Command | Output |
|---|---|---|
| 0 validate data | `make validate` | `results/data_validation.csv` |
| 1 frozen splits | `make split` | `splits/{splits.json, splits.csv, nnunet_splits_final.json}` |
| 2 visual QC | `python scripts/02_visualize.py` | `results/qc/*.png` |
| 3 train U-Net | `make train` | `checkpoints/<run>/{best,last}.pt`, `results/<run>/train_log.csv` |
| 4 evaluate | `python scripts/04_evaluate.py --split val` | `results/<run>/metrics_<split>.csv`, `summary_<split>.json` |
| 5 uncertainty | `make uncertainty` | `results/<run>/features/unc_{detect,test}.csv` |
| 6 failure detection | `make failure` | `results/<run>/failure/*.json` |

Override anything: `python scripts/03_train.py -c configs/default.yaml configs/unet3d.yaml --set train.max_epochs=50 run_name=unet3d_s1 seed=1`

Quick smoke test before a long run: `--set train.max_epochs=1 train.val_max_cases=3 run_name=smoke`.

## nnU-Net
```bash
make nnunet-prep
export nnUNet_raw=$PWD/data/nnunet/raw nnUNet_preprocessed=$PWD/data/nnunet/preprocessed nnUNet_results=$PWD/data/nnunet/results
nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity -c 3d_fullres
cp data/nnunet/raw/Dataset501_BraTS2021/splits_final.json $nnUNet_preprocessed/Dataset501_BraTS2021/
nnUNetv2_train 501 3d_fullres 0 --npz          # repeat folds 1-4 if time allows
nnUNetv2_predict -i $nnUNet_raw/Dataset501_BraTS2021/imagesTs -o results/nnunet_pred -d 501 -c 3d_fullres -f 0
python scripts/nnunet_evaluate.py --pred-dir results/nnunet_pred --split test
```
nnU-Net only ever sees train+val; detect/test are in `imagesTs`. Record its time/VRAM separately
(e.g. `nvidia-smi`), since `nnunet_evaluate.py` scores accuracy only. Verify the dataset.json
format against the installed nnU-Net version's docs.

## Protocol rules (keep the study valid)
1. Splits are created once and frozen (`01_make_splits.py` refuses to overwrite).
2. `train` fits segmentation; `val` selects checkpoints; `detect` fits the failure detector; `test` is used once for final reporting.
3. Failure threshold (`failure.dice_threshold`) is fixed in config BEFORE any test evaluation; other thresholds are sensitivity analyses.
4. Detector inputs are only `feat_unc_*` / `feat_vlm_*`. `gt_*` columns are evaluation labels and never features.
5. VLM features must come from the MRI / predicted mask only (see `src/btvlm/vlm/base.py`).
6. Every run stores `config_resolved.yaml` and `meta.json` (git commit, library versions, GPU).
7. Report negative results; run >=3 seeds for the final segmentation comparison if time allows.

## Metric conventions
Dice: both-empty = 1. HD95: both-empty = 0, one-empty = 373.13 (BraTS penalty). Sensitivity/precision are NaN when undefined and aggregated with NaN-aware means. Evaluation is done in the brain-cropped RAS space (background voxels do not affect Dice/HD95/sensitivity/precision). Inference timing includes sliding-window inference only (first case includes CUDA warm-up; drop or note it).
