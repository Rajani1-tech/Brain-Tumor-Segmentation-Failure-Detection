# VLM feature plan (written before extracting features from any BraTS patient)
Model: zch0414/hlip-2025_10_08 (HLIP, CC BY-NC-SA 4.0 weights), default zero-shot prompts and templates, 48 slices.
Input: the 4 BraTS sequences as one study. No tuning of prompts on our data.
Features (fixed, exactly three; class names to be confirmed from the demo output):
 1. feat_vlm_glioma_logodds = log p(glioma) - log(1 - p(glioma))
 2. feat_vlm_class_entropy  = entropy of the zero-shot class distribution
 3. feat_vlm_p_other_tumour = p(meningioma) + p(metastasis)
Detectors: VLM-only = logistic regression (C=0.1) on features 1-3.
 Combined = logistic regression (C=0.1) on raw WT entropy + features 1-3.
Failure = WT Dice < 0.85 (sensitivity 0.90). Fit on detect+val, evaluate once on test.

## Preprocessing selection rule (added before any VLM feature was extracted)
Two intensity scalings are compared on the first 40 validation IMAGES only: "p995" (clip at the 99.5th
percentile of brain voxels) and "match" (brain-voxel quantiles mapped onto the HLIP demo scan).
Rule: choose the scaling under which more of the 40 patients are classified 'glioma' by argmax
(all BraTS patients have gliomas). Tie: choose p995. Segmentation Dice and failures are never used.
Orientation (--axes/--flips) is chosen by visual match with the demo picture only.

## Final preprocessing configuration
Selected after visual comparison with the official HLIP demo:
- Intensity scaling: p995 (selected by the preregistered 40-patient rule).
- NIfTI axes: 2,1,0.
- Flips: none.
- Number of slices: 48.

## Primary analysis (fixed before any test result was read)
- Primary: Combined (WT entropy + 3 HLIP features) vs raw WT entropy, AUROC, failure = WT Dice < 0.85,
  paired patient bootstrap (2000 resamples). All other comparisons, thresholds (0.80, 0.90) and metrics are
  secondary and descriptive; no multiplicity correction is applied to them.
- Extra pre-specified control: size-only detector (logistic regression on the 3 predicted-volume features).
- Development check on detect+val (cross-validated, before the final run): VLM-only AUROC about 0.51,
  Combined about 0.82, raw entropy about 0.86 at threshold 0.85. No feature, threshold or setting was
  changed in response.
- Final run: scripts/06_failure_detection.py, executed once, guarded by a run-once lock that records the commit.
