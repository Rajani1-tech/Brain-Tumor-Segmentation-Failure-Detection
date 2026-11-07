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
