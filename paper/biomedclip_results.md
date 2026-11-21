# Exploratory BiomedCLIP Failure-Detection Results

**Status:** Exploratory, post-hoc analysis  
**Primary study:** HLIP-based brain-tumor segmentation failure detection  
**Date:** 2026-11-21

## 1. Research question

Can vision-language model (VLM) features, combined with segmentation
uncertainty, improve the detection of 3D brain-tumor segmentation failures?

BiomedCLIP was evaluated as an exploratory follow-up to the previously
frozen HLIP experiment. It does not replace or redefine the primary analysis.

## 2. Model and feature extraction

**Model:**
`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`

BiomedCLIP is a biomedical image-text model pretrained using
PubMed Central figure-caption pairs.

### Input protocol

- Modalities: FLAIR and T1ce.
- MRI volumes were processed in canonical RAS orientation.
- Intensities were clipped at the 99.5th percentile of nonzero voxels.
- Sixteen axial slices were sampled across the central 60% of the
  FLAIR brain extent.
- The same slice indices were used for both modalities.
- Each modality used its own 99.5th-percentile nonzero intensity for clipping.
- Intensities were scaled to 0–255 uint8; images were transposed and flipped to display anterior up.
- Grayscale slices were replicated into three channels, followed by BiomedCLIP's preprocessing transform.
- Sixteen slice positions were requested. Because indices are rounded and passed through `np.unique`, the implementation does not guarantee 16 unique slices for every volume.

### Text prompts

1. brain MRI showing a tumor
2. normal brain MRI
3. brain MRI showing edema
4. brain MRI showing an enhancing lesion

### Patient-level features

- `feat_bmc_tumour_margin`: mean scaled similarity margin between
  the tumor and normal-brain prompts.
- `feat_bmc_prompt_entropy`: mean entropy of the softmax distribution
  over the four prompt similarities.
- `feat_bmc_margin_sd`: standard deviation of the tumor margin
  across input images.

The three features were used in the BiomedCLIP-only detector. Cosine similarities were multiplied by the model's learned exponential logit scale before calculating the margins and four-prompt softmax entropy.

## 3. Evaluation protocol

- Dataset: BraTS 2021.
- Segmentation model: 3D U-Net, seed 42.
- Failure target: whole-tumor (WT) Dice below 0.85 (primary).
- Secondary failure target: WT Dice below 0.90.
- Detector: StandardScaler followed by class-balanced logistic regression.
- Logistic regression regularization: C = 0.1.
- Cross-validation: repeated stratified 5-fold CV, 10 repeats,
  seeds 42–51.
- Out-of-fold decision scores from the 10 repeats were averaged per patient for the learned detectors.
- The raw entropy baseline was evaluated directly using its existing uncertainty score, without fitting a detector.
- Paired patient bootstrap: 2,000 resamples, applied to fixed out-of-fold predictions.

### Evaluation pools

| Pool | Patients | Failures at WT Dice < 0.85 | Definition |
|---|---:|---:|---|
| Pool A | 439 | 43 | Validation, detection, and designated test patients |
| Pool B | 282 | 28 | Validation and detection patients; excludes designated test patients |

**Important:** Pool A includes the designated test patients and must not
be described as an untouched independent test evaluation. Pool B is
also an exploratory cross-validation analysis, not an independent
holdout evaluation.

## 4. Results

Values are AUROC / AUPRC.

### Primary threshold: WT Dice < 0.85

| Method | Pool A (n=439) | Pool B (n=282) |
|---|---:|---:|
| Raw entropy | 0.889 / 0.688 | 0.863 / 0.649 |
| BiomedCLIP only | 0.745 / 0.308 | 0.760 / 0.352 |
| Entropy + BiomedCLIP | 0.873 / 0.645 | 0.833 / 0.597 |
| HLIP only | 0.523 / 0.108 | 0.490 / 0.120 |
| Entropy + HLIP | 0.874 / 0.659 | 0.814 / 0.612 |

### Secondary threshold: WT Dice < 0.90

| Method | Pool A (n=439) | Pool B (n=282) |
|---|---:|---:|
| Raw entropy | 0.876 / 0.718 | 0.882 / 0.722 |
| BiomedCLIP only | 0.756 / 0.455 | 0.807 / 0.532 |
| Entropy + BiomedCLIP | 0.871 / 0.690 | 0.869 / 0.686 |
| HLIP only | 0.556 / 0.242 | 0.560 / 0.236 |
| Entropy + HLIP | 0.866 / 0.700 | 0.866 / 0.699 |

### Primary Pool A confidence intervals

At WT Dice < 0.85:

| Method | AUROC (95% CI) | AUPRC (95% CI) |
|---|---|---|
| Raw entropy | 0.889 (0.817–0.949) | 0.688 (0.548–0.810) |
| BiomedCLIP only | 0.745 (0.667–0.812) | 0.308 (0.194–0.456) |
| Entropy + BiomedCLIP | 0.873 (0.800–0.936) | 0.645 (0.500–0.770) |
| HLIP only | 0.523 (0.430–0.612) | 0.108 (0.074–0.168) |
| Entropy + HLIP | 0.874 (0.796–0.937) | 0.659 (0.512–0.783) |

## 5. Paired comparisons: primary Pool A

Differences are calculated as the first method minus the second.

| Comparison | AUROC difference (95% bootstrap CI) | AUPRC difference (95% bootstrap CI) |
|---|---|---|
| Entropy + BiomedCLIP vs raw entropy | -0.016 (-0.034 to -0.001) | -0.043 (-0.081 to -0.010) |
| Entropy + HLIP vs raw entropy | -0.016 (-0.025 to -0.008) | -0.029 (-0.048 to -0.014) |
| Entropy + BiomedCLIP vs entropy + HLIP | -0.001 (-0.018 to 0.014) | -0.014 (-0.048 to 0.017) |

The analysis script also reports `p_boot`, a two-sided bootstrap
tail-proportion estimate. This is not a conventional null-based
hypothesis-test p-value and should not be interpreted as one.

## 6. Interpretation

The main observations are:

1. Raw segmentation entropy is a strong baseline for detecting
   segmentation failures in these experiments.
2. BiomedCLIP-only features perform below the raw entropy baseline.
3. Adding BiomedCLIP features to entropy does not demonstrate
   incremental improvement over entropy alone.
4. The same general pattern is observed at both failure thresholds
   and in both evaluation pools.
5. HLIP-only features also perform poorly in this experiment, while
   adding HLIP features does not improve on raw entropy.
6. The combined BiomedCLIP and combined HLIP models have similar
   observed performance; the current analysis does not establish
   meaningful superiority of either one.

These results do not establish that VLMs generally cannot detect
segmentation failures. They apply only to the evaluated models,
features, prompts, data, and protocol.

## 7. Statistical and methodological limitations

- This is an exploratory, post-hoc BiomedCLIP analysis.
- Two VLMs were examined; no multiplicity correction was applied.
- Pool A includes designated test patients, so it is not an
  untouched final test set.
- Pool B is cross-validation on a restricted patient pool, not an
  independent external test set.
- Bootstrap confidence intervals and paired differences are
  calculated from fixed out-of-fold predictions. They do not
  incorporate variability from retraining the complete CV pipeline.
- The reported `p_boot` values are two-sided bootstrap tail-proportion estimates based on the proportion of resampled differences at or beyond zero. They are not conventional null-based hypothesis-test p-values.
- The percentile bootstrap intervals condition on the fixed out-of-fold predictions and do not capture variability from retraining the cross-validation pipeline.
- The number of failures is relatively small, particularly at
  WT Dice < 0.85.
- These results should not be generalized to all biomedical VLMs.

## 8. Reproducibility and archived files

The following files preserve the four aggregate result summaries:

- `exploratory_bmc_poolA_thr0.85.json`
- `exploratory_bmc_poolA_thr0.9.json`
- `exploratory_bmc_poolB_thr0.85.json`
- `exploratory_bmc_poolB_thr0.9.json`

Location:
`paper/exploratory_biomedclip_results/`

The experimental plan and environment record are:

- `paper/biomedclip_plan.md`
- `paper/biomedclip_env_freeze.txt`

Feature extraction and analysis scripts:

- `scripts/biomedclip_features.py`
- `scripts/bmc_analysis.py`

## 9. Overall conclusion

In this exploratory evaluation, BiomedCLIP features did not provide
demonstrable incremental value beyond raw segmentation entropy for
detecting 3D brain-tumor segmentation failures. Raw entropy remained
the strongest observed baseline.

This negative finding motivates further investigation into whether
VLM representations can contribute complementary information under
more rigorous independent evaluation, alternative feature designs,
or different failure definitions.
