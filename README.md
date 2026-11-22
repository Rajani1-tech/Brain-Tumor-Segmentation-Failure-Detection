# Vision-Language Features for 3D Brain Tumor Segmentation Failure Detection

<div align="center">

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MONAI](https://img.shields.io/badge/MONAI-3D%20Medical%20AI-blue)](https://monai.io/)
[![Dataset](https://img.shields.io/badge/Dataset-BraTS%202021-blue)](https://www.synapse.org/brats2021)
[![Task](https://img.shields.io/badge/Task-Segmentation%20Failure%20Detection-purple)]()
[![Research](https://img.shields.io/badge/Research-Independent%20Study-orange)]()

<br>

**Can frozen vision-language representations improve the detection of 3D brain tumor segmentation failures beyond segmentation-derived uncertainty?**

<br>

*A research-oriented investigation of uncertainty estimation, pretrained medical vision-language models, and post-hoc quality assessment on BraTS 2021.*

<br>

**Rajani Lamichhane**  
Computer Vision · Medical Image Analysis · Vision-Language Models · Trustworthy AI

</div>

---

## Abstract

Deep learning models can achieve strong performance in medical image segmentation while still producing inaccurate predictions on individual patients. Identifying these failures before relying on model outputs is an important component of trustworthy medical image analysis.

This project investigates whether pretrained vision-language model (VLM) representations provide complementary information for detecting failures in 3D brain tumor segmentation.

A 3D U-Net is trained on the BraTS 2021 dataset to segment brain tumor regions from multimodal MRI. Segmentation uncertainty features are extracted using test-time augmentation (TTA), while frozen pretrained vision-language models are evaluated as post-hoc feature extractors. The evaluated models include HLIP and BiomedCLIP.

Patient-level failure detection is formulated as a binary classification problem using whole-tumor (WT) Dice thresholds. A logistic regression detector is trained using designated validation and detection partitions, with a separate held-out test partition reserved for the primary evaluation.

The primary experiment shows that raw whole-tumor predictive entropy is a strong failure-detection baseline. The evaluated HLIP features do not demonstrate convincing incremental improvement when combined with entropy. Exploratory BiomedCLIP experiments similarly do not establish an advantage over the uncertainty baseline.

These findings highlight an important distinction between semantic medical-image representations and representations that explicitly capture segmentation quality. The results motivate further investigation into mask-aware foundation-model features for medical segmentation quality assessment.

> **Research scope:** This project evaluates specific pretrained models and feature-extraction strategies. It does not establish that vision-language models in general are ineffective for segmentation failure detection.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Research Question](#2-research-question)
3. [Dataset](#3-dataset)
4. [Methodology](#4-methodology)
5. [Experimental Design](#5-experimental-design)
6. [Primary Results: HLIP](#6-primary-results-hlip)
7. [Exploratory Results: BiomedCLIP](#7-exploratory-results-biomedclip)
8. [Key Findings](#8-key-findings)
9. [Limitations](#9-limitations)
10. [Future Research Directions](#10-future-research-directions)
11. [Project Structure](#11-project-structure)
12. [Reproducibility](#12-reproducibility)
13. [References](#13-references)
14. [Citation](#14-citation)

---

## 1. Introduction

Medical image segmentation is increasingly performed using deep learning architectures capable of producing detailed anatomical and pathological predictions. Despite strong average segmentation performance, these models can produce substantial errors on individual cases.

A high average Dice score does not guarantee that every prediction is reliable.

In clinical and research applications, a segmentation model should ideally provide not only a predicted mask but also an indication of when its prediction may be incorrect.

This motivates **segmentation failure detection**, also referred to as segmentation quality control or post-hoc segmentation quality assessment.

Traditional approaches estimate prediction reliability using uncertainty measures such as:

- Predictive entropy.
- Prediction variance.
- Test-time augmentation disagreement.
- Ensemble disagreement.
- Confidence aggregation.

Meanwhile, pretrained medical vision-language models have demonstrated the ability to learn semantic representations from large-scale image-text datasets.

This project investigates whether those representations can provide additional information for identifying segmentation failures.

### Research motivation

A pretrained medical VLM may recognize tumor-related semantic patterns in MRI images. However, semantic recognition does not necessarily imply an understanding of whether a segmentation mask correctly captures the tumor's spatial extent and boundaries.

For example, an MRI may contain a recognizable glioma while the segmentation model:

- Under-segments the tumor.
- Over-segments the tumor.
- Misses a tumor component.
- Produces fragmented predictions.
- Incorrectly delineates the tumor boundary.

The central motivation is to investigate whether frozen VLM features can help detect such failures beyond the segmentation model's own uncertainty estimates.

---

## 2. Research Question

### Primary research question

**Can frozen pretrained vision-language representations, combined with segmentation uncertainty, improve the detection of 3D brain tumor segmentation failures?**

### Research objectives

1. Develop a 3D brain tumor segmentation pipeline using BraTS 2021.
2. Extract segmentation-derived uncertainty features using test-time augmentation.
3. Evaluate frozen pretrained medical vision-language models as post-hoc feature extractors.
4. Compare VLM-only features against uncertainty-based failure detection.
5. Investigate whether combining VLM representations with uncertainty improves failure detection.
6. Evaluate performance across multiple definitions of segmentation failure.

### Experimental hypotheses

| Hypothesis | Description |
|---|---|
| H1 | Segmentation uncertainty contains useful information for identifying poor-quality predictions. |
| H2 | Frozen medical VLM features contain complementary information about segmentation failures. |
| H3 | Combining VLM features with uncertainty improves failure detection over uncertainty alone. |

The experiments do not support a consistent improvement under H3 for the evaluated VLM configurations.

---

## 3. Dataset

### BraTS 2021

The experiments use the BraTS 2021 brain tumor MRI dataset.

Dataset: [BraTS 2021](https://www.synapse.org/brats2021)

The dataset contains multimodal MRI volumes and expert-provided tumor segmentation annotations.

| Property | Description |
|---|---|
| Dataset | BraTS 2021 |
| Total patients | 1,251 |
| Imaging modalities | T1, T1ce, T2, FLAIR |
| Data representation | 3D MRI volumes |
| Segmentation target | Brain tumor subregions |
| Primary evaluation unit | Patient / 3D volume |

### MRI modalities

| Modality | Description |
|---|---|
| T1 | Anatomical information |
| T1ce | Contrast-enhanced anatomical information |
| T2 | Fluid-sensitive imaging |
| FLAIR | Fluid-attenuated inversion recovery |

### Tumor regions

The BraTS segmentation labels are used to derive three clinically relevant tumor regions:

- **Whole Tumor (WT):** Includes all tumor subregions.
- **Tumor Core (TC):** Includes the tumor core components.
- **Enhancing Tumor (ET):** Represents the enhancing tumor region.

The primary failure-detection target is based on Whole Tumor Dice.

### Patient-level data partitioning

The 1,251 patients are divided into four non-overlapping partitions.

| Partition | Patients | Purpose |
|---|---:|---|
| Train | 812 | Segmentation model development |
| Validation | 125 | Validation and detector fitting |
| Detect | 157 | Failure-detector fitting |
| Test | 157 | Held-out primary evaluation |
| **Total** | **1,251** | |

The partitions were generated using seed 42 and stratification based on WT volume quartile and ET presence.

The validation and detection partitions are used for failure-detector fitting. The held-out test partition is reserved for the primary evaluation.

The segmentation model's development data comprise the train and validation partitions.

### Data integrity

The split audit verified:

- No duplicate patient IDs across partitions.
- No overlapping patient IDs between partitions.
- Agreement between the recorded split files.
- Exclusion of detection and test patients from the segmentation model's five-fold development-data partitioning.

---

## 4. Methodology

### 4.1 Overall pipeline

The project consists of three main components:

1. 3D brain tumor segmentation.
2. Uncertainty and vision-language feature extraction.
3. Patient-level segmentation failure detection.

```text
                  BraTS 2021
                      |
             Multimodal 3D MRI
                      |
                      v
                 3D U-Net
                      |
              Predicted Segmentation
                      |
           +----------+-----------+
           |                      |
           v                      v
    Uncertainty Features    VLM Feature Extraction
           |                      |
           |                Frozen Pretrained VLMs
           |                      |
           +----------+-----------+
                      |
                      v
             Patient-Level Features
                      |
                      v
             Failure Detection Model
                Logistic Regression
                      |
                      v
              Failure Risk Score
                      |
                      v
              Held-Out Evaluation
```

### 4.2 3D U-Net segmentation model

A 3D U-Net is used as the primary segmentation architecture.

The model processes multimodal 3D MRI volumes and predicts tumor segmentation masks.

Recorded architecture configuration:

| Parameter | Value |
|---|---|
| Architecture | 3D U-Net |
| Input modalities | T1, T1ce, T2, FLAIR |
| Channels | 16, 32, 64, 128, 256 |
| Residual units | 2 |
| Dropout | 0.2 |
| ROI size | 128 × 128 × 128 |
| Batch size | 1 |
| Maximum epochs | 100 |
| Optimizer learning rate | 0.0002 |
| Weight decay | 0.00001 |
| Precision | BF16 |
| Random seed | 42 |

The selected checkpoint corresponds to epoch 79, based on the recorded validation aggregate metric.

The checkpoint-selection metric is the arithmetic mean of WT, TC, and ET Dice.

### 4.3 Segmentation uncertainty extraction

Uncertainty features are extracted using test-time augmentation.

Multiple augmented predictions are generated from the same MRI volume. The predictions are transformed back to the original orientation and used to calculate uncertainty and consistency measures.

The extracted feature families include:

- Predictive entropy.
- Prediction variance.
- Entropy and variance bands.
- Confidence.
- TTA prediction consistency.
- Logarithmic predicted tumor volume.

Features are calculated for WT, TC, and ET regions where applicable.

#### Raw entropy baseline

The primary simple baseline uses the raw whole-tumor entropy feature:

`feat_unc_WT_ent_in`

This baseline is training-free and directly measures uncertainty in the segmentation model's predicted whole-tumor probabilities.

### 4.4 HLIP: Primary VLM experiment

The primary VLM experiment uses the pretrained model:

`zch0414/hlip-2025_10_08`

The model is used as a frozen feature extractor.

**No fine-tuning on BraTS 2021 is performed.**

The extracted patient-level features include:

| Feature | Description |
|---|---|
| `feat_vlm_glioma_logodds` | Glioma-related log-odds feature |
| `feat_vlm_class_entropy` | Entropy of the model's class probabilities |
| `feat_vlm_p_other_tumour` | Probability associated with other tumor categories |

The VLM features are evaluated independently and in combination with segmentation-derived uncertainty.

### 4.5 BiomedCLIP: Exploratory VLM experiment

A second pretrained vision-language model is evaluated in an exploratory analysis.

Model:

`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`

BiomedCLIP is used without fine-tuning on BraTS 2021.

The extraction process uses FLAIR and T1ce MRI slices and compares image representations with predefined tumor-related and normal-tissue text prompts.

Extracted features include:

| Feature | Description |
|---|---|
| `feat_bmc_tumour_margin` | Difference between tumor-related and normal-prompt similarity |
| `feat_bmc_prompt_entropy` | Entropy across prompt similarities |
| `feat_bmc_margin_sd` | Variability of the similarity margin across images |

BiomedCLIP is treated as an exploratory extension rather than an independent primary test.

### 4.6 Failure definition

Segmentation failure is defined using the ground-truth whole-tumor Dice score.

A patient is classified as a failure when:

\[
y_{\mathrm{fail}} =
\begin{cases}
1 & \text{if } Dice_{WT} < \tau \\
0 & \text{otherwise}
\end{cases}
\]

Three thresholds are investigated:

- WT Dice < 0.80
- WT Dice < 0.85
- WT Dice < 0.90

The 0.85 threshold is the primary threshold.

### 4.7 Failure-detection model

A logistic regression classifier is used to estimate the probability of segmentation failure.

The recorded pipeline uses:

- StandardScaler.
- Class-balanced logistic regression.
- Regularization parameter C = 0.1.
- Maximum iterations = 5,000.
- Fixed random seed.

The evaluated feature configurations include:

| Configuration | Input features |
|---|---|
| Raw entropy | Whole-tumor entropy |
| Uncertainty | Extracted uncertainty features |
| VLM | HLIP features |
| Combined | Whole-tumor entropy + HLIP features |
| Size control | Tumor-volume-related features |

The detector is fitted using validation and detection partitions. The test partition is evaluated once using the frozen primary evaluation protocol.

---

## 5. Experimental Design

### 5.1 Primary evaluation

The primary evaluation compares:

1. Raw entropy.
2. All uncertainty features.
3. HLIP-only features.
4. Entropy + HLIP features.
5. Tumor-size control.

The main evaluation metrics are:

- Area Under the Receiver Operating Characteristic Curve (AUROC).
- Area Under the Precision-Recall Curve (AUPRC).
- Sensitivity at 5% false-positive rate.
- Sensitivity at 10% false-positive rate.

Patient-level paired bootstrap analysis is used to estimate confidence intervals for comparisons between methods.

The bootstrap analysis evaluates saved patient-level predictions. It does not refit the failure detector in every bootstrap sample, so the resulting intervals are conditional on the fitted predictions.

### 5.2 Exploratory BiomedCLIP evaluation

BiomedCLIP is evaluated separately using repeated stratified cross-validation on two exploratory patient pools:

- Pool A: validation + detection + test.
- Pool B: validation + detection.

These pools are not independent held-out test cohorts.

In particular, Pool A includes patients from the designated primary test partition. Therefore, the BiomedCLIP analysis is exploratory and must not be interpreted as an independent test evaluation.

The primary HLIP evaluation and exploratory BiomedCLIP evaluation are kept separate throughout the analysis.

---

## 6. Primary Results: HLIP

### 6.1 Held-out test performance

The following results correspond to the primary HLIP experiment on the 157-patient held-out test partition.

#### WT Dice < 0.80

| Method | AUROC | AUPRC |
|---|---:|---:|
| Raw entropy | 0.942 | 0.665 |
| All uncertainty | 0.964 | 0.662 |
| HLIP | 0.490 | 0.080 |
| Entropy + HLIP | 0.895 | 0.565 |
| Size control | 0.653 | 0.178 |

Failure cases: 6 / 157.

#### WT Dice < 0.85 — Primary threshold

| Method | AUROC | AUPRC |
|---|---:|---:|
| Raw entropy | **0.939** | **0.780** |
| All uncertainty | 0.946 | 0.754 |
| HLIP | 0.614 | 0.167 |
| Entropy + HLIP | 0.934 | 0.777 |
| Size control | 0.731 | 0.233 |

Failure cases: 15 / 157.

#### WT Dice < 0.90

| Method | AUROC | AUPRC |
|---|---:|---:|
| Raw entropy | 0.864 | **0.719** |
| All uncertainty | 0.861 | 0.669 |
| HLIP | 0.564 | 0.283 |
| Entropy + HLIP | 0.858 | 0.705 |
| Size control | 0.673 | 0.302 |

Failure cases: 31 / 157.

### 6.2 Main observations

1. Raw whole-tumor entropy provides a strong baseline across the evaluated thresholds.
2. HLIP-only features show substantially weaker failure-detection performance than entropy.
3. Combining HLIP features with entropy does not demonstrate a consistent improvement.
4. The broader uncertainty feature set performs competitively, but does not establish a consistent advantage over raw entropy.
5. Performance varies depending on the chosen WT Dice failure threshold.

### 6.3 Paired comparison at the primary threshold

At WT Dice < 0.85, the combined entropy + HLIP detector was compared against raw entropy.

| Metric | Difference (Combined − Entropy) | 95% Bootstrap CI |
|---|---:|---|
| AUROC | -0.0047 | [-0.0145, 0.0025] |
| AUPRC | -0.0034 | [-0.0159, 0.0100] |

Both intervals include zero.

These comparisons do not demonstrate a convincing improvement from adding HLIP features.

The bootstrap intervals are conditional on the fitted predictions and do not account for detector retraining variability.

---

## 7. Exploratory Results: BiomedCLIP

BiomedCLIP is investigated as a second frozen medical vision-language feature extractor.

The exploratory analysis compares BiomedCLIP features, HLIP features, and segmentation-derived uncertainty.

### 7.1 Exploratory Pool A

Pool A contains 439 patients from validation, detection, and test partitions.

| Method | AUROC | AUPRC |
|---|---:|---:|
| Raw entropy | 0.889 | 0.688 |
| BiomedCLIP | 0.745 | 0.308 |
| Entropy + BiomedCLIP | 0.873 | 0.645 |
| HLIP | 0.523 | 0.108 |
| Entropy + HLIP | 0.874 | 0.659 |

At WT Dice < 0.85, 43 patients are classified as failures.

### 7.2 Exploratory Pool B

Pool B contains 282 patients from validation and detection partitions.

| Method | AUROC | AUPRC |
|---|---:|---:|
| Raw entropy | 0.863 | 0.649 |
| BiomedCLIP | 0.760 | 0.352 |
| Entropy + BiomedCLIP | 0.833 | 0.597 |
| HLIP | 0.490 | 0.120 |
| Entropy + HLIP | 0.814 | 0.612 |

At WT Dice < 0.85, 28 patients are classified as failures.

### 7.3 Interpretation

The exploratory results show that:

- BiomedCLIP-only features do not outperform raw entropy.
- Combining BiomedCLIP features with entropy does not improve the observed AUROC.
- HLIP-only features are also comparatively weak.
- The observed pattern is consistent with the primary experiment.

**Important:** These results are exploratory cross-validation results, not an independent held-out evaluation. They should not be combined with the primary test results as if they were equivalent experiments.

---

## 8. Key Findings

### Finding 1 — Segmentation uncertainty is a strong baseline

Raw whole-tumor entropy demonstrates strong failure-detection performance in the primary evaluation.

This suggests that information already contained in the segmentation model's probability predictions can be highly useful for identifying potentially unreliable segmentations.

### Finding 2 — Frozen VLM features did not provide convincing incremental value

Neither the evaluated HLIP nor BiomedCLIP features demonstrate a consistent improvement over segmentation-derived entropy.

This finding is specific to the evaluated pretrained models, feature extraction strategies, dataset, and failure-detection protocol.

### Finding 3 — Semantic representation and segmentation quality are different tasks

A medical VLM can learn semantic relationships between MRI images and text without necessarily learning whether a predicted segmentation mask has accurate spatial boundaries.

The results motivate further investigation into features that explicitly incorporate the predicted segmentation mask.

### Finding 4 — Failure detection depends on the definition of failure

Changing the WT Dice threshold changes the number and difficulty of failure cases.

For this reason, multiple thresholds are reported rather than relying on a single arbitrary definition.

### Overall conclusion

The current experiments do not establish that frozen image-level vision-language features add useful information beyond a strong segmentation-derived uncertainty baseline.

The results motivate research into mask-aware foundation-model representations and more explicitly segmentation-oriented quality assessment.

---

## 9. Limitations

Several limitations should be considered when interpreting the results.

### Dataset and generalization

- Experiments use BraTS 2021 only.
- No independent external dataset validation has been completed.
- Results may not generalize to other scanners, acquisition protocols, institutions, or tumor populations.

### Segmentation model

- The primary study uses one 3D U-Net configuration and one recorded training seed.
- Model-to-model variability has not been fully investigated.
- The training-time Git working tree was recorded as dirty, limiting exact reconstruction of the complete historical source state.

### Vision-language models

- Only the evaluated pretrained HLIP and BiomedCLIP configurations are included.
- The VLMs are frozen and are not fine-tuned on BraTS 2021.
- VLM features are extracted from MRI images rather than explicitly conditioned on the predicted segmentation mask.
- Two-dimensional feature extraction and patient-level aggregation may not fully capture three-dimensional spatial relationships.

### Failure-detection evaluation

- The primary test set contains relatively few failure cases at the stricter thresholds.
- Bootstrap intervals are conditional on saved fitted predictions.
- The exploratory BiomedCLIP pools are not independent test cohorts.
- No external validation of the failure detector has been completed.

### Clinical interpretation

The resulting failure scores are research measurements, not validated clinical confidence estimates. The system is not intended for clinical decision-making.

---

## 10. Future Research Directions

Several directions could extend this work.

### 10.1 Mask-aware foundation-model features

Investigate frozen foundation-model representations using both the original MRI and predicted segmentation mask.

Potential approaches include:

- MRI and segmentation-mask overlays.
- Mask-weighted patch embeddings.
- Tumor-region feature pooling.
- Boundary-aware representations.

This may provide features more directly related to segmentation correctness.

### 10.2 Independent segmentation ensembles

Evaluate whether disagreement between independently trained segmentation models provides stronger failure-detection signals than TTA alone.

### 10.3 Dedicated segmentation quality estimation

Investigate supervised quality-estimation models that directly predict segmentation quality or voxel-level error probabilities.

### 10.4 Additional foundation models

Evaluate additional medical imaging foundation models under a consistent patient-level evaluation protocol.

### 10.5 External validation

Test the approach on independent medical imaging datasets to investigate robustness across institutions and acquisition conditions.

### 10.6 More comprehensive evaluation

Extend evaluation using:

- Risk-coverage curves.
- Area Under the Risk-Coverage Curve (AURC).
- Calibration analysis.
- Patient-level error stratification.
- Confidence intervals that incorporate model retraining variability.

---

## 11. Project Structure

The project separates model training, feature extraction, failure detection, evaluation, and manuscript documentation.

```text
brain-tumor-vlm/
│
├── configs/
│
├── scripts/
│   ├── 05_extract_uncertainty.py
│   ├── 06_failure_detection.py
│   ├── hlip_features.py
│   └── biomedclip_features.py
│
├── src/
│   └── btvlm/
│       ├── evaluation/
│       ├── failure/
│       └── utils/
│
├── paper/
│   ├── provenance/
│   │   └── primary_evaluation_sha256.txt
│   ├── exploratory_biomedclip_results/
│   └── biomedclip_results.md
│
├── results/
│   └── unet3d_seed42/
│       ├── features/
│       └── failure/
│
├── checkpoints/
│
├── data/
│
└── README.md
```

*This is a conceptual overview; exact files and directories may vary with the current repository version. Dataset files, checkpoints, and generated experiment outputs are not necessarily tracked in Git.*

---

## 12. Reproducibility

### Development environment

The recorded development environment includes:

| Component | Details |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| VRAM | 8 GB |
| Python | 3.x |
| PyTorch | 2.14.1+cu130 |
| CUDA | 13.0 |
| MONAI | 1.6.1 |
| Nibabel | 5.4.2 |
| Operating system | Ubuntu Linux |
| Random seed | 42 |

### Model provenance

The primary segmentation experiment is recorded under:

`unet3d_seed42`

The selected checkpoint corresponds to epoch 79.

The primary failure-detection evaluation was frozen at Git commit:

`5976bd4ceb399d4f5439d107e2806cb07c7a190c`

The subsequent repository audit found no differences in the primary evaluation script, detector implementation, or bootstrap statistics implementation between that commit and the audited repository revision.

A SHA-256 manifest is maintained at:

`paper/provenance/primary_evaluation_sha256.txt`

It records fingerprints for the primary evaluation source files, lock file, summary JSONs, and patient-level score CSVs.

### Reproduction notes

The repository contains scripts for uncertainty extraction, VLM feature extraction, and failure detection.

The primary evaluation was performed once on the designated held-out test partition. Reproducing the experiment requires the corresponding BraTS data, model checkpoint, pretrained model weights, configuration, and compatible environment.

Exact historical feature-extraction invocations and complete training-time source provenance are not fully preserved. Therefore, the repository should not claim bit-for-bit historical reproducibility.

Consult the configuration files and script documentation before executing any experiment. Avoid rerunning the frozen primary test evaluation when reproducing unrelated analyses.

---

## 13. References

1. Baid, U., et al. (2021). *The RSNA-ASNR-MICCAI BraTS 2021 Benchmark*. arXiv:2107.02314. [Paper](https://arxiv.org/abs/2107.02314)

2. Zenk, M., et al. (2025). *Comparative benchmarking of failure detection methods in medical image segmentation: Unveiling the role of confidence aggregation*. Medical Image Analysis, 101, 103392. [DOI](https://doi.org/10.1016/j.media.2024.103392)

3. Specktor-Fadida, B., et al. (2025). *SegQC: A segmentation network-based framework for multi-metric segmentation quality control and segmentation error detection*. Medical Image Analysis, 103, 103638. [DOI](https://doi.org/10.1016/j.media.2025.103638)

4. Wang, G., et al. (2019). *Aleatoric uncertainty estimation with test-time augmentation for medical image segmentation*. Neurocomputing. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6783308/)

5. Joham, S. J., et al. (2026). *Foundation Model and Radiomics Distance Scores for Post-Hoc Segmentation Failure Detection*. UNSURE, MICCAI Satellite Workshop. [Paper](https://papers.miccai.org/miccai-2026-sat/UNSURE2026_036.pdf)

6. Chen, Y., et al. (2026). *Large-Scale Label Quality Assessment for Medical Segmentation via a Vision-Language Judge and Synthetic Data*. IEEE ISBI 2026. [Paper](https://arxiv.org/abs/2601.14406)

---

## 14. Citation

This is an independent research project. It does not currently represent a peer-reviewed publication.

If you use or reference this repository, you may cite the project as:

```bibtex
@misc{lamichhane2026brainsegfailure,
  author       = {Lamichhane, Rajani},
  title        = {Vision-Language Features for 3D Brain Tumor Segmentation Failure Detection},
  year         = {2026},
  howpublished = {\url{https://github.com/Rajani1-tech/Brain-Tumor-Segmentation-Failure-Detection}},
  note         = {Independent research project using BraTS 2021}
}
```

---

## License

Add the repository's chosen license here. The license should match the actual `LICENSE` file in the repository.

---

## Author

**Rajani Lamichhane**

Computer Vision · Medical Image Analysis · Vision-Language Models · Trustworthy AI

GitHub: [Rajani1-tech](https://github.com/Rajani1-tech)

---

<div align="center">

*Investigating the reliability of deep learning predictions in medical image segmentation.*

</div>