# BiomedCLIP exploratory experiment: plan (written BEFORE any BiomedCLIP output exists)

Status: EXPLORATORY and post-hoc with respect to the pre-registered primary analysis (tag `final-analysis-frozen`,
primary result: HLIP features add nothing to raw entropy). Nothing here changes that analysis.

## Model
`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` (MIT licence), loaded with open_clip via
`hf-hub:`. 2D image-text model pretrained on PMC-15M figure-caption pairs. Environment: `~/venvs/biomedclip`.

## Inputs (images only; no labels, no segmentation outputs, no masks)
- Modalities: FLAIR and T1ce, treated as separate grayscale images replicated to 3 channels.
- Axial slices: 16 evenly spaced slices across the central 60% (20%-80%) of the brain's axial extent. Extent = slices whose
  non-zero voxel count is at least 1% of the maximum slice count, measured on the FLAIR volume. Same indices for both
  modalities.
- Intensity: clip to the 99.5th percentile of non-zero voxels of the volume, scale to 0-255 uint8. Anterior up.
- BiomedCLIP's own preprocessing transform is applied afterwards. 32 images per patient.

## Text prompts (fixed)
Template: `this is a photo of ` + label (template style from the model card).
1. brain MRI showing a tumor
2. normal brain MRI
3. brain MRI showing edema
4. brain MRI showing an enhancing lesion

## Features (exactly three, computed per patient from the 32 image-text cosine similarities)
Let s_i be the similarity vector of image i, scale the model's logit scale.
1. `feat_bmc_tumour_margin` = mean over images of scale * (s_i[prompt1] - s_i[prompt2])
2. `feat_bmc_prompt_entropy` = mean over images of the entropy of softmax(scale * s_i) over the 4 prompts
3. `feat_bmc_margin_sd` = standard deviation over images of scale * (s_i[prompt1] - s_i[prompt2])

## Detectors (same fixed settings as the main study)
StandardScaler + class-balanced logistic regression, C = 0.1, no tuning.
- Raw entropy (`feat_unc_WT_ent_in`, no training)
- BiomedCLIP-only (3 features)
- Combined-BMC (entropy + 3 BiomedCLIP features)
- For reference with the same CV: HLIP-only and Combined-HLIP (entropy + 3 HLIP features)

## Evaluation (cross-validated; no test-set fitting step)
- Failure: WT Dice < 0.85 (secondary 0.90).
- Repeated stratified 5-fold CV, 10 repeats (seeds 42-51); out-of-fold decision scores averaged over repeats per patient.
- Pools: (A) all 439 non-train patients (val + detect + test); (B) detect + val only (n = 282).
- Primary exploratory comparison: Combined-BMC vs raw entropy, AUROC, threshold 0.85, pool A, paired patient bootstrap
  (2000 resamples) on the out-of-fold scores. Everything else is descriptive.

## Rules
- No change to slices, prompts, scaling, features or detectors after extraction starts, whatever the result.
- Technical bug fixes are allowed only if they do not change the definitions above; record them.
- Results are reported either way, labelled exploratory, stating that two VLMs were examined
  (HLIP primary, BiomedCLIP exploratory) and that no multiplicity correction is applied.
- Pool A includes test patients whose other results have already been seen; this is stated in the paper.

## Deviation 1 (before any extraction): image orientation bug fix
The preview montage showed the images posterior-up (cerebellum at the top of the lowest slices), contradicting the plan's
"anterior up". Cause: BraTS volumes are stored with the anterior-posterior axis reversed relative to the row flip used.
Fix: volumes are reoriented to canonical RAS when loaded. Slice selection, scaling, prompts, features and detectors are
unchanged. Left-right follows the canonical convention (patient's left on the image left). No BiomedCLIP result had
been analysed at this point (features had been printed for one validation patient only).
