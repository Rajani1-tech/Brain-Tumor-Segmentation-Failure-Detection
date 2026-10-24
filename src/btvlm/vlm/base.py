"""Interface that any VLM feature extractor must satisfy (Phase 4 is still open).

Contract: features are derived ONLY from the MRI (and optionally the model's predicted mask),
never from ground-truth masks. Return keys must start with `feat_vlm_`.
Write one CSV per split: results/<run>/features/vlm_<split>.csv with a `patient_id` column.
"""
from abc import ABC, abstractmethod


class VLMFeatureExtractor(ABC):
    name: str = "base"

    @abstractmethod
    def extract(self, patient_id: str, image, pred_mask=None) -> dict:
        """image: (4, D, H, W) normalised array. Return {'feat_vlm_*': float}."""
