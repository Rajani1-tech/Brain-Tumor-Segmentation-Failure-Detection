"""Guard against the TC/WT channel swap: REGIONS must match MONAI's BraTS label conversion."""
import numpy as np
import pytest

from btvlm.evaluation.metrics import REGIONS


def test_regions_match_monai_conversion():
    monai_t = pytest.importorskip("monai.transforms")
    lab = np.zeros((1, 4, 4, 4), np.float32)
    lab[..., 0, 0] = 2   # edema only        -> WT
    lab[..., 1, 0] = 1   # necrotic core     -> TC + WT
    lab[..., 2, 0] = 4   # enhancing tumour  -> ET + TC + WT
    out = np.asarray(monai_t.ConvertToMultiChannelBasedOnBratsClasses()(lab))
    expect = {"WT": 3, "TC": 2, "ET": 1}
    for i, r in enumerate(REGIONS):
        assert int(out[i].sum()) == expect[r] * 4, f"channel {i} is not {r}"
