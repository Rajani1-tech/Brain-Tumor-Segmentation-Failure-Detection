import random

import numpy as np


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        from monai.utils import set_determinism
        set_determinism(seed=seed)
    except ImportError:
        pass
