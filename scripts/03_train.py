"""Phase 3: train the 3D U-Net baseline (resumes automatically from last.pt)."""
import torch.multiprocessing as mp

from btvlm.cli import get_cfg
from btvlm.training.trainer import train

# Avoid "received 0 items of ancdata" (file-descriptor exhaustion when workers share tensors)
mp.set_sharing_strategy("file_system")

cfg, _ = get_cfg(__doc__)
train(cfg)
