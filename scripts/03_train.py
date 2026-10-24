"""Phase 3: train the 3D U-Net baseline (resumes automatically from last.pt)."""
from btvlm.cli import get_cfg
from btvlm.training.trainer import train

cfg, _ = get_cfg(__doc__)
train(cfg)
