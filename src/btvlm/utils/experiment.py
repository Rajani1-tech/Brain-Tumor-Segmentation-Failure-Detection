"""Run directories with a frozen config + provenance for reproducibility."""
import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path

from omegaconf import OmegaConf


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def create_run_dir(cfg) -> Path:
    run_dir = Path(cfg.paths.results) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir / "config_resolved.yaml")
    meta = {"time": datetime.now().isoformat(), "python": platform.python_version(),
            "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain"))}
    try:
        import monai
        import torch
        meta.update(torch=torch.__version__, monai=monai.__version__,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        pass
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return run_dir
