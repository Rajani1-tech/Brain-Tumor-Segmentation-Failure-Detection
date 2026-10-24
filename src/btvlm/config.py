"""YAML config loading with layering and dotlist overrides (OmegaConf)."""
from omegaconf import OmegaConf


def load_config(paths, overrides=None):
    paths = [paths] if isinstance(paths, str) else list(paths)
    cfg = OmegaConf.merge(*[OmegaConf.load(p) for p in paths])
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg
