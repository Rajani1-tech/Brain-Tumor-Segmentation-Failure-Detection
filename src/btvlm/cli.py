import argparse

from btvlm.config import load_config


def get_cfg(description, extra=None):
    """Parse `-c a.yaml b.yaml --set key=val ...`; returns (cfg, args)."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("-c", "--config", nargs="+", default=["configs/default.yaml"])
    ap.add_argument("--set", nargs="*", default=[], dest="overrides", metavar="KEY=VAL")
    if extra:
        extra(ap)
    args = ap.parse_args()
    return load_config(args.config, args.overrides), args
