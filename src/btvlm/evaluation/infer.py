import torch
from monai.inferers import sliding_window_inference


def amp_dtype(cfg, device):
    """None = full fp32. bf16 is the default: same range as fp32, no loss scaler needed."""
    p = cfg.train.get("precision", "bf16")
    if device.type != "cuda" or p == "fp32":
        return None
    return torch.bfloat16 if p == "bf16" else torch.float16


@torch.no_grad()
def predict_probs(model, image, cfg, device):
    """image: (1,4,D,H,W) -> sigmoid probabilities (1,3,D,H,W) on `device`."""
    model.eval()
    dt = amp_dtype(cfg, device)
    with torch.autocast(device_type=device.type, dtype=dt or torch.float32, enabled=dt is not None):
        logits = sliding_window_inference(
            image.to(device, non_blocking=True), list(cfg.infer.roi_size),
            cfg.infer.sw_batch_size, model, overlap=cfg.infer.overlap, mode="gaussian")
    return torch.sigmoid(logits.float())


def load_model(cfg, ckpt_path, device):
    from btvlm.models.factory import build_model
    model = build_model(cfg).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    return model.eval()
