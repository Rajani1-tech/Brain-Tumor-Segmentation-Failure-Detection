import torch
from monai.inferers import sliding_window_inference


@torch.no_grad()
def predict_probs(model, image, cfg, device):
    """image: (1,4,D,H,W) -> sigmoid probabilities (1,3,D,H,W) on `device`."""
    model.eval()
    amp = bool(cfg.train.amp) and device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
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
