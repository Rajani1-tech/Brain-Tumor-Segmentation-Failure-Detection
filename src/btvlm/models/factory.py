from monai.networks.nets import UNet


def build_model(cfg):
    m = cfg.model
    if m.name == "unet3d":
        return UNet(spatial_dims=3, in_channels=4, out_channels=3,
                    channels=list(m.channels), strides=list(m.strides),
                    num_res_units=m.num_res_units, dropout=m.dropout, norm="INSTANCE")
    raise ValueError(f"Unknown model '{m.name}'")
