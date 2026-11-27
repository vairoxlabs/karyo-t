"""The two detectors: Karyo-T and the CNN it is distilled from, and checkpoint loading."""

import torch

from karyo.nn.cnn import ResNet
from karyo.nn.heads import Detector
from karyo.nn.neck import MultiLevelNeck
from karyo.nn.vit import ViT


def karyo_t(seed=0, img_size=512, drop_path=0.1):
    """Karyo-T (6,045,187 parameters): the ViT backbone, the multi-level neck and the heads,
    all initialised from seed; the global RNG is left as it was."""
    vit = ViT(img_size=img_size, drop_path=drop_path, seed=seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        neck = MultiLevelNeck(192, skip=vit.patch_embed.widths[2])
        return Detector(vit, neck.c, 16, neck=neck)


def cnn(seed=0):
    """The same-size CNN detector (6,055,131 parameters): ResNet features at stride 8 and the
    same heads. The heads are initialised from the global RNG, as for karyo_t."""
    backbone = ResNet(seed=seed)
    return Detector(backbone, backbone.width, 8)


BUILD = {"karyo-t": karyo_t, "cnn": cnn}


def load(path, device="cpu"):
    """(model in eval mode on device, checkpoint dict) from a checkpoint of scripts/train.py
    or a released weight file: {"model": state dict, "arch", "mean", "std" (1, 3, 1, 1)
    normalisation of [0, 1] RGB, "threshold", "held_out", ...}."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = BUILD[ck["arch"]]()
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck
