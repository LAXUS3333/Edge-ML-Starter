"""Backbones plus an optional ECA block.

Everything here returns a plain nn.Module with a standard forward. Keep it that
way: the export scripts assume a single tensor in, a single tensor out. Custom
control flow in forward() is the most common reason an ONNX export goes wrong.
"""
import math

import torch
import torch.nn as nn
from torchvision import models


class ECA(nn.Module):
    """Efficient Channel Attention (Wang et al., CVPR 2020).

    Channel attention with no dimensionality reduction: one 1D conv over the
    channel axis. Kernel size is adaptive to the channel count.
    """

    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 else t + 1
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.pool(x)                            # B, C, 1, 1
        y = y.squeeze(-1).transpose(-1, -2)         # B, 1, C
        y = self.conv(y)
        y = y.transpose(-1, -2).unsqueeze(-1)       # B, C, 1, 1
        return x * self.sigmoid(y)


_ARCHS = {
    "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V1),
    "mobilenet_v3_small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
}


def _replace_head(model, arch, num_classes):
    if arch.startswith("mobilenet") or arch.startswith("efficientnet"):
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    elif arch.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch.startswith("convnext"):
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    else:
        raise ValueError(f"No head rule for {arch}. Add one here.")
    return model


class ECAWrapper(nn.Module):
    """Insert ECA between the feature extractor and the classifier head."""

    def __init__(self, backbone, feat_channels):
        super().__init__()
        self.features = backbone.features
        self.eca = ECA(feat_channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = backbone.classifier

    def forward(self, x):
        x = self.features(x)
        x = self.eca(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def build_model(arch, num_classes, pretrained=True, eca=False):
    if arch not in _ARCHS:
        raise ValueError(f"Unknown arch '{arch}'. Options: {list(_ARCHS)}")
    fn, weights = _ARCHS[arch]
    model = fn(weights=weights if pretrained else None)
    model = _replace_head(model, arch, num_classes)

    if eca:
        if not hasattr(model, "features"):
            raise ValueError(f"eca=true is only wired up for feature-style backbones, not {arch}")
        with torch.no_grad():
            feat_channels = model.features(torch.zeros(1, 3, 224, 224)).shape[1]
        model = ECAWrapper(model, feat_channels)
    return model


def load_checkpoint(path, map_location="cpu"):
    """Checkpoints store the arch and class names, so eval never has to guess."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = build_model(
        ckpt["arch"], ckpt["num_classes"], pretrained=False, eca=ckpt.get("eca", False)
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
