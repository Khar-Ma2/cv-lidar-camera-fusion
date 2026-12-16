"""Separate modality encoders with feature concatenation at four resolutions.

Concepts: GuideNet (arXiv:1908.01238), ENet/PENet (arXiv:2103.00783).
This compact configuration uses ordinary convolutions, not their guided kernels,
confidence branches or propagation modules. Single-modality controls have the
same decoder and fused feature widths; their encoder has the full channel width.
"""

import torch
from torch import nn
from torch.nn import functional as F

from fusion3d.models.unet import block


class MultiScaleDepth(nn.Module):
    def __init__(self, variant="m0"):
        super().__init__()
        if variant not in {"m0", "m1", "rgb"}:
            raise ValueError("variant must be m0, m1 or rgb")
        self.variant = variant
        widths = (8, 16, 32, 64) if variant == "m0" else (16, 32, 64, 128)
        self.encoders = nn.ModuleDict()
        modalities = {"m0": ("rgb", "depth"), "m1": ("depth",), "rgb": ("rgb",)}[variant]
        for name in modalities:
            inputs = (3 if name == "rgb" else 2, *widths[:-1])
            self.encoders[name] = nn.ModuleList(
                block(before, after) for before, after in zip(inputs, widths, strict=True)
            )
        self.fusions = nn.ModuleList(
            nn.Sequential(nn.Conv2d(width, width, 1), nn.ReLU()) for width in (16, 32, 64, 128)
        )
        self.decoders = nn.ModuleList((block(192, 64), block(96, 32), block(48, 16)))
        self.head = nn.Conv2d(16, 1, 1)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)
        nn.init.xavier_normal_(self.head.weight)
        nn.init.constant_(self.head.bias, -1.5)

    def forward(self, image, sparse, mask_in):
        inputs = {}
        if "rgb" in self.encoders:
            inputs["rgb"] = image
        if "depth" in self.encoders:
            if sparse.shape != mask_in.shape or sparse.ndim != 4 or sparse.shape[1] != 1:
                raise ValueError("Sparse depth and validity must be matching [B,1,H,W]")
            inputs["depth"] = torch.cat((sparse, mask_in), dim=1)
        reference = next(iter(inputs.values()))
        if reference.ndim != 4 or any(size % 8 for size in reference.shape[-2:]):
            raise ValueError("Inputs must be BCHW with H and W divisible by 8")
        if "rgb" in inputs and (image.ndim != 4 or image.shape[1] != 3):
            raise ValueError("RGB must be [B,3,H,W]")
        if any(
            x.shape[0] != reference.shape[0] or x.shape[-2:] != reference.shape[-2:]
            for x in inputs.values()
        ):
            raise ValueError("Modalities must have matching batch and spatial dimensions")
        skips = []
        for level, fusion in enumerate(self.fusions):
            inputs = {
                name: self.encoders[name][level](F.max_pool2d(value, 2) if level else value)
                for name, value in inputs.items()
            }
            skips.append(fusion(torch.cat(list(inputs.values()), dim=1)))
        output = skips[-1]
        for decoder, skip in zip(self.decoders, reversed(skips[:-1]), strict=True):
            output = F.interpolate(
                output, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            output = decoder(torch.cat((output, skip), dim=1))
        return F.softplus(self.head(output))


def build_model(variant, architecture="early", *, train_backbone=False):
    if architecture in {
        "residual",
        "guided_residual",
        "bilateral_residual",
        "multiradius_residual",
        "sparse_residual",
    }:
        from fusion3d.models.refiner import DepthRefiner

        return DepthRefiner(
            variant,
            guided=architecture != "residual",
            bilateral=architecture
            in {"bilateral_residual", "multiradius_residual", "sparse_residual"},
            context={"multiradius_residual": "wide", "sparse_residual": "sparse"}.get(architecture),
            train_backbone=train_backbone,
        )
    if architecture == "multiscale":
        return MultiScaleDepth(variant)
    if architecture == "early":
        from fusion3d.models.unet import DepthUNet

        return DepthUNet(variant)
    raise ValueError(f"Unknown architecture: {architecture}")
