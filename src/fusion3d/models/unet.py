"""Compact U-Net for normalized camera depth."""

import torch
from torch import nn
from torch.nn import functional as F


def block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1),
        nn.ReLU(),
    )


class DepthUNet(nn.Module):
    def __init__(self, variant: str = "m0"):
        super().__init__()
        if variant not in {"m0", "m1"}:
            raise ValueError("variant must be m0 or m1")
        self.variant = variant
        self.enc0 = block(5 if variant == "m0" else 2, 16)
        self.enc1 = block(16, 32)
        self.enc2 = block(32, 64)
        self.bridge = block(64, 128)
        self.dec2 = block(192, 64)
        self.dec1 = block(96, 32)
        self.dec0 = block(48, 16)
        self.head = nn.Conv2d(16, 1, 1)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
                nn.init.zeros_(layer.bias)
        nn.init.xavier_normal_(self.head.weight)
        nn.init.constant_(self.head.bias, -1.5)

    def forward(self, image, sparse, mask_in):
        if sparse.ndim != 4 or any(size % 8 for size in sparse.shape[-2:]):
            raise ValueError("Depth input must be [B,1,H,W] with H and W divisible by 8")
        inputs = [sparse, mask_in]
        if self.variant == "m0":
            inputs.insert(0, image)
        s0 = self.enc0(torch.cat(inputs, dim=1))
        s1 = self.enc1(F.max_pool2d(s0, 2))
        s2 = self.enc2(F.max_pool2d(s1, 2))
        x = self.bridge(F.max_pool2d(s2, 2))
        for decoder, skip in ((self.dec2, s2), (self.dec1, s1), (self.dec0, s0)):
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = decoder(torch.cat([x, skip], dim=1))
        return F.softplus(self.head(x))
