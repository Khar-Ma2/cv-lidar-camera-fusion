"""Frozen project depth backbone with a small supervised residual corrector.

Inspired by coarse-to-fine residual refinement in MSG-CHN and ScaffNet/FusionNet.
The optional spatial stage learns weights over nine neighbouring depth values;
it uses standard PyTorch operations and is not an implementation of DGDF/CSPN.
"""

import torch
from torch import nn
from torch.nn import functional as F

from fusion3d.models.multiscale import MultiScaleDepth
from fusion3d.models.unet import block


class DepthRefiner(nn.Module):
    def __init__(self, variant="m0", *, guided=False, bilateral=False):
        super().__init__()
        if variant not in {"m0", "m1"}:
            raise ValueError("Refinement supports m0 or m1")
        if bilateral and not guided:
            raise ValueError("RGB distance bias requires spatial guidance")
        self.variant, self.guided, self.bilateral = variant, guided, bilateral
        if bilateral:
            self.color_strength = nn.Parameter(torch.zeros(()))
        self.base = MultiScaleDepth("m1").requires_grad_(False)
        self.enc0 = block(6, 16)
        self.enc1 = block(16, 32)
        self.bridge = block(32, 64)
        self.dec1 = block(96, 32)
        self.dec0 = block(48, 16)
        self.head = nn.Conv2d(16, 1, 1)
        if guided:
            self.affinity = nn.Conv2d(16, 9, 1)
            self.gate = nn.Conv2d(16, 1, 1)
        for name, layer in self.named_modules():
            if not name.startswith("base") and isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        if guided:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        self.base.eval()

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, image, sparse, mask_in):
        with torch.no_grad():
            depth = self.base(None, sparse, mask_in)
        if self.variant == "m1":
            image = depth.new_zeros(depth.shape[0], 3, *depth.shape[-2:])
        if image.shape != (depth.shape[0], 3, *depth.shape[-2:]):
            raise ValueError("RGB must match the depth batch and spatial dimensions")
        s0 = self.enc0(torch.cat((image, depth, sparse, mask_in), dim=1))
        s1 = self.enc1(F.max_pool2d(s0, 2))
        x = self.bridge(F.max_pool2d(s1, 2))
        x = self.dec1(
            torch.cat(
                (F.interpolate(x, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1),
                dim=1,
            )
        )
        x = self.dec0(
            torch.cat(
                (F.interpolate(x, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0),
                dim=1,
            )
        )
        # Depth is normalized by 80 m; bound the additive correction to 2 m.
        prediction = depth + (2.0 / 80.0) * torch.tanh(self.head(x))
        if self.guided:
            neighbours = F.unfold(F.pad(depth, (1, 1, 1, 1), mode="replicate"), 3)
            neighbours = neighbours.reshape(depth.shape[0], 9, *depth.shape[-2:])
            logits = self.affinity(x)
            if self.bilateral:
                colors = F.unfold(F.pad(image, (1, 1, 1, 1), mode="replicate"), 3)
                colors = colors.reshape(image.shape[0], 3, 9, *image.shape[-2:])
                distance = (colors - image.unsqueeze(2)).square().mean(dim=1)
                distance = (distance / 0.01).clamp_max(20)
                logits = logits - 2 * self.color_strength.tanh() * distance
            weights = logits.softmax(dim=1)
            local = (weights * neighbours).sum(dim=1, keepdim=True)
            prediction = prediction + torch.tanh(self.gate(x)) * (local - depth)
        return prediction.clamp_min(0)
