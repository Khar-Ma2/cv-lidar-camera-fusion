"""Project depth backbone with a small supervised residual corrector.

Inspired by coarse-to-fine residual refinement in MSG-CHN and ScaffNet/FusionNet.
The optional spatial stage learns weights over nine neighbouring depth values;
it uses standard PyTorch operations and is not an implementation of DGDF/CSPN.
The backbone is frozen by default; the enlarged-data experiment explicitly trains it.
"""

import torch
from torch import nn
from torch.nn import functional as F

from fusion3d.models.multiscale import MultiScaleDepth
from fusion3d.models.unet import block


class DepthRefiner(nn.Module):
    def __init__(
        self, variant="m0", *, guided=False, bilateral=False, context=None, train_backbone=False
    ):
        super().__init__()
        if variant not in {"m0", "m1"}:
            raise ValueError("Refinement supports m0 or m1")
        if bilateral and not guided:
            raise ValueError("RGB distance bias requires spatial guidance")
        if context not in {None, "wide", "sparse"} or (context and not bilateral):
            raise ValueError("Additional context requires bilateral refinement")
        self.variant, self.guided, self.bilateral = variant, guided, bilateral
        self.context = context
        self.train_backbone = train_backbone
        if bilateral:
            self.color_strength = nn.Parameter(torch.zeros(()))
        self.base = MultiScaleDepth("m1").requires_grad_(train_backbone)
        self.enc0 = block(6, 16)
        self.enc1 = block(16, 32)
        self.bridge = block(32, 64)
        self.dec1 = block(96, 32)
        self.dec0 = block(48, 16)
        self.head = nn.Conv2d(16, 1, 1)
        if guided:
            self.affinity = nn.Conv2d(16, 9, 1)
            self.gate = nn.Conv2d(16, 1, 1)
        if context:
            self.context_affinity = nn.Conv2d(16, 9 if context == "wide" else 25, 1)
            self.context_gate = nn.Conv2d(16, 1, 1)
            self.context_color_strength = nn.Parameter(torch.zeros(()))
        for name, layer in self.named_modules():
            if not name.startswith("base") and isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        if guided:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        if context:
            nn.init.zeros_(self.context_gate.weight)
            nn.init.zeros_(self.context_gate.bias)
        self.base.eval()

    def train(self, mode=True):
        super().train(mode)
        if not self.train_backbone:
            self.base.eval()
        return self

    def forward(self, image, sparse, mask_in):
        if self.train_backbone:
            depth = self.base(None, sparse, mask_in)
        else:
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
        prediction = prediction.clamp_min(0)
        if self.context:
            prediction = self.refine_context(x, image, prediction, sparse, mask_in)
        return prediction.clamp_min(0)

    def refine_context(self, features, image, prediction, sparse, mask):
        # Both stencils span 5x5 pixels: nine dilated predictions or 25 measurements.
        kernel, dilation = (3, 2) if self.context == "wide" else (5, 1)
        padding = dilation * (kernel // 2)

        def neighbours(value, mode):
            padded = F.pad(value, (padding,) * 4, mode=mode)
            patches = F.unfold(padded, kernel, dilation=dilation)
            return patches.reshape(*value.shape[:2], kernel * kernel, *value.shape[-2:])

        colors = neighbours(image, "replicate")
        distance = (colors - image.unsqueeze(2)).square().mean(dim=1)
        distance = (distance / 0.01).clamp_max(20)
        logits = self.context_affinity(features)
        logits = logits - 2 * self.context_color_strength.tanh() * distance
        if self.context == "wide":
            values = neighbours(prediction, "replicate").squeeze(1)
            local = (logits.softmax(1) * values).sum(1, keepdim=True)
            correction = local - prediction
        else:
            # Exclude absent samples and padding. An empty window makes no correction.
            valid = neighbours(mask, "constant").squeeze(1) > 0
            weights = logits.masked_fill(~valid, -1e4).softmax(1) * valid
            weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-8)
            values = neighbours(sparse, "constant").squeeze(1)
            local = (weights * values).sum(1, keepdim=True)
            # KITTI raw LiDAR is noisy; bound rather than hard-copy its measurements.
            bound = 2.0 / 80.0
            correction = bound * torch.tanh((local - prediction) / bound)
            correction = correction * valid.any(1, keepdim=True)
        return prediction + self.context_gate(features).tanh() * correction
