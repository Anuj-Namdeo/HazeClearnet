"""
blocks.py  —  HazeClearNet-DCA V5 (Generalization-Hardened)

CHANGE LOG vs V4
────────────────
1.  DWSResidualBlock: removed learnable `scale` parameter (torch.ones*0.1).
    Evidence: the per-block scale is a capacity multiplier that learns to
    amplify residual paths during training, increasing memorization risk.
    Replaced by a fixed scalar 0.1 controlled by config to remain constant.

2.  Added DropPath (Stochastic Depth): residual paths can be randomly
    zeroed at training time. This is the single most effective structural
    regularizer for residual networks (Huang et al. 2016, used in all
    modern ViT/ConvNeXt variants). Drop rate is passed per-block.

3.  ConvBnAct: added groups parameter support (needed for depthwise calls
    from outside). Minor API improvement.

4.  GatedFeatureCalibration: kept identical — it is already lightweight
    and its initialization near 0.5 is correct.

5.  ChannelContextBlock: unchanged in structure; reduction default kept 4.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────
# DROP PATH  (Stochastic Depth)
# ──────────────────────────────────────────────────────────────

class DropPath(nn.Module):
    """
    Stochastic Depth / DropPath regularization.

    During training, randomly zeros the entire residual branch for a
    fraction `drop_prob` of samples in the batch.  This is equivalent
    to randomly removing layers at training time, which strongly
    discourages texture memorization and improves generalization.

    Reference: "Deep Networks with Stochastic Depth" (Huang et al., 2016).
               Applied pervasively in ConvNeXt, DeiT, EfficientNetV2.

    At inference: identity (no stochastic behavior).

    Args:
        drop_prob: probability that the residual branch is zeroed.
                   Typical range [0.05, 0.20] for dehazing models.
    """

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        # shape: [B, 1, 1, 1] — drop entire sample, not individual pixels
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand  = torch.empty(shape, dtype=x.dtype, device=x.device)
        rand.bernoulli_(keep_prob)
        if keep_prob > 0.0:
            rand.div_(keep_prob)   # scale-correct at training time
        return x * rand


# ──────────────────────────────────────────────────────────────
# ACTIVATION FACTORY
# ──────────────────────────────────────────────────────────────

def get_activation(name: str = 'silu') -> nn.Module:
    activations = {
        'leaky': nn.LeakyReLU(0.2, inplace=True),
        'silu':  nn.SiLU(inplace=True),
        'gelu':  nn.GELU(),
        'mish':  nn.Mish(inplace=True),
        'relu':  nn.ReLU(inplace=True),
    }
    if name not in activations:
        raise ValueError(f"Unsupported activation: '{name}'. "
                         f"Choose from: {list(activations.keys())}")
    return activations[name]


# ──────────────────────────────────────────────────────────────
# CONV + BN + ACT
# ──────────────────────────────────────────────────────────────

class ConvBnAct(nn.Module):
    """
    Standard Conv2d → BatchNorm2d → Activation building block.

    Args:
        in_ch, out_ch : channels
        kernel_size   : default 3
        stride        : default 1
        padding       : default 1
        groups        : default 1 (set = in_ch for depthwise)
        bias          : default False (BN makes bias redundant)
        activation    : activation name (see get_activation)
    """

    def __init__(
        self,
        in_ch:      int,
        out_ch:     int,
        kernel_size: int = 3,
        stride:     int  = 1,
        padding:    int  = 1,
        groups:     int  = 1,
        bias:       bool = False,
        activation: str  = 'leaky',
    ):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding,
                      groups=groups, bias=bias),
            nn.BatchNorm2d(out_ch),
            get_activation(activation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ──────────────────────────────────────────────────────────────
# DEPTHWISE SEPARABLE CONV
# ──────────────────────────────────────────────────────────────

class DepthwiseSeparableConv(nn.Module):
    """
    Depthwise (grouped) → Pointwise → BN → Act.

    Args:
        dilation: default 1. Set >1 for dilated DWS in PhysicsAwarePath.
    """

    def __init__(
        self,
        in_ch:      int,
        out_ch:     int,
        kernel_size: int = 3,
        stride:     int  = 1,
        padding:    int  = 1,
        dilation:   int  = 1,
        activation: str  = 'silu',
    ):
        super().__init__()
        # Adjust padding for dilation
        effective_padding = padding if dilation == 1 else dilation
        self.dw  = nn.Conv2d(in_ch, in_ch, kernel_size, stride,
                             effective_padding, dilation=dilation,
                             groups=in_ch, bias=False)
        self.pw  = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn  = nn.BatchNorm2d(out_ch)
        self.act = get_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        return self.act(x)


# ──────────────────────────────────────────────────────────────
# DWS RESIDUAL BLOCK  (with DropPath)
# ──────────────────────────────────────────────────────────────

class DWSResidualBlock(nn.Module):
    """
    Two-layer DWS residual block.

    V5 change: Removed the learnable `scale` parameter (was 0.1 init).
    A learned scale can grow during training, amplifying residual paths
    and increasing memorization capacity.  Replaced by a fixed residual
    weight (always 0.1) + DropPath stochastic regularization.

    DropPath randomly zeros the residual branch at training time, acting
    as structured dropout over the entire block output.

    Shape: [B, C, H, W] → [B, C, H, W]  (identity)
    """

    def __init__(
        self,
        channels:   int,
        activation: str   = 'silu',
        drop_path:  float = 0.0,
        residual_scale: float = 0.1,
    ):
        super().__init__()
        self.conv1      = DepthwiseSeparableConv(channels, channels, activation=activation)
        self.conv2      = DepthwiseSeparableConv(channels, channels, activation=activation)
        self.drop_path  = DropPath(drop_path)
        self.res_scale  = residual_scale   # fixed, not learnable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        return residual + self.drop_path(self.res_scale * out)


# ──────────────────────────────────────────────────────────────
# LARGE KERNEL BRANCH  (7×7 Depthwise)
# ──────────────────────────────────────────────────────────────

class LargeKernelBranch(nn.Module):
    """
    7×7 (or configurable) depthwise + pointwise for medium-range context.

    Motivation: captures haze patterns at scales larger than 3×3 DWS
    without the O(N²) cost of self-attention. Purely convolutional.

    Shape: [B, C, H, W] → [B, C, H, W]
    """

    def __init__(
        self,
        channels:    int,
        kernel_size: int = 7,
        activation:  str = 'silu',
    ):
        super().__init__()
        padding  = kernel_size // 2
        self.dw  = nn.Conv2d(channels, channels, kernel_size,
                             padding=padding, groups=channels, bias=False)
        self.pw  = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn  = nn.BatchNorm2d(channels)
        self.act = get_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        return self.act(x)


# ──────────────────────────────────────────────────────────────
# CHANNEL CONTEXT BLOCK  (SE-lite)
# ──────────────────────────────────────────────────────────────

class ChannelContextBlock(nn.Module):
    """
    Squeeze-and-Excitation style channel recalibration.

    Global average pool → bottleneck FC → sigmoid gate → channel-wise multiply.

    reduction=4: keeps parameter count to C²/16.
    Shape: [B, C, H, W] → [B, C, H, W]
    """

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        reduced   = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gate = nn.Sequential(
            nn.Conv2d(channels, reduced, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(self.pool(x))


# ──────────────────────────────────────────────────────────────
# GATED FEATURE CALIBRATION  (confidence-driven skip gate)
# ──────────────────────────────────────────────────────────────

class GatedFeatureCalibration(nn.Module):
    """
    Multiplicative gating of skip-connection features by confidence map.

    Confidence map C ∈ [0,1] is projected to C-dimensional gate via 1×1 conv.
    Gate initialization near 0.5 ensures neutral startup (no information loss
    at epoch 0).

    Shape: features [B, C, H, W], gate_signal [B, 1, H', W'] → [B, C, H, W]
    """

    def __init__(self, channels: int):
        super().__init__()
        self.gate_proj = nn.Conv2d(1, channels, 1, bias=True)
        nn.init.zeros_(self.gate_proj.bias)
        nn.init.constant_(self.gate_proj.weight, 0.1)

    def forward(
        self,
        features:    torch.Tensor,   # [B, C, H, W]
        gate_signal: torch.Tensor,   # [B, 1, H', W']  (may differ spatially)
    ) -> torch.Tensor:
        if gate_signal.shape[2:] != features.shape[2:]:
            gate_signal = F.interpolate(
                gate_signal, size=features.shape[2:],
                mode='bilinear', align_corners=False,
            )
        gate = torch.sigmoid(self.gate_proj(gate_signal))
        return features * gate
