"""
dual_path.py  —  Dual-Path Bottleneck with Confidence-Guided Fusion  (V5)

CHANGE LOG vs V4
────────────────
1.  PhysicsAwarePath: added DropPath to the residual shortcut.
    The physics path had no stochastic regularization in V4 — its output
    was always added to x without any dropout risk. This made the physics
    path a reliable memorization highway. DropPath rate = 0.10.

2.  ResidualDetailPath: MAJOR CHANGE.
    V4 used two DWSResidualBlock(Mish) + global residual.
    Problem: with a global residual AND per-block residuals AND a learned
    scale (now fixed 0.1), the residual detail path had effectively 3
    additive paths — high memorization risk.

    V5: One DWSResidualBlock(Mish) + DropPath on the block output.
    Rationale: the first DWS block captures the bulk of recoverable detail.
    The second block in V4 was primarily adding dataset-specific texture.
    Removing it reduces capacity while retaining generalization value.
    DropPath rate = 0.15 (higher since this path is the memorization risk).

3.  ConfidenceGuidedFusion: initialization of gate_proj.weight changed
    from all-zeros to small-random (std=0.01). All-zeros caused the gate
    to start at exactly sigmoid(0)=0.5 for all pixels — which is correct
    but means the gradient flows identically through both paths for the
    first several hundred steps. Small-random init breaks this symmetry.

4.  Post-fusion normalization: added Dropout2d(p=0.05) after post_norm.
    This is the final regularization layer before decoder — critical
    position to prevent bottleneck memorization.

5.  DualPathBottleneck: DropPath rates are now configurable via args.

=== CORE DESIGN (unchanged from V4 paper formulation) ===

PhysicsAwarePath:   Dilated DWS at {2,4} → GELU → CC recalibration
ResidualDetailPath: DWS residual → Mish  → norm
ConfidenceGuidedFusion: G = σ(W_g·C'), F = G·F_phys + (1-G)·F_res

=== Shape flow ===
    x:       [B, C3, H/8, W/8]
    F_phys:  [B, C3, H/8, W/8]
    F_res:   [B, C3, H/8, W/8]
    C':      [B, 1,  H/8, W/8]
    G:       [B, C3, H/8, W/8]
    fused:   [B, C3, H/8, W/8]
    B_out:   [B, C3, H/8, W/8]  (fused + x)
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import (
    ConvBnAct,
    DepthwiseSeparableConv,
    DWSResidualBlock,
    ChannelContextBlock,
    DropPath,
    get_activation,
)


# ──────────────────────────────────────────────────────────────
# PHYSICS-AWARE PATH
# ──────────────────────────────────────────────────────────────

class PhysicsAwarePath(nn.Module):
    """
    Physics-Aware Processing Path.

    Dilated DWS convolutions (dilation ∈ {2, 4}) capture haze topology
    at longer range, mimicking depth-dependent atmospheric effect radius.

    V5: DropPath on residual shortcut (drop_path=0.10).

    Shape: [B, C, H', W'] → [B, C, H', W']
    """

    def __init__(self, channels: int, drop_path: float = 0.10):
        super().__init__()

        # Dilated DW+PW at dilation=2  (receptive field ~5×5 effective)
        self.dil2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2,
                      groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            get_activation('gelu'),
        )

        # Dilated DW+PW at dilation=4  (receptive field ~9×9 effective)
        self.dil4 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=4, dilation=4,
                      groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            get_activation('gelu'),
        )

        # Multi-scale fusion: [dil2 || dil4] → channels
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            get_activation('gelu'),
        )

        # Channel context: global recalibration of physics features
        self.cc = ChannelContextBlock(channels, reduction=4)

        # DropPath on residual shortcut
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f2     = self.dil2(x)
        f4     = self.dil4(x)
        fused  = self.fuse(torch.cat([f2, f4], dim=1))
        out    = self.cc(fused)
        return x + self.drop_path(out)   # physics residual


# ──────────────────────────────────────────────────────────────
# RESIDUAL DETAIL PATH  (simplified in V5)
# ──────────────────────────────────────────────────────────────

class ResidualDetailPath(nn.Module):
    """
    Residual Detail Recovery Path  (V5 — simplified from V4).

    V4 used TWO DWSResidualBlock(Mish) + global residual.
    V5 uses ONE DWSResidualBlock(Mish) + DropPath + global residual.

    Rationale: The second DWS block in V4 primarily recovered
    dataset-specific texture (contributing to the 7dB generalization gap).
    Reducing to one block while adding DropPath achieves the same
    structural-detail recovery with lower memorization risk.

    Mish activation: smooth near-zero gradient → better texture recovery
    in low-activation (heavy-haze) regions than SiLU/ReLU.

    Shape: [B, C, H', W'] → [B, C, H', W']
    """

    def __init__(self, channels: int, drop_path: float = 0.15):
        super().__init__()

        self.block = DWSResidualBlock(
            channels, activation='mish', drop_path=drop_path,
        )

        self.norm = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            get_activation('mish'),
        )

        # Global residual DropPath (higher rate: this is the memorization risk)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        out = self.norm(out)
        return x + self.drop_path(out)


# ──────────────────────────────────────────────────────────────
# CONFIDENCE-GUIDED FUSION
# ──────────────────────────────────────────────────────────────

class ConfidenceGuidedFusion(nn.Module):
    """
    Confidence-Guided Spatially-Adaptive Fusion  (V5).

    Formulation (unchanged):
        C' = Interpolate(C, H', W')
        G  = σ( W_g ⊛ C' )              per-channel gate ∈ (0,1)
        F  = G ⊙ F_phys + (1-G) ⊙ F_res

    V5 change: gate_proj.weight initialized with small-random (std=0.01)
    instead of all-zeros. All-zeros causes perfect symmetry in the gate
    gradient for the first N steps, delaying meaningful confidence routing.
    Small-random breaks this symmetry immediately.

    Shape:
        F_phys:    [B, C, H', W']
        F_res:     [B, C, H', W']
        confidence:[B, 1, H,  W ]  (full resolution)
        → fused:   [B, C, H', W']
    """

    def __init__(self, channels: int):
        super().__init__()
        self.gate_proj = nn.Conv2d(1, channels, 1, bias=True)
        # Small-random init: breaks gradient symmetry vs all-zeros
        nn.init.normal_(self.gate_proj.weight, std=0.01)
        nn.init.zeros_(self.gate_proj.bias)

    def forward(
        self,
        F_phys:     torch.Tensor,   # [B, C, H', W']
        F_res:      torch.Tensor,   # [B, C, H', W']
        confidence: torch.Tensor,   # [B, 1, H,  W ]
    ) -> torch.Tensor:
        # Align confidence to bottleneck spatial size
        C_small = F.interpolate(
            confidence, size=F_phys.shape[2:],
            mode='bilinear', align_corners=False,
        )  # [B, 1, H', W']

        G      = torch.sigmoid(self.gate_proj(C_small))       # [B, C, H', W']
        fused  = G * F_phys + (1.0 - G) * F_res               # convex blend
        return fused


# ──────────────────────────────────────────────────────────────
# DUAL-PATH BOTTLENECK  (complete module)
# ──────────────────────────────────────────────────────────────

class DualPathBottleneck(nn.Module):
    """
    Complete Dual-Path Bottleneck  (V5).

    Integrates:
      1. PhysicsAwarePath    (dilated DWS, GELU, DropPath=0.10)
      2. ResidualDetailPath  (one DWS Mish block,  DropPath=0.15)
      3. ConfidenceGuidedFusion (small-random gate init)
      4. Post-fusion normalization + Dropout2d(0.05)

    Ablation: use_dual_path=False → physics path only (no fusion).

    Final output:
        B_out = post_norm(fused) + x  (global residual)

    Shape: [B, C3, H/8, W/8] → [B, C3, H/8, W/8]
    """

    def __init__(
        self,
        channels:        int,
        use_dual_path:   bool  = True,
        phys_drop_path:  float = 0.10,
        res_drop_path:   float = 0.15,
        post_dropout:    float = 0.05,
    ):
        super().__init__()
        self.use_dual_path = use_dual_path

        self.phys_path = PhysicsAwarePath(channels, drop_path=phys_drop_path)
        self.res_path  = ResidualDetailPath(channels, drop_path=res_drop_path) \
                         if use_dual_path else None
        self.fusion    = ConfidenceGuidedFusion(channels) if use_dual_path else None

        # Post-fusion normalization + feature dropout
        self.post_norm = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            get_activation('silu'),
            nn.Dropout2d(p=post_dropout),  # V5: added feature-level dropout
        )

    def forward(
        self,
        x:          torch.Tensor,   # [B, C3, H/8, W/8]
        confidence: torch.Tensor,   # [B, 1,  H,   W  ]
    ) -> torch.Tensor:
        """
        Returns:
            B_out: [B, C3, H/8, W/8]
        """
        F_phys = self.phys_path(x)                        # physics features

        if not self.use_dual_path:
            return self.post_norm(F_phys) + x             # ablation: physics only

        F_res  = self.res_path(x)                         # detail features
        fused  = self.fusion(F_phys, F_res, confidence)   # confidence-guided blend

        return self.post_norm(fused) + x                  # global residual
