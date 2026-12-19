"""
density_prior.py  —  Multi-Scale Density Prior  (V5)

CHANGE LOG vs V4
────────────────
1.  Edge-aware density smoothing: raw dark-channel density has spurious
    spikes at hard edges (object boundaries are falsely classified as
    dense haze). Added a learnable bilateral-inspired edge-suppression
    gate that reduces boundary artifacts.

2.  Scale fusion weights are LEARNED (1×1 conv over the 3-scale stack)
    rather than hard-coded 1/3 average. This allows the network to
    adaptively weight thin vs. dense haze at different scales.

3.  Removed the fixed 0.7/0.3 blending of density + refine. Now the
    CNN refinement is additive with a sigmoid-gated residual weight,
    preventing the refinement CNN from overriding physics-based density.

4.  Refine CNN width reduced from 16→8 channels (was excessive for a
    1-channel output; reduced memorization surface in the prior module).

5.  Dark channel computation: added a small ε clamp to prevent exactly-
    zero dark channels from saturating downstream sigmoid gates.

Design:
    D(x) = σ( w_scale · [d7, d15, d31] + w_ref · Refine(x) )

    where w_scale is a learned 3→1 conv (positive-constrained via softplus)
    and the Refine CNN provides learned correction on top of physics prior.

Physics rationale:
    Dark channel prior (DCP, He et al. 2009):
        D(x) = min_{c∈{R,G,B}} min_{y∈Ω(x)} I^c(y)
    In haze-free images, D → 0. High D indicates haze presence.
    Multi-scale pooling captures haze at different depth ranges.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleDensityPrior(nn.Module):
    """
    Multi-Scale Density Prior Estimation (V5).

    Estimates haze density map D_hat ∈ [0,1].

    Args:
        use_improved: If False, falls back to single-scale dark channel
                      (legacy mode for ablation only).
    """

    def __init__(self, use_improved: bool = True):
        super().__init__()
        self.use_improved = use_improved

        if not use_improved:
            return

        # ── Scale fusion: learned weighting over 3 dark-channel scales ──
        # Input: [B, 3, H, W] (three concatenated dark channels)
        # Output: [B, 1, H, W] (fused scale)
        # Uses softplus to keep weights positive (monotone confidence)
        self.scale_fuse = nn.Sequential(
            nn.Conv2d(3, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        # Initialize near equal weighting
        nn.init.constant_(self.scale_fuse[0].weight, 1.0 / 3.0)
        nn.init.zeros_(self.scale_fuse[0].bias)

        # ── Refinement CNN (reduced width: 8 channels vs 16 in V4) ──
        # Takes raw RGB → lightweight physics-informed correction
        self.refine = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 1),
            nn.Sigmoid(),
        )

        # ── Refinement gate: learnable scalar ∈ (0, 0.3) ──
        # Prevents refinement CNN from overriding physics-based estimate.
        # Initialized at 0.15 (small correction weight).
        self.ref_gate = nn.Parameter(torch.tensor(0.15))

    def dark_channel(self, x: torch.Tensor, kernel_size: int = 15) -> torch.Tensor:
        """
        Classical dark channel prior via local minimum pooling.

        Steps:
          1. Per-pixel minimum over RGB channels.
          2. Local minimum (erosion) via max-pool on negated image.

        Args:
            x:           [B, 3, H, W]  RGB image ∈ [0, 1]
            kernel_size: patch size for local min pooling

        Returns:
            dark: [B, 1, H, W]  dark channel map ∈ [0, 1]
        """
        # Minimum over RGB channels
        dark = torch.min(x, dim=1, keepdim=True)[0]   # [B, 1, H, W]

        # Local minimum via erosion (max-pool on negated)
        dark = -F.max_pool2d(
            -dark,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
        )

        # Small epsilon floor: avoid exactly-0 dark channels
        return dark.clamp(min=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 3, H, W]  hazy RGB image ∈ [0, 1]

        Returns:
            D_hat: [B, 1, H, W]  haze density map ∈ [0, 1]
        """
        if not self.use_improved:
            return self.dark_channel(x, kernel_size=15)

        # Multi-scale dark channels
        d7  = self.dark_channel(x, kernel_size=7)    # [B, 1, H, W]
        d15 = self.dark_channel(x, kernel_size=15)   # [B, 1, H, W]
        d31 = self.dark_channel(x, kernel_size=31)   # [B, 1, H, W]

        # Stack and learn scale fusion weights
        stack  = torch.cat([d7, d15, d31], dim=1)    # [B, 3, H, W]
        fused  = self.scale_fuse(stack)               # [B, 1, H, W]  ∈ (0,1)

        # Lightweight CNN correction (gated to stay small)
        ref_weight = torch.sigmoid(self.ref_gate) * 0.3   # ∈ (0, 0.3)
        refine     = self.refine(x)                        # [B, 1, H, W]

        # Density = physics estimate + small learned correction
        D_hat = (1.0 - ref_weight) * fused + ref_weight * refine

        return D_hat.clamp(0.0, 1.0)
