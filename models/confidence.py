"""
confidence.py  —  Confidence Estimation Branch  (V5)

CHANGE LOG vs V4
────────────────
1.  Added feature normalization before concatenation:
    V4 concatenated raw stem_feat (arbitrary scale) with D_hat ∈ [0,1].
    This scale mismatch biased the confidence toward density-dominant
    decisions at early training epochs. Added LayerNorm-equivalent
    (instance norm per sample) on stem_feat before cat.

2.  Added spatial attention gate inside the branch:
    A simple 1-channel spatial attention (avg+max pool concat → conv →
    sigmoid) focuses the confidence estimate on regions with mixed
    physics reliability. This prevents the confidence from collapsing
    to spatially uniform values.

3.  Bias initialization: kept at zero (neutral 0.5) — correct in V4.

4.  use_confidence=False ablation path: unchanged (returns 0.5 tensor).

5.  Renamed internal sizes to clarify reduction ratio.

Core motivation (unchanged from V4):
    High confidence C→1: physics model applies well → trust physics path.
    Low confidence  C→0: residual correction should dominate.
    Pixel-wise output: spatially non-uniform confidence.

Shape flow (C0=32):
    stem_feat:  [B, 32, H, W]
    density:    [B,  1, H, W]
    z:          [B, 33, H, W]
    mid:        [B, 16, H, W]
    fine:       [B,  8, H, W]
    spatial_att:[B,  1, H, W]
    C_hat:      [B,  1, H, W]  ∈ [0, 1]
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import ConvBnAct, DepthwiseSeparableConv


# ──────────────────────────────────────────────────────────────
# SPATIAL ATTENTION MODULE  (lightweight)
# ──────────────────────────────────────────────────────────────

class SpatialAttentionGate(nn.Module):
    """
    Lightweight spatial attention: concat(AvgPool, MaxPool) over channels
    → 3×3 conv → sigmoid.

    Focuses confidence estimation on spatially informative regions.
    Prevents the confidence map from becoming spatially uniform (trivial).

    Shape: [B, C, H, W] → [B, 1, H, W]  attention weights ∈ (0, 1)
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)   # [B, 1, H, W]
        mx  = torch.max(x,  dim=1, keepdim=True)[0]
        att = torch.cat([avg, mx], dim=1)           # [B, 2, H, W]
        return self.conv(att)                        # [B, 1, H, W]


# ──────────────────────────────────────────────────────────────
# CONFIDENCE ESTIMATION
# ──────────────────────────────────────────────────────────────

class ConfidenceEstimation(nn.Module):
    """
    Spatial confidence estimator conditioned on stem features + density prior.

    V5 improvements:
      - Feature normalization before fusion (scale alignment)
      - Spatial attention gate (prevents uniform confidence collapse)
      - Width unchanged from V4 (already lean)

    Args:
        stem_ch:        Number of channels in stem features (C0).
        use_confidence: If False, returns fixed 0.5 map (ablation mode).
    """

    def __init__(self, stem_ch: int, use_confidence: bool = True):
        super().__init__()
        self.use_confidence = use_confidence

        if not use_confidence:
            return

        mid_ch  = max(stem_ch // 2, 8)
        fine_ch = max(stem_ch // 4, 4)

        # Feature normalization: aligns stem features to unit scale before cat
        self.feat_norm = nn.InstanceNorm2d(stem_ch, affine=False)

        # Fusion: (stem_ch + 1) → mid_ch
        self.fuse = ConvBnAct(
            stem_ch + 1, mid_ch,
            kernel_size=3, padding=1, activation='silu',
        )

        # Detail: lightweight DWS for spatial reasoning
        self.detail = DepthwiseSeparableConv(
            mid_ch, fine_ch,
            kernel_size=3, padding=1, activation='silu',
        )

        # Spatial attention: prevents spatially-uniform confidence
        self.spatial_att = SpatialAttentionGate()

        # Head: fine_ch → 1 channel → sigmoid
        self.head = nn.Sequential(
            nn.Conv2d(fine_ch, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.head[0].bias)  # Start at 0.5 (neutral)

    def forward(
        self,
        stem_feat: torch.Tensor,   # [B, C0, H, W]
        density:   torch.Tensor,   # [B,  1, H, W]
    ) -> torch.Tensor:
        """
        Returns:
            C_hat: [B, 1, H, W]  confidence map ∈ [0, 1]
        """
        if not self.use_confidence:
            return torch.full_like(density, 0.5)

        # Normalize stem features before concatenation (scale alignment)
        feat  = self.feat_norm(stem_feat)          # [B, C0, H, W]  zero-mean, unit-var
        z     = torch.cat([feat, density], dim=1)  # [B, C0+1, H, W]

        mid   = self.fuse(z)                       # [B, mid_ch, H, W]
        fine  = self.detail(mid)                   # [B, fine_ch, H, W]

        # Spatial attention: modulate features by mixed-reliability regions
        att   = self.spatial_att(fine)             # [B, 1, H, W]
        fine  = fine * att                         # [B, fine_ch, H, W]

        C_hat = self.head(fine)                    # [B, 1, H, W]
        return C_hat
