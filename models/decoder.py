"""
decoder.py  —  Progressive Decoder  (V5)

CHANGE LOG vs V4
────────────────
1.  MAJOR: Progressive refinement block SIMPLIFIED.
    V4 refine block: DWS → Conv3×3 → BN → SiLU
    V5 refine block: one lightweight DWS only.
    Rationale: The V4 refine block added a full 3×3 conv AFTER a DWS block
    at EVERY decoder stage. This created 6 additional Conv2d layers of
    refinement across 3 decoder stages — exactly the "decoder over-
    refinement" hypothesis. Removing the Conv3×3+BN+SiLU from each
    refinement stage cuts ~30% of decoder capacity without changing
    the structural recovery (which comes from skip fusion, not refinement).

2.  DropPath added to progressive refinement residual connection
    (drop_path=0.10). Prevents refinement from becoming a memorization path.

3.  Skip gate (GatedFeatureCalibration): unchanged — correct and lightweight.

4.  Fuse block: two DWS convolutions — correct and unchanged. This is
    the structural recovery block, which SHOULD have capacity.

5.  Added post-fuse Dropout2d(p=0.05) at the output of each decoder block.
    Provides mild regularization to decoded features before they feed
    the next stage's skip fusion.

Shape flow example (stage 2, in_ch=128, skip_ch=128, out_ch=96):
    x (upsampled):  [B, 128, 64, 64]
    skip (gated):   [B, 128, 64, 64]
    fused cat:      [B, 256, 64, 64]
    fuse output:    [B,  96, 64, 64]
    refine:         [B,  96, 64, 64]  (+ residual connection)
    out:            [B,  96, 64, 64]
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import (
    DepthwiseSeparableConv,
    GatedFeatureCalibration,
    DropPath,
)


class ProgressiveDecoderBlock(nn.Module):
    """
    Confidence-guided progressive decoder block  (V5).

    Args:
        in_ch:           Input channels (from previous decoder stage).
        skip_ch:         Skip connection channels (from encoder).
        out_ch:          Output channels.
        use_progressive: If False, no refinement block (ablation).
        drop_path:       DropPath rate on the refinement residual.
        feat_dropout:    Dropout2d on the block output.
    """

    def __init__(
        self,
        in_ch:           int,
        skip_ch:         int,
        out_ch:          int,
        use_progressive: bool  = True,
        drop_path:       float = 0.10,
        feat_dropout:    float = 0.05,
    ):
        super().__init__()
        self.use_progressive = use_progressive

        # ── Gated skip connection ─────────────────────────────────
        self.skip_gate = GatedFeatureCalibration(skip_ch)

        # ── Structural fusion (two DWS blocks: coarse → fine) ────
        self.fuse = nn.Sequential(
            DepthwiseSeparableConv(in_ch + skip_ch, out_ch, activation='silu'),
            DepthwiseSeparableConv(out_ch,          out_ch, activation='silu'),
        )

        # ── Progressive refinement (V5: single DWS + DropPath) ───
        # V4 had DWS + Conv3×3 + BN + SiLU — removed the Conv3×3 block
        if use_progressive:
            self.refine    = DepthwiseSeparableConv(out_ch, out_ch, activation='silu')
            self.drop_path = DropPath(drop_path)

        # ── Output dropout ────────────────────────────────────────
        self.out_drop = nn.Dropout2d(p=feat_dropout) if feat_dropout > 0 else nn.Identity()

    def forward(
        self,
        x:          torch.Tensor,   # [B, in_ch,   H',  W']
        skip:       torch.Tensor,   # [B, skip_ch, H'', W'']  (next-stage resolution)
        confidence: torch.Tensor,   # [B, 1,       H,   W  ]  (full resolution)
    ) -> torch.Tensor:
        # Upsample to skip resolution
        x = F.interpolate(
            x, size=skip.shape[2:],
            mode='bilinear', align_corners=False,
        )  # [B, in_ch, H'', W'']

        # Gate skip features by confidence map
        gated_skip = self.skip_gate(skip, confidence)  # [B, skip_ch, H'', W'']

        # Fuse upsampled + gated skip
        fused = self.fuse(
            torch.cat([x, gated_skip], dim=1)
        )  # [B, out_ch, H'', W'']

        # Progressive refinement with residual
        if self.use_progressive:
            fused = fused + self.drop_path(self.refine(fused))

        return self.out_drop(fused)
