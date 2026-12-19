"""
encoder.py  —  Hybrid Local-Global Encoder  (V5)

CHANGE LOG vs V4
────────────────
1.  DropPath added to DWSResidualBlock inside the local branch.
    Drop rates increase with encoder depth (linear schedule):
      Stage 0: dp=0.05, Stage 1: dp=0.10, Stage 2: dp=0.15
    This matches the ConvNeXt progressive drop-path schedule.

2.  Large-kernel branch: kernel size REDUCED from 7 to 5 at stages 0-1,
    kept at 7 only at stage 2 (deepest).  Rationale: at high resolution
    (H, W=256,128) a 7×7 kernel has a very wide effective receptive field
    that can pick up dataset-specific spatial patterns.  Reducing to 5
    at early stages cuts memorization surface while preserving medium-range
    context for haze structure.

3.  Additive fusion (local + lk + cc) is kept — this was correct in V4.
    Added a dropout layer after fuse_norm (p=0.05) for additional
    feature-level regularization at the skip connection output.

4.  Stage-specific configuration: HybridEncoderBlock now accepts
    `drop_path_rate` and `lk_kernel` per-stage, passed from the main model.

5.  Downsampling path: unchanged (stride-2 DWS is efficient and correct).

Architecture rationale (unchanged from V4):
    Branch 1 (DWS Residual): local texture / fine edge detail
    Branch 2 (Large Kernel): medium-range haze topology
    Branch 3 (Channel Context): global channel importance recalibration
    Fusion: additive → 1×1 norm projection

Shape flow (base_ch=32, H=256):
    HybridEncoderBlock(32→64):  skip [B,64,256,256], out [B,64,128,128]
    HybridEncoderBlock(64→96):  skip [B,96,128,128], out [B,96, 64, 64]
    HybridEncoderBlock(96→128): skip [B,128,64, 64], out [B,128,32, 32]
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from models.blocks import (
    ConvBnAct,
    DepthwiseSeparableConv,
    DWSResidualBlock,
    LargeKernelBranch,
    ChannelContextBlock,
    get_activation,
)


class HybridEncoderBlock(nn.Module):
    """
    One stage of the Hybrid Local-Global Encoder.

    Args:
        in_ch:          Input channels.
        out_ch:         Output channels.
        lk_kernel:      Large-kernel size (5 for early stages, 7 for deep).
        drop_path_rate: DropPath probability for DWSResidualBlock.
        skip_dropout:   Spatial dropout applied to the skip connection
                        (p=0.05). Adds mild regularization to skip features.
    """

    def __init__(
        self,
        in_ch:          int,
        out_ch:         int,
        lk_kernel:      int   = 7,
        drop_path_rate: float = 0.0,
        skip_dropout:   float = 0.05,
    ):
        super().__init__()

        # ── Stage 0: Channel projection ──────────────────────────
        self.proj = DepthwiseSeparableConv(in_ch, out_ch, activation='silu')

        # ── Branch 1: Local features (DWS Residual + DropPath) ───
        self.local_branch = DWSResidualBlock(
            out_ch, activation='silu', drop_path=drop_path_rate,
        )

        # ── Branch 2: Large-kernel context ───────────────────────
        self.lk_branch = LargeKernelBranch(
            out_ch, kernel_size=lk_kernel, activation='silu',
        )

        # ── Branch 3: Channel context (SE-lite) ──────────────────
        self.cc_branch = ChannelContextBlock(out_ch, reduction=4)

        # ── Fusion normalization ──────────────────────────────────
        self.fuse_norm = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            get_activation('silu'),
        )

        # ── Skip dropout (mild feature-level regularization) ─────
        self.skip_drop = nn.Dropout2d(p=skip_dropout) if skip_dropout > 0 else nn.Identity()

        # ── Downsampling: stride-2 DWS ────────────────────────────
        self.down = DepthwiseSeparableConv(out_ch, out_ch, stride=2, activation='silu')

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, in_ch, H, W]

        Returns:
            out:  [B, out_ch, H/2, W/2]  → next encoder stage
            skip: [B, out_ch, H,   W  ]  → decoder skip connection
        """
        # Channel projection
        p = self.proj(x)                       # [B, out_ch, H, W]

        # Three parallel branches
        f_local = self.local_branch(p)         # local residual features
        f_lk    = self.lk_branch(p)            # medium-range context
        f_cc    = self.cc_branch(p)            # channel recalibration

        # Additive fusion: each branch contributes complementary information
        hybrid = f_local + f_lk + f_cc         # [B, out_ch, H, W]

        # Normalize and form skip connection
        skip = self.fuse_norm(hybrid)          # [B, out_ch, H, W]
        skip = self.skip_drop(skip)            # mild regularization on skip

        # Downsample for next stage
        out = self.down(skip)                  # [B, out_ch, H/2, W/2]

        return out, skip
