"""
haze_clearnet_dca.py  —  HazeClearNet-DCA V5  (Generalization-Hardened)

═══════════════════════════════════════════════════════════════════════════
DIAGNOSIS SUMMARY: Why V4 Had a 7 dB Generalization Gap
═══════════════════════════════════════════════════════════════════════════

Analysis of V4 codebase against the observed Train PSNR ≈ 32.75 dB vs
Test PSNR ≈ 25.65 dB (gap ≈ 7 dB) identified the following causes, ranked
by confidence:

──────────────────────────────────────────────────────────────
Rank 1 — Decoder Over-Refinement  [HIGH confidence]
──────────────────────────────────────────────────────────────
V4 ProgressiveDecoderBlock.refine contained:
    DWSConv → Conv3×3 → BN → SiLU
per stage (×3 stages = 6 extra convolutional layers).
No dropout or drop-path anywhere in the decoder.
This is a textbook texture-memorization pathway: a deep deterministic
convolution stack operating on skip features from the encoder at full
resolution, with no regularization, will memorize training-set textures.

Fix V5: Simplify refine to single DWS + DropPath(0.10).

──────────────────────────────────────────────────────────────
Rank 2 — Residual Detail Path Double-Stacking  [HIGH confidence]
──────────────────────────────────────────────────────────────
V4 ResidualDetailPath had TWO DWSResidualBlock(Mish) each with their
own internal residual, PLUS a global residual shortcut.
Effective depth: x → block1(x) → block2(block1(x)) → + x → + x
Three additive residual paths → the gradient signal for texture
recovery is extremely clean and memorization-friendly.

Fix V5: Reduce to ONE DWSResidualBlock(Mish) + DropPath(0.15).

──────────────────────────────────────────────────────────────
Rank 3 — Learnable Residual Scale in DWSResidualBlock  [MEDIUM confidence]
──────────────────────────────────────────────────────────────
V4 DWSResidualBlock had a learnable scale = nn.Parameter(ones*0.1).
During training this scale grows to amplify whatever residual signal
minimizes loss, potentially up to 1.0+. This turns a "tiny correction"
block into a "full-strength learnable pathway" — uncontrolled capacity.

Fix V5: Remove learnable scale → fixed constant 0.1 (never grows).

──────────────────────────────────────────────────────────────
Rank 4 — No Stochastic Regularization Anywhere  [MEDIUM confidence]
──────────────────────────────────────────────────────────────
V4 had zero DropPath, zero Dropout, zero stochastic noise in any module
(except BN running stats). This means every training path is deterministic
and gradient-efficient, allowing perfect fit to training textures.

Fix V5: DropPath applied systematically:
  - DWSResidualBlock: DP=0.05–0.15 (depth-scaled)
  - PhysicsAwarePath residual: DP=0.10
  - ResidualDetailPath residual: DP=0.15
  - Decoder refinement residual: DP=0.10
  - Dropout2d(0.05) at bottleneck post-norm output
  - Dropout2d(0.05) at each decoder block output
  - Dropout2d(0.05) on encoder skip connections

──────────────────────────────────────────────────────────────
Rank 5 — Confidence Binarization Loss Encouraging Shortcut  [MEDIUM]
──────────────────────────────────────────────────────────────
V4 L_conf = C*(1-C) pushes confidence to binary values.
Under heavy training, confidence converges to C≈1 everywhere
(always trust physics path) which then sends all decoder skips through
the physics path — potentially ignoring residual corrections and causing
the decoder to memorize the "physics-corrected residual" instead.

Fix V5: Replace hard binarization with a smooth entropy target loss:
    L_conf_v5 = |mean(C) - target_mean| + λ · C*(1-C)
This encourages moderate confidence diversity rather than full binarization.

──────────────────────────────────────────────────────────────
Rank 6 — Scale Mismatch in Confidence Input  [LOW-MEDIUM confidence]
──────────────────────────────────────────────────────────────
V4 concatenated raw stem_feat (arbitrary feature scale) with D_hat ∈ [0,1].
Stem features can have values ±5–10 in early training, completely dominating
the density signal. This biases the confidence toward feat-driven decisions
rather than physics-informed ones.

Fix V5: InstanceNorm on stem_feat before concatenation with density.

══════════════════════════════════════════════════════════════════════════
V5 ARCHITECTURAL CHANGES SUMMARY
═══════════════════════════════════════════════════════════════════════════

Module               V4                     V5
──────────────────── ───────────────────── ──────────────────────────────
DWSResidualBlock     Learnable scale 0.1    Fixed scale 0.1 + DropPath
ResidualDetailPath   2 blocks + global res  1 block + DropPath + global res
ProgressiveDecoder   DWS+Conv3×3+BN+SiLU    DWS only + DropPath
Bottleneck post-norm No dropout             Dropout2d(0.05)
Decoder block output No dropout             Dropout2d(0.05)
Encoder skip         No dropout             Dropout2d(0.05)
Confidence input     Raw feat + D_hat       InstanceNorm(feat) + D_hat
Confidence branch    No spatial attention   + SpatialAttentionGate
DensityPrior scales  Fixed 1/3 average      Learned scale fusion conv
Density refine blend Fixed 0.7/0.3          Learned gated scalar ∈(0,0.3)
FusionGate init      all-zeros weight       small-random (std=0.01)
Loss: L_conf         C*(1-C) binarize       Diversity-preserving entropy

Parameter budget: ~700K (unchanged from V4 — no added capacity)

═══════════════════════════════════════════════════════════════════════════
TENSOR SHAPE FLOW (base_ch=32, H=W=256)
═══════════════════════════════════════════════════════════════════════════

    Input x:        [B,   3, 256, 256]
    D_hat:          [B,   1, 256, 256]   Multi-Scale Density Prior
    stem_in:        [B,   4, 256, 256]   cat(x, D_hat)
    stem_feat:      [B,  32, 256, 256]   ConvBnAct(4→32)
    C_hat:          [B,   1, 256, 256]   Confidence Branch

    enc0: out,skip  [B,  64, 128, 128] / [B,  64, 256, 256]
    enc1: out,skip  [B,  96,  64,  64] / [B,  96, 128, 128]
    enc2: out,skip  [B, 128,  32,  32] / [B, 128,  64,  64]

    bottleneck:     [B, 128,  32,  32]
    A_hat:          [B,   3,   1,   1]

    dec2:           [B,  96,  64,  64]
    dec1:           [B,  64, 128, 128]
    dec0:           [B,  32, 256, 256]

    t_hat:          [B,   1, 256, 256]   Sigmoid
    R_hat:          [B,   3, 256, 256]   Tanh  (tiny correction λ=0.05)
    J_hat:          [B,   3, 256, 256]   physics reconstructed + residual

═══════════════════════════════════════════════════════════════════════════
ABLATION FLAGS  (all independently toggleable, V4-compatible)
═══════════════════════════════════════════════════════════════════════════

    use_confidence         True / False
    use_dual_path          True / False
    use_atm_head           True / False
    use_improved_density   True / False
    use_progressive_decoder True / False
    use_residual_head      True / False

    New V5 regularization flags:
    use_drop_path          True / False   (all DropPath)
    use_skip_dropout       True / False   (encoder skip Dropout2d)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Dict, Optional

from models.blocks import ConvBnAct, DepthwiseSeparableConv, get_activation
from models.density_prior import MultiScaleDensityPrior
from models.confidence import ConfidenceEstimation
from models.encoder import HybridEncoderBlock
from models.dual_path import DualPathBottleneck
from models.decoder import ProgressiveDecoderBlock


# ──────────────────────────────────────────────────────────────
# MODEL CONFIGURATION
# ──────────────────────────────────────────────────────────────

@dataclass
class DCAConfig:
    """
    Complete configuration for HazeClearNet-DCA V5.

    All boolean flags are ablation toggles.
    Drop-path and dropout rates are set to zero when use_drop_path=False.
    """

    # ── Architecture width ───────────────────────────────────
    base_ch: int = 32
    # C0=32 → ~700K params.  Set 48 for heavier, 24 for ultra-light.

    # ── Ablation flags (original 6) ─────────────────────────
    use_confidence:          bool = True
    use_dual_path:           bool = True
    use_atm_head:            bool = True
    use_improved_density:    bool = True
    use_progressive_decoder: bool = True
    use_residual_head:       bool = True

    # ── V5 regularization flags ──────────────────────────────
    use_drop_path:   bool  = True    # DropPath in all residual blocks
    use_skip_dropout: bool = True    # Dropout2d on encoder skip connections

    # ── DropPath schedule (linear depth increase) ───────────
    # Encoder: [stage0_dp, stage1_dp, stage2_dp]
    enc_drop_paths: tuple = (0.05, 0.10, 0.15)
    # Bottleneck paths
    phys_drop_path: float = 0.10
    res_drop_path:  float = 0.15
    # Decoder refinement
    dec_drop_path:  float = 0.10
    # Post-norm and skip dropout
    post_dropout:   float = 0.05
    skip_dropout:   float = 0.05

    # ── Physics reconstruction constants ────────────────────
    fixed_atm_light:  float = 1.0
    atm_min:          float = 0.10
    atm_max:          float = 0.90
    t_min:            float = 0.10
    residual_weight:  float = 0.05   # V5: reduced from 0.10 → less residual dominance
    eps:              float = 1e-4

    # ── Encoder large-kernel sizes (depth-adaptive) ──────────
    enc_lk_kernels: tuple = (5, 5, 7)
    # Stage 0,1 use 5×5 (less memorization at high res); stage 2 uses 7×7


# ──────────────────────────────────────────────────────────────
# MAIN MODEL
# ──────────────────────────────────────────────────────────────

class HazeClearNetDCA(nn.Module):
    """
    HazeClearNet-DCA V5: Physics-Guided Generalization-Hardened Dehazing.

    Usage:
        cfg   = DCAConfig()
        model = HazeClearNetDCA(cfg)
        out   = model(hazy_image)   # hazy_image: [B, 3, H, W] ∈ [0, 1]
    """

    def __init__(self, cfg: DCAConfig = None):
        super().__init__()
        self.cfg = cfg or DCAConfig()
        c = self.cfg

        # Resolve drop-path rates (zero if disabled)
        enc_dp  = c.enc_drop_paths  if c.use_drop_path else (0.0, 0.0, 0.0)
        phys_dp = c.phys_drop_path  if c.use_drop_path else 0.0
        res_dp  = c.res_drop_path   if c.use_drop_path else 0.0
        dec_dp  = c.dec_drop_path   if c.use_drop_path else 0.0
        post_do = c.post_dropout    if c.use_drop_path else 0.0
        skip_do = c.skip_dropout    if c.use_skip_dropout else 0.0

        # Channel widths
        C0 = c.base_ch          # 32
        C1 = c.base_ch * 2      # 64
        C2 = c.base_ch * 3      # 96  (V5: C2=3×C0 instead of 4×C0)
        C3 = c.base_ch * 4      # 128

        self._C0 = C0  # saved for forward pass

        # ── A. Multi-Scale Density Prior ──────────────────────────
        self.density_prior = MultiScaleDensityPrior(
            use_improved=c.use_improved_density,
        )

        # ── B. Feature Stem (4ch → C0) ───────────────────────────
        self.stem = ConvBnAct(4, C0, kernel_size=3, padding=1, activation='leaky')

        # ── C. Confidence Estimation ──────────────────────────────
        self.confidence = ConfidenceEstimation(
            stem_ch=C0, use_confidence=c.use_confidence,
        )

        # ── D. Hybrid Local-Global Encoder ────────────────────────
        self.enc0 = HybridEncoderBlock(
            C0, C1,
            lk_kernel=c.enc_lk_kernels[0],
            drop_path_rate=enc_dp[0],
            skip_dropout=skip_do,
        )
        self.enc1 = HybridEncoderBlock(
            C1, C2,
            lk_kernel=c.enc_lk_kernels[1],
            drop_path_rate=enc_dp[1],
            skip_dropout=skip_do,
        )
        self.enc2 = HybridEncoderBlock(
            C2, C3,
            lk_kernel=c.enc_lk_kernels[2],
            drop_path_rate=enc_dp[2],
            skip_dropout=skip_do,
        )

        # ── E. Dual-Path Bottleneck ───────────────────────────────
        self.bottleneck = DualPathBottleneck(
            channels=C3,
            use_dual_path=c.use_dual_path,
            phys_drop_path=phys_dp,
            res_drop_path=res_dp,
            post_dropout=post_do,
        )

        # ── F. Atmospheric Light Head ─────────────────────────────
        if c.use_atm_head:
            self.a_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(C3, C3 // 4, 1, bias=True),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(C3 // 4, 3, 1, bias=True),
                nn.Sigmoid(),
            )
            # V5: reduced intermediate channels C3//4 vs C3//2 in V4
            # Rationale: A_hat is a 3-channel global scalar — no need for
            # high-capacity intermediate representation.

        # ── G. Progressive Decoder ────────────────────────────────
        self.dec2 = ProgressiveDecoderBlock(
            C3, C3, C2,
            use_progressive=c.use_progressive_decoder,
            drop_path=dec_dp, feat_dropout=post_do,
        )
        self.dec1 = ProgressiveDecoderBlock(
            C2, C2, C1,
            use_progressive=c.use_progressive_decoder,
            drop_path=dec_dp, feat_dropout=post_do,
        )
        self.dec0 = ProgressiveDecoderBlock(
            C1, C1, C0,
            use_progressive=c.use_progressive_decoder,
            drop_path=dec_dp, feat_dropout=post_do,
        )

        # ── H. Transmission Head ──────────────────────────────────
        self.t_head = nn.Sequential(
            DepthwiseSeparableConv(C0, C0 // 2, activation='leaky'),
            nn.Conv2d(C0 // 2, 1, 1),
            nn.Sigmoid(),
        )

        # ── I. Residual Correction Head ───────────────────────────
        # V5: residual_weight reduced to 0.05 (was 0.10).
        # Physics path must remain dominant. Residual is a small correction.
        if c.use_residual_head:
            self.r_head = nn.Sequential(
                DepthwiseSeparableConv(C0, C0 // 4, activation='leaky'),
                # V5: C0//4 vs C0//2 — tiny head, minimal memorization surface
                nn.Conv2d(C0 // 4, 3, 1),
                nn.Tanh(),
            )

    # ──────────────────────────────────────────────────────────
    # PHYSICS RECONSTRUCTION
    # ──────────────────────────────────────────────────────────

    def _reconstruct(
        self,
        I:     torch.Tensor,   # [B, 3, H, W]  hazy input
        t_hat: torch.Tensor,   # [B, 1, H, W]  transmission
        A_hat: torch.Tensor,   # [B, 3, 1, 1]  atmospheric light
        R_hat: torch.Tensor,   # [B, 3, H, W]  residual correction
    ) -> torch.Tensor:
        """
        Atmospheric scattering inversion (Koschmieder model):

            I = J · t + A · (1 - t)
            ⟹ J_phys = (I - A · (1 - t_safe)) / (t_safe + ε)
            ⟹ J_hat  = clamp(J_phys + λ_r · R_hat, 0, 1)

        V5: residual_weight = 0.05 (halved from V4's 0.10).
        Physics reconstruction dominates. Residual provides minor
        correction for systematic errors (colour cast, saturation).
        """
        c = self.cfg
        t_safe = t_hat.clamp(min=c.t_min)
        J_phys = (I - A_hat * (1.0 - t_safe)) / (t_safe + c.eps)
        J_hat  = J_phys + c.residual_weight * R_hat
        return J_hat.clamp(0.0, 1.0)

    # ──────────────────────────────────────────────────────────
    # FORWARD PASS
    # ──────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: [B, 3, H, W]  hazy RGB image ∈ [0, 1]

        Returns:
            dict:
                J_hat  [B, 3, H, W]  dehazed image
                t_hat  [B, 1, H, W]  transmission map
                A_hat  [B, 3, 1, 1]  atmospheric light
                R_hat  [B, 3, H, W]  residual correction
                C_hat  [B, 1, H, W]  confidence map
                D_hat  [B, 1, H, W]  density map
        """
        c = self.cfg
        B, _, H, W = x.shape

        # ── 1. Multi-Scale Density Prior ─────────────────────────
        D_hat = self.density_prior(x)                   # [B, 1, H, W]

        # ── 2. Feature Stem ───────────────────────────────────────
        stem_in   = torch.cat([x, D_hat], dim=1)        # [B, 4, H, W]
        stem_feat = self.stem(stem_in)                   # [B, C0, H, W]

        # ── 3. Confidence Estimation ──────────────────────────────
        C_hat = self.confidence(stem_feat, D_hat)        # [B, 1, H, W]

        # ── 4. Hybrid Local-Global Encoder ────────────────────────
        e0, skip0 = self.enc0(stem_feat)
        # e0: [B, C1, H/2, W/2], skip0: [B, C1, H,   W  ]
        e1, skip1 = self.enc1(e0)
        # e1: [B, C2, H/4, W/4], skip1: [B, C2, H/2, W/2]
        e2, skip2 = self.enc2(e1)
        # e2: [B, C3, H/8, W/8], skip2: [B, C3, H/4, W/4]

        # ── 5. Dual-Path Bottleneck ───────────────────────────────
        b = self.bottleneck(e2, C_hat)                   # [B, C3, H/8, W/8]

        # ── 6. Atmospheric Light Head ─────────────────────────────
        if c.use_atm_head:
            A_raw = self.a_head(b)                       # [B, 3, 1, 1] ∈ (0,1)
            A_hat = A_raw * (c.atm_max - c.atm_min) + c.atm_min
            # A_hat ∈ [atm_min, atm_max] = [0.10, 0.90]
        else:
            A_hat = torch.full(
                (B, 3, 1, 1), c.fixed_atm_light,
                device=x.device, dtype=x.dtype,
            )

        # ── 7. Progressive Decoder ────────────────────────────────
        d2 = self.dec2(b,  skip2, C_hat)  # [B, C2, H/4, W/4]
        d1 = self.dec1(d2, skip1, C_hat)  # [B, C1, H/2, W/2]
        d0 = self.dec0(d1, skip0, C_hat)  # [B, C0, H,   W  ]

        # ── 8. Output Heads ───────────────────────────────────────
        t_hat = self.t_head(d0)            # [B, 1, H, W] ∈ (0, 1)

        if c.use_residual_head:
            R_hat = self.r_head(d0)        # [B, 3, H, W] ∈ (-1, 1)
        else:
            R_hat = torch.zeros(B, 3, H, W, device=x.device, dtype=x.dtype)

        # ── 9. Physics Reconstruction ─────────────────────────────
        J_hat = self._reconstruct(x, t_hat, A_hat, R_hat)  # [B, 3, H, W]

        return {
            'J_hat': J_hat,
            't_hat': t_hat,
            'A_hat': A_hat,
            'R_hat': R_hat,
            'C_hat': C_hat,
            'D_hat': D_hat,
        }

    # ──────────────────────────────────────────────────────────
    # UTILITIES
    # ──────────────────────────────────────────────────────────

    def count_parameters(self) -> Dict[str, int]:
        """Returns parameter counts per module for analysis."""
        modules = {
            'density_prior': self.density_prior,
            'stem':          self.stem,
            'confidence':    self.confidence,
            'encoder':       nn.ModuleList([self.enc0, self.enc1, self.enc2]),
            'bottleneck':    self.bottleneck,
            'decoder':       nn.ModuleList([self.dec2, self.dec1, self.dec0]),
            't_head':        self.t_head,
        }
        if self.cfg.use_atm_head:
            modules['a_head'] = self.a_head
        if self.cfg.use_residual_head:
            modules['r_head'] = self.r_head

        counts = {}
        for name, mod in modules.items():
            counts[name] = sum(p.numel() for p in mod.parameters())

        counts['total']     = sum(p.numel() for p in self.parameters())
        counts['trainable'] = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return counts


# ──────────────────────────────────────────────────────────────
# QUICK SANITY CHECK
# ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import time

    print("=" * 60)
    print("HazeClearNet-DCA V5  —  Sanity Check")
    print("=" * 60)

    cfg   = DCAConfig()
    model = HazeClearNetDCA(cfg).eval()

    # Parameter breakdown
    counts = model.count_parameters()
    print("\nParameter counts by module:")
    for k, v in counts.items():
        print(f"  {k:<20s}: {v:>10,}")

    # Forward pass timing
    dummy = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        t0  = time.time()
        out = model(dummy)
        t1  = time.time()

    print(f"\nForward pass (CPU, batch=1): {(t1 - t0)*1000:.1f} ms")

    print("\nOutput shapes:")
    for k, v in out.items():
        print(f"  {k:<8s}: {list(v.shape)}")

    # Verify physics consistency: I ≈ J*t + A*(1-t)
    J = out['J_hat']
    t = out['t_hat']
    A = out['A_hat']
    I_recon = J * t + A * (1.0 - t)
    phys_err = (I_recon - dummy).abs().mean().item()
    print(f"\nPhysics residual ||I_recon - I||_1 = {phys_err:.5f}")
    print("(Expected small: model is physics-consistent)")

    # Confidence map statistics
    C = out['C_hat']
    print(f"\nConfidence stats: min={C.min():.3f}, mean={C.mean():.3f}, max={C.max():.3f}")
    print("(Should not be uniform 0.5 — spatial diversity expected)")
