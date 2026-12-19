"""
losses.py  —  HazeClearNet-DCA V5  (Generalization-Hardened Losses)

═══════════════════════════════════════════════════════════════════════
CHANGE LOG vs V4
═══════════════════════════════════════════════════════════════════════

1.  ConfidenceRegularisationLoss V5:
    V4 used L_conf = mean(C · (1-C)) — pure Bernoulli variance penalty.
    Problem: under heavy training with w_conf=0.01, the model converges
    to C≈1 everywhere (always trust physics), collapsing spatial diversity.
    Once C≈1, the gate G≈1 and F_res is ignored → decoder memorizes
    physics-corrected residual without constraint.

    V5 uses a DIVERSITY-PRESERVING confidence loss:
        L_conf = |mean(C) - μ_target| + λ_var · mean(C·(1-C))
    where μ_target=0.5 (desired mean confidence).
    - The mean term encourages C to stay near 0.5 on average (50/50 blend).
    - The variance term still encourages local commitment (binarization).
    - Together: locally binary decisions but globally balanced routing.

2.  ConsistencyRegularizationLoss (NEW in V5):
    Applies consistency between spatially-augmented views of the
    same bottleneck prediction. Specifically:
        L_consist = ||t_hat_flipped - flip(t_hat_orig)||_1
    Enforces that the transmission map is consistent under horizontal
    flip. This is a simple, effective domain-robustness constraint.
    Transmission maps should not differ significantly when the image
    is mirrored (no physical reason for flip-asymmetry).

3.  Loss weight rebalancing:
    w_perc reduced 0.05 → 0.03 (perceptual loss encourages training-set
    feature matching; reducing it decreases overfitting to VGG features).
    w_conf increased 0.01 → 0.05 (diversity-preserving loss needs higher
    weight to influence routing behavior meaningfully).
    w_consist = 0.05 (new; consistency regularization, gently applied).
    w_tv unchanged at 0.001.

4.  Curriculum scheduling support:
    Added get_curriculum_weights(epoch) method that returns a dict of
    loss weights appropriate for the current training epoch.
    This replaces the V4 comment-based curriculum with actual code.
    Curriculum:
      Epochs 1–15:  char + ssim  (stable initialization)
      Epochs 16–30: + edge + atm (structure and physics)
      Epochs 31+:   + perc + conf + tv + consist (full loss)

5.  Transmission smoothness: TV loss now operates on the normalized
    gradient (||∇t||₁ / (||∇t||₁ + ε)) to be scale-invariant.
    Dense haze regions have near-zero transmission gradients which
    inflate raw TV; normalization makes the loss more uniform.

═══════════════════════════════════════════════════════════════════════
RECOMMENDED DEFAULT WEIGHTS (V5)
═══════════════════════════════════════════════════════════════════════

    w_char    = 1.00   primary pixel reconstruction
    w_ssim    = 0.50   structural similarity
    w_perc    = 0.03   perceptual (reduced from 0.05)
    w_edge    = 0.10   edge gradient domain
    w_conf    = 0.05   diversity-preserving confidence (up from 0.01)
    w_atm     = 0.10   atmospheric physics consistency
    w_tv      = 0.001  transmission smoothness
    w_consist = 0.05   flip consistency (new V5)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

try:
    from torchvision import models as tv_models
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False


# ──────────────────────────────────────────────────────────────
# CHARBONNIER LOSS
# ──────────────────────────────────────────────────────────────

class CharbonnierLoss(nn.Module):
    """
    Charbonnier (ε-L1 / pseudo-Huber) loss.

    L_char(x, y) = mean( √( ||x - y||² + ε² ) )

    Smooth gradient at zero. Robust to outlier pixels (dense haze).
    """

    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.mean(torch.sqrt(diff * diff + self.eps ** 2))


# ──────────────────────────────────────────────────────────────
# SSIM LOSS
# ──────────────────────────────────────────────────────────────

class SSIMLoss(nn.Module):
    """
    SSIM-based structural loss: L_ssim = 1 - SSIM(pred, gt).

    Differentiable via convolutional Gaussian windows (window_size=11).
    """

    def __init__(self, window_size: int = 11, channel: int = 3):
        super().__init__()
        self.window_size = window_size
        self.channel     = channel
        self.register_buffer('window', self._create_window(window_size, channel))

    @staticmethod
    def _gaussian(size: int, sigma: float = 1.5) -> torch.Tensor:
        coords = torch.arange(size, dtype=torch.float32) - size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        return g / g.sum()

    def _create_window(self, size: int, channel: int) -> torch.Tensor:
        g1d = self._gaussian(size).unsqueeze(1)
        g2d = g1d @ g1d.t()
        win = g2d.unsqueeze(0).unsqueeze(0)
        return win.expand(channel, 1, size, size).contiguous()

    def _ssim(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        win    = self.window.to(img1.device)
        pad    = self.window_size // 2
        ch     = img1.size(1)
        C1, C2 = 0.01 ** 2, 0.03 ** 2

        mu1    = F.conv2d(img1, win, padding=pad, groups=ch)
        mu2    = F.conv2d(img2, win, padding=pad, groups=ch)
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu12   = mu1 * mu2
        s1     = F.conv2d(img1 * img1, win, padding=pad, groups=ch) - mu1_sq
        s2     = F.conv2d(img2 * img2, win, padding=pad, groups=ch) - mu2_sq
        s12    = F.conv2d(img1 * img2, win, padding=pad, groups=ch) - mu12

        ssim_map = (
            (2 * mu12 + C1) * (2 * s12 + C2) /
            ((mu1_sq + mu2_sq + C1) * (s1 + s2 + C2))
        )
        return ssim_map.mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - self._ssim(pred, target)


# ──────────────────────────────────────────────────────────────
# VGG PERCEPTUAL LOSS
# ──────────────────────────────────────────────────────────────

class VGGPerceptualLoss(nn.Module):
    """
    Feature-space perceptual loss using frozen VGG16.

    Extracts relu2_2 (layer 8) and relu3_3 (layer 15) features.
    These layers capture fine textures and mid-level semantic structure
    respectively.

    V5: weight reduced to 0.03 in the total loss to prevent over-fitting
    to VGG-specific features that may not generalize across datasets.
    """

    def __init__(self, feature_layers=(8, 15)):
        super().__init__()
        if not TORCHVISION_AVAILABLE:
            raise ImportError("torchvision is required for VGGPerceptualLoss")

        vgg_full = tv_models.vgg16(weights=tv_models.VGG16_Weights.DEFAULT).features
        cutoff   = max(feature_layers) + 1
        vgg      = vgg_full[:cutoff].eval()

        for p in vgg.parameters():
            p.requires_grad = False

        self.vgg    = vgg
        self.layers = feature_layers

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.register_buffer('std',  torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))

    def _extract(self, x: torch.Tensor) -> list:
        x = (x - self.mean) / self.std
        feats = []
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            if i in self.layers:
                feats.append(x)
        return feats

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p_feats = self._extract(pred)
        t_feats = self._extract(target)
        return sum(F.l1_loss(p, t) for p, t in zip(p_feats, t_feats)) / len(self.layers)


# ──────────────────────────────────────────────────────────────
# EDGE-AWARE GRADIENT LOSS
# ──────────────────────────────────────────────────────────────

class EdgeAwareLoss(nn.Module):
    """
    Gradient-domain edge loss using fixed Sobel filters.

    L_edge = mean( ||∇_x(pred) - ∇_x(gt)||₁ + ||∇_y(pred) - ∇_y(gt)||₁ )
    """

    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]],
                           dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        ky = torch.tensor([[-1.,-2.,-1.],[0.,0.,0.],[1.,2.,1.]],
                           dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.register_buffer('sobel_x', kx)
        self.register_buffer('sobel_y', ky)

    def _gradient(self, img: torch.Tensor):
        B, C, H, W = img.shape
        gx_list, gy_list = [], []
        kx = self.sobel_x.to(img.device)
        ky = self.sobel_y.to(img.device)
        for c in range(C):
            ch = img[:, c:c+1]
            gx_list.append(F.conv2d(ch, kx, padding=1))
            gy_list.append(F.conv2d(ch, ky, padding=1))
        return torch.cat(gx_list, dim=1), torch.cat(gy_list, dim=1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        gx_p, gy_p = self._gradient(pred)
        gx_t, gy_t = self._gradient(target)
        return F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t)


# ──────────────────────────────────────────────────────────────
# CONFIDENCE REGULARISATION LOSS  (V5 — diversity-preserving)
# ──────────────────────────────────────────────────────────────

class ConfidenceRegularisationLoss(nn.Module):
    """
    Diversity-Preserving Confidence Regularization  (V5).

    V4 formulation: L = mean(C · (1-C))
    Problem: encourages full binarization → C→1 everywhere → no routing.

    V5 formulation:
        L_conf = |mean(C) - μ_target| + λ_var · mean(C · (1-C))

    Interpretation:
      - First term: keeps average confidence near μ_target=0.5, ensuring
        the network uses BOTH physics and residual paths.
      - Second term: retains local commitment pressure (binary decisions
        within each spatial region).
      - Together: each pixel commits, but globally the routing is balanced.

    Args:
        target_mean: target for mean confidence (0.5 = balanced routing)
        var_weight:  weight on the variance (binarization) term
    """

    def __init__(self, target_mean: float = 0.5, var_weight: float = 0.5):
        super().__init__()
        self.target_mean = target_mean
        self.var_weight  = var_weight

    def forward(self, C_hat: torch.Tensor) -> torch.Tensor:
        mean_term  = torch.abs(C_hat.mean() - self.target_mean)
        var_term   = torch.mean(C_hat * (1.0 - C_hat))
        return mean_term + self.var_weight * var_term


# ──────────────────────────────────────────────────────────────
# ATMOSPHERIC CONSISTENCY LOSS
# ──────────────────────────────────────────────────────────────

class AtmosphericConsistencyLoss(nn.Module):
    """
    Physics model self-consistency:
        L_atm = || I - J_hat·t_hat - A_hat·(1-t_hat) ||₁

    Constrains (J_hat, t_hat, A_hat) to jointly satisfy the
    atmospheric scattering model.
    """

    def forward(
        self,
        I:     torch.Tensor,   # [B, 3, H, W]
        J_hat: torch.Tensor,   # [B, 3, H, W]
        t_hat: torch.Tensor,   # [B, 1, H, W]
        A_hat: torch.Tensor,   # [B, 3, 1, 1]
    ) -> torch.Tensor:
        I_recon = J_hat * t_hat + A_hat * (1.0 - t_hat)
        return F.l1_loss(I_recon, I)


# ──────────────────────────────────────────────────────────────
# TRANSMISSION SMOOTHNESS LOSS  (Total Variation)
# ──────────────────────────────────────────────────────────────

class TransmissionSmoothnessLoss(nn.Module):
    """
    Total Variation on transmission map.

    V5: scale-normalized TV:
        tv_x = |∂t/∂x| / (|∂t/∂x| + ε)
    Prevents the loss from being dominated by sharp edges in dense-haze
    regions where raw gradients are near-zero.
    """

    def __init__(self, eps: float = 1e-4):
        super().__init__()
        self.eps = eps

    def forward(self, t_hat: torch.Tensor) -> torch.Tensor:
        tv_x = torch.abs(t_hat[:, :, :, 1:] - t_hat[:, :, :, :-1])
        tv_y = torch.abs(t_hat[:, :, 1:, :] - t_hat[:, :, :-1, :])
        # Normalize each gradient to be scale-invariant
        tv_x = tv_x / (tv_x + self.eps)
        tv_y = tv_y / (tv_y + self.eps)
        return tv_x.mean() + tv_y.mean()


# ──────────────────────────────────────────────────────────────
# CONSISTENCY REGULARIZATION LOSS  (NEW in V5)
# ──────────────────────────────────────────────────────────────

class ConsistencyLoss(nn.Module):
    """
    Flip Consistency Regularization  (V5 — new).

    Enforces that the transmission map is consistent under horizontal flip:
        L_consist = || t_hat(x) - flip( t_hat(flip(x)) ) ||₁

    Physical motivation: horizontal mirroring does not change haze density.
    A robust dehazing model should predict the same transmission for a
    scene and its mirror image (up to mirroring).

    This regularizer discourages the model from using spatially
    asymmetric features (e.g., training-set context biases) to estimate
    transmission.

    Usage:
        Called inside the training loop:
            hazy_flip = torch.flip(hazy, dims=[3])
            out_flip  = model(hazy_flip)
            l_consist = consist_loss(out['t_hat'], out_flip['t_hat'])

    Note: This loss requires a second forward pass. A forward pass can be
    avoided by caching with torch.no_grad if gradient is not needed.
    The loss is applied with a small weight (w_consist=0.05) and does not
    need to be differentiable through both paths.
    """

    def forward(
        self,
        t_orig: torch.Tensor,    # [B, 1, H, W]  t_hat for original image
        t_flip: torch.Tensor,    # [B, 1, H, W]  t_hat for horizontally flipped image
    ) -> torch.Tensor:
        # Flip t_flip back to match original orientation
        t_flip_unflipped = torch.flip(t_flip, dims=[3])   # [B, 1, H, W]
        return F.l1_loss(t_orig, t_flip_unflipped)


# ──────────────────────────────────────────────────────────────
# MASTER LOSS MODULE
# ──────────────────────────────────────────────────────────────

class HazeClearDCALoss(nn.Module):
    """
    Combined training loss for HazeClearNet-DCA V5.

    L_total = w_char  · L_char
            + w_ssim  · L_ssim
            + w_perc  · L_perc
            + w_edge  · L_edge
            + w_conf  · L_conf
            + w_atm   · L_atm
            + w_tv    · L_tv
            + w_consist · L_consist   (V5 new)

    Curriculum scheduling via get_curriculum_weights(epoch).

    V5 default weights:
        w_char    = 1.00
        w_ssim    = 0.50
        w_perc    = 0.03  (reduced: prevents VGG feature overfitting)
        w_edge    = 0.10
        w_conf    = 0.05  (increased: diversity-preserving now needs weight)
        w_atm     = 0.10
        w_tv      = 0.001
        w_consist = 0.05  (new: flip consistency regularization)
    """

    # Curriculum stages (epoch boundaries)
    STAGE_1_END = 15    # char + ssim only
    STAGE_2_END = 30    # + edge + atm
    # stage 3 = 31+: full loss

    def __init__(
        self,
        w_char:    float = 1.00,
        w_ssim:    float = 0.50,
        w_perc:    float = 0.03,
        w_edge:    float = 0.10,
        w_conf:    float = 0.05,
        w_atm:     float = 0.10,
        w_tv:      float = 0.001,
        w_consist: float = 0.05,
        use_perceptual: bool = True,
        use_curriculum: bool = True,
    ):
        super().__init__()
        # Store base weights
        self.base_weights = dict(
            char=w_char, ssim=w_ssim, perc=w_perc, edge=w_edge,
            conf=w_conf, atm=w_atm,  tv=w_tv,     consist=w_consist,
        )
        self.use_curriculum = use_curriculum

        self.char_loss    = CharbonnierLoss()
        self.ssim_loss    = SSIMLoss()
        self.edge_loss    = EdgeAwareLoss()
        self.conf_loss    = ConfidenceRegularisationLoss(target_mean=0.5, var_weight=0.5)
        self.atm_loss     = AtmosphericConsistencyLoss()
        self.tv_loss      = TransmissionSmoothnessLoss()
        self.consist_loss = ConsistencyLoss()

        if use_perceptual and TORCHVISION_AVAILABLE:
            self.perc_loss = VGGPerceptualLoss()
        else:
            self.perc_loss = None

    def get_curriculum_weights(self, epoch: int) -> Dict[str, float]:
        """
        Returns loss weights for the current epoch based on curriculum schedule.

        Curriculum (V5):
            Epochs 1–15:  char + ssim  (warm-up: pixel and structural supervision)
            Epochs 16–30: + edge + atm  (physics and structure enforcement)
            Epochs 31+:   full loss  (all components active)

        Args:
            epoch: current epoch (1-indexed)

        Returns:
            dict of effective loss weights for this epoch
        """
        w = dict(self.base_weights)  # copy base

        if not self.use_curriculum:
            return w

        if epoch <= self.STAGE_1_END:
            # Stage 1: pixel + structural only
            w['perc']    = 0.0
            w['edge']    = 0.0
            w['conf']    = 0.0
            w['atm']     = 0.0
            w['tv']      = 0.0
            w['consist'] = 0.0

        elif epoch <= self.STAGE_2_END:
            # Stage 2: add edge + physics
            w['perc']    = 0.0
            w['conf']    = 0.0
            w['consist'] = 0.0

        # Stage 3 (epoch > STAGE_2_END): all components at base weights

        return w

    def forward(
        self,
        outputs:    Dict[str, torch.Tensor],
        gt_clear:   torch.Tensor,
        hazy:       torch.Tensor,
        epoch:      int = 999,
        outputs_flip: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            outputs:      dict from model.forward()
            gt_clear:     [B, 3, H, W]  ground-truth clean image
            hazy:         [B, 3, H, W]  hazy input (for atm consistency)
            epoch:        current training epoch (for curriculum weights)
            outputs_flip: model outputs for horizontally-flipped input
                          (optional; required for L_consist)

        Returns:
            dict with individual loss terms and 'total'.
        """
        w = self.get_curriculum_weights(epoch)

        J_hat = outputs['J_hat']
        t_hat = outputs['t_hat']
        A_hat = outputs['A_hat']
        C_hat = outputs['C_hat']

        losses = {}
        zero   = torch.zeros(1, device=J_hat.device)

        # ── Reconstruction ──────────────────────────────────────
        losses['l_char'] = self.char_loss(J_hat, gt_clear)
        losses['l_ssim'] = self.ssim_loss(J_hat, gt_clear)
        losses['l_edge'] = self.edge_loss(J_hat, gt_clear) if w['edge'] > 0 else zero

        # ── Perceptual (optional) ────────────────────────────────
        if self.perc_loss is not None and w['perc'] > 0:
            losses['l_perc'] = self.perc_loss(J_hat, gt_clear)
        else:
            losses['l_perc'] = zero

        # ── Confidence diversity ──────────────────────────────────
        losses['l_conf'] = self.conf_loss(C_hat) if w['conf'] > 0 else zero

        # ── Physics consistency ───────────────────────────────────
        losses['l_atm'] = self.atm_loss(hazy, J_hat, t_hat, A_hat) if w['atm'] > 0 else zero

        # ── Transmission smoothness ───────────────────────────────
        losses['l_tv'] = self.tv_loss(t_hat) if w['tv'] > 0 else zero

        # ── Flip consistency (V5 new) ─────────────────────────────
        if outputs_flip is not None and w['consist'] > 0:
            losses['l_consist'] = self.consist_loss(t_hat, outputs_flip['t_hat'])
        else:
            losses['l_consist'] = zero

        # ── Weighted total ────────────────────────────────────────
        losses['total'] = (
            w['char']    * losses['l_char']
          + w['ssim']    * losses['l_ssim']
          + w['edge']    * losses['l_edge']
          + w['perc']    * losses['l_perc']
          + w['conf']    * losses['l_conf']
          + w['atm']     * losses['l_atm']
          + w['tv']      * losses['l_tv']
          + w['consist'] * losses['l_consist']
        )

        return losses
