"""
train.py  —  HazeClearNet-DCA V5  Training Script

Changes from V4:
  1. Passes `epoch` to loss_fn.forward() for curriculum scheduling.
  2. Performs optional second forward pass for flip consistency loss
     (controlled by USE_CONSISTENCY flag).
  3. AdamW weight decay increased 1e-4 → 2e-4 for additional L2 reg.
  4. Gradient clipping kept at max_norm=1.0 (correct in V4).
  5. CosineAnnealingLR with warmup (linear for first 5 epochs).
  6. Checkpoint saves include config for reproducibility.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.reside_loader import RESIDEDataset

# MODEL
from models.haze_clearnet_dca import HazeClearNetDCA, DCAConfig

# LOSS
from models.losses import HazeClearDCALoss

from utils.metrics import calculate_psnr, calculate_ssim
from utils.checkpoint import save_checkpoint


# ─────────────────────────────────────────────────────────────
# DATASET PATHS
# ─────────────────────────────────────────────────────────────

HAZY_PATH  = r"C:\Users\ANUJ\Desktop\Image dehazing\HazeClearNet_Project\NH-HAZE\train\hazy"
CLEAR_PATH = r"C:\Users\ANUJ\Desktop\Image dehazing\HazeClearNet_Project\NH-HAZE\train\clear"


# ─────────────────────────────────────────────────────────────
# HYPERPARAMETERS
# ─────────────────────────────────────────────────────────────

BATCH_SIZE         = 4
EPOCHS             = 100
LR                 = 1e-4
WEIGHT_DECAY       = 2e-4    # V5: increased from 1e-4
IMAGE_SIZE         = 256
WARMUP_EPOCHS      = 5
USE_CONSISTENCY    = True    # V5: flip consistency regularization
DEVICE             = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using Device: {DEVICE}")


# ─────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────

dataset = RESIDEDataset(
    hazy_dir=HAZY_PATH,
    clear_dir=CLEAR_PATH,
    image_size=IMAGE_SIZE,
)
print(f"Total Images Found: {len(dataset)}")

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True,
)


# ─────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────

cfg = DCAConfig(
    base_ch=32,
    use_confidence=True,
    use_dual_path=True,
    use_atm_head=True,
    use_improved_density=True,
    use_progressive_decoder=True,
    use_residual_head=True,
    # V5 regularization
    use_drop_path=True,
    use_skip_dropout=True,
    residual_weight=0.05,   # halved from V4
)

model = HazeClearNetDCA(cfg).to(DEVICE)

# Print parameter counts
counts = model.count_parameters()
print("\nParameter counts:")
for k, v in counts.items():
    print(f"  {k:<20s}: {v:>10,}")


# ─────────────────────────────────────────────────────────────
# LOSS
# ─────────────────────────────────────────────────────────────

loss_fn = HazeClearDCALoss(
    w_char=1.00,
    w_ssim=0.50,
    w_perc=0.03,      # V5: reduced from 0.05
    w_edge=0.10,
    w_conf=0.05,      # V5: increased from 0.01
    w_atm=0.10,
    w_tv=0.001,
    w_consist=0.05,   # V5: new
    use_perceptual=True,
    use_curriculum=True,
).to(DEVICE)


# ─────────────────────────────────────────────────────────────
# OPTIMIZER & SCHEDULER
# ─────────────────────────────────────────────────────────────

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
)

# Cosine annealing after linear warmup
def lr_lambda(epoch: int) -> float:
    """Linear warmup for first WARMUP_EPOCHS, then cosine decay."""
    if epoch < WARMUP_EPOCHS:
        return float(epoch + 1) / float(WARMUP_EPOCHS)
    progress = (epoch - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)
    return 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.14159)).item())

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────────────────────
# TRAIN LOOP
# ─────────────────────────────────────────────────────────────

for epoch in range(EPOCHS):
    model.train()

    epoch_loss = 0.0
    epoch_psnr = 0.0
    epoch_ssim = 0.0

    loop = tqdm(loader)

    for hazy, clear in loop:
        hazy  = hazy.to(DEVICE)
        clear = clear.to(DEVICE)

        optimizer.zero_grad()

        # ── Primary forward pass ─────────────────────────────
        outputs = model(hazy)
        pred    = outputs['J_hat']

        # ── Flip consistency forward pass (V5) ───────────────
        outputs_flip = None
        if USE_CONSISTENCY:
            hazy_flip    = torch.flip(hazy, dims=[3])
            with torch.no_grad():
                outputs_flip = model(hazy_flip)
            # Only t_hat is needed for consistency loss
            # (detached — no gradient through the flipped pass)

        # ── Loss ─────────────────────────────────────────────
        losses = loss_fn(
            outputs=outputs,
            gt_clear=clear,
            hazy=hazy,
            epoch=epoch + 1,          # 1-indexed
            outputs_flip=outputs_flip,
        )
        loss = losses['total']

        # ── Backprop ──────────────────────────────────────────
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # ── Metrics ───────────────────────────────────────────
        with torch.no_grad():
            psnr = calculate_psnr(pred.detach(), clear)
            ssim = calculate_ssim(pred.detach(), clear)

        epoch_loss += loss.item()
        epoch_psnr += psnr
        epoch_ssim += ssim

        # Curriculum stage indicator for progress bar
        stage = (
            "warm" if (epoch + 1) <= 15 else
            "mid"  if (epoch + 1) <= 30 else
            "full"
        )

        loop.set_description(f"Epoch [{epoch+1}/{EPOCHS}] [{stage}]")
        loop.set_postfix(
            loss=f"{loss.item():.4f}",
            psnr=f"{psnr:.2f}",
            ssim=f"{ssim:.4f}",
            conf=f"{outputs['C_hat'].mean().item():.3f}",  # monitor conf diversity
        )

    scheduler.step()

    # ── Epoch summary ─────────────────────────────────────────
    avg_loss = epoch_loss / len(loader)
    avg_psnr = epoch_psnr / len(loader)
    avg_ssim = epoch_ssim / len(loader)

    print("\n" + "=" * 45)
    print(f"Epoch {epoch+1:3d}/{EPOCHS}")
    print(f"  Loss    : {avg_loss:.4f}")
    print(f"  PSNR    : {avg_psnr:.2f} dB")
    print(f"  SSIM    : {avg_ssim:.4f}")
    print(f"  LR      : {scheduler.get_last_lr()[0]:.6f}")
    print(f"  Conf μ  : {outputs['C_hat'].mean().item():.3f}  (target 0.5)")
    print("=" * 45 + "\n")

    # ── Checkpoint ────────────────────────────────────────────
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=epoch,
        path=f"checkpoint_epoch_{epoch+1}.pth",
    )


# ─────────────────────────────────────────────────────────────
# FINAL SAVE
# ─────────────────────────────────────────────────────────────

torch.save(
    {'model_state': model.state_dict(), 'cfg': cfg},
    "haze_clearnet_dca_v5_final.pth",
)

print("Training Complete — HazeClearNet-DCA V5")
