import os

# =========================================================
# FIX OPENMP ISSUES
# =========================================================

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import csv
import time
import cv2
import torch
import numpy as np

cv2.setNumThreads(0)

from tqdm import tqdm
from PIL import Image
from torchvision import transforms

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity,
    mean_squared_error
)

from models.haze_clearnet_dca import (
    HazeClearNetDCA,
    DCAConfig
)

# =========================================================
# PATHS
# =========================================================

HAZY_PATH = r"C:\Users\hathi\Downloads\HazeClearNet_Project-20260528T110935Z-3-001\HazeClearNet_Project\datasets\dataset\test\hazy"

GT_PATH = r"C:\Users\hathi\Downloads\HazeClearNet_Project-20260528T110935Z-3-001\HazeClearNet_Project\datasets\dataset\test\GT"

CHECKPOINT_PATH = "checkpoint_epoch_96.pth"

OUTPUT_DIR = "test_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================
# DEVICE
# =========================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 50)
print("Using Device :", DEVICE)
print("=" * 50)

# =========================================================
# MODEL
# =========================================================

cfg = DCAConfig(
    base_ch=32,
    use_confidence=True,
    use_dual_path=True,
    use_atm_head=True,
    use_improved_density=True,
    use_progressive_decoder=True,
    use_residual_head=True,
)

model = HazeClearNetDCA(cfg).to(DEVICE)

# =========================================================
# LOAD CHECKPOINT
# =========================================================

print("Loading checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.eval()

print("Model loaded successfully!")

# =========================================================
# IMAGE TRANSFORM
# =========================================================

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

# =========================================================
# IMAGE LIST
# =========================================================

image_list = sorted(os.listdir(HAZY_PATH))

print(f"\nTotal Test Images : {len(image_list)}")

# =========================================================
# METRIC VARIABLES
# =========================================================

total_psnr = 0.0
total_ssim = 0.0
total_mse = 0.0

total_time = 0.0

valid_images = 0

# =========================================================
# CSV FILE
# =========================================================

csv_file = open(
    "test_metrics.csv",
    "w",
    newline=""
)

csv_writer = csv.writer(csv_file)

csv_writer.writerow([
    "Image",
    "PSNR",
    "SSIM",
    "MSE",
    "Inference_Time"
])

# =========================================================
# TEST LOOP
# =========================================================

print("\nStarting Evaluation...\n")

with torch.no_grad():

    for idx, img_name in enumerate(tqdm(image_list)):

        try:

            hazy_path = os.path.join(
                HAZY_PATH,
                img_name
            )

            gt_path = os.path.join(
                GT_PATH,
                img_name
            )

            if not os.path.exists(gt_path):
                print(f"GT Missing : {img_name}")
                continue

            # -----------------------------------------
            # Load Hazy Image
            # -----------------------------------------

            hazy_img = Image.open(
                hazy_path
            ).convert("RGB")

            hazy_tensor = transform(
                hazy_img
            ).unsqueeze(0).to(DEVICE)

            # -----------------------------------------
            # Inference
            # -----------------------------------------

            start_time = time.time()

            output = model(hazy_tensor)

            inference_time = (
                time.time() - start_time
            )

            total_time += inference_time

            if isinstance(output, dict):
                pred = output["J_hat"]
            else:
                pred = output

            # -----------------------------------------
            # Tensor -> Image
            # -----------------------------------------

            pred_img = pred.squeeze(0).cpu().numpy()

            pred_img = np.transpose(
                pred_img,
                (1, 2, 0)
            )

            pred_img = np.clip(
                pred_img,
                0,
                1
            )

            pred_uint8 = (
                pred_img * 255
            ).astype(np.uint8)

            # -----------------------------------------
            # Save Output
            # -----------------------------------------

            save_path = os.path.join(
                OUTPUT_DIR,
                img_name
            )

            cv2.imwrite(
                save_path,
                cv2.cvtColor(
                    pred_uint8,
                    cv2.COLOR_RGB2BGR
                )
            )

            # -----------------------------------------
            # Load GT
            # -----------------------------------------

            gt_img = Image.open(
                gt_path
            ).convert("RGB")

            gt_img = gt_img.resize(
                (256, 256)
            )

            gt_img = (
                np.array(gt_img)
                .astype(np.float32)
                / 255.0
            )

            # -----------------------------------------
            # Metrics
            # -----------------------------------------

            psnr = peak_signal_noise_ratio(
                gt_img,
                pred_img,
                data_range=1.0
            )

            ssim = structural_similarity(
                gt_img,
                pred_img,
                channel_axis=2,
                data_range=1.0
            )

            mse = mean_squared_error(
                gt_img,
                pred_img
            )

            total_psnr += psnr
            total_ssim += ssim
            total_mse += mse

            valid_images += 1

            csv_writer.writerow([
                img_name,
                round(psnr, 4),
                round(ssim, 6),
                round(mse, 8),
                round(inference_time, 6)
            ])

            if idx % 50 == 0:

                print(
                    f"\nProcessed {idx}/{len(image_list)} "
                    f"| PSNR={psnr:.2f} "
                    f"| SSIM={ssim:.4f}"
                )

        except Exception as e:

            print(
                f"\nError processing {img_name}"
            )

            print(e)

            continue

# =========================================================
# CLOSE CSV
# =========================================================

csv_file.close()

# =========================================================
# FINAL RESULTS
# =========================================================

if valid_images > 0:

    avg_psnr = total_psnr / valid_images
    avg_ssim = total_ssim / valid_images
    avg_mse = total_mse / valid_images

    avg_time = total_time / valid_images

    fps = 1.0 / avg_time

else:

    avg_psnr = 0
    avg_ssim = 0
    avg_mse = 0
    avg_time = 0
    fps = 0

# =========================================================
# FINAL REPORT
# =========================================================

print("\n")

print("=" * 50)
print("TEST PERFORMANCE REPORT")
print("=" * 50)

print(f"Images Tested : {valid_images}")

print(f"PSNR          : {avg_psnr:.2f} dB")
print(f"SSIM          : {avg_ssim:.4f}")
print(f"MSE           : {avg_mse:.8f}")

print("-" * 50)

print(f"Avg Time      : {avg_time:.4f} sec")
print(f"FPS           : {fps:.2f}")

print("-" * 50)

print(f"Output Folder : {OUTPUT_DIR}")
print("Metrics CSV   : test_metrics.csv")

print("=" * 50)