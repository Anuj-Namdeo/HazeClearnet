import os
import torch
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

from models.haze_clearnet import HazeClearNet


# =====================================================
# DEVICE
# =====================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("\nUsing Device:", DEVICE)


# =====================================================
# PROJECT DIRECTORY
# =====================================================

PROJECT_DIR = "/content/drive/MyDrive/DehazeFormer-main/HazeClearNet_Project"


# =====================================================
# MODEL PATH
# =====================================================

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "checkpoint_epoch_44.pth"
)

print("\nUsing Model:")
print(MODEL_PATH)


# =====================================================
# TEST IMAGE DIRECTORY
# =====================================================

TEST_IMAGE_DIR = (
    "/content/drive/MyDrive/"
    "DehazeFormer-main/"
    "datasets/"
    "Reside6k/"
    "RESIDE-6K/"
    "test/"
    "test/"
    "hazy"
)

print("\nUsing Test Directory:")
print(TEST_IMAGE_DIR)


# =====================================================
# OUTPUT DIRECTORY
# =====================================================

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "all_outputs"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =====================================================
# LOAD MODEL
# =====================================================

model = HazeClearNet().to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)


# =====================================================
# HANDLE CHECKPOINT TYPES
# =====================================================

if isinstance(checkpoint, dict):

    if "state_dict" in checkpoint:

        model.load_state_dict(
            checkpoint["state_dict"]
        )

    elif "model_state_dict" in checkpoint:

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

    else:

        model.load_state_dict(checkpoint)

else:

    model.load_state_dict(checkpoint)


model.eval()

print("\nModel Loaded Successfully")


# =====================================================
# IMAGE TRANSFORM
# =====================================================

transform = transforms.Compose([

    transforms.Resize((256, 256)),

    transforms.ToTensor()

])


# =====================================================
# GET ALL TEST IMAGES
# =====================================================

image_extensions = (".jpg", ".jpeg", ".png")

image_files = [

    f for f in os.listdir(TEST_IMAGE_DIR)

    if f.lower().endswith(image_extensions)
]

print(f"\nTotal Test Images Found: {len(image_files)}")


# =====================================================
# PROCESS ALL IMAGES
# =====================================================

for idx, image_name in enumerate(image_files):

    print(f"\nProcessing Image {idx+1}: {image_name}")

    IMAGE_PATH = os.path.join(
        TEST_IMAGE_DIR,
        image_name
    )

    # -------------------------------------------------
    # LOAD IMAGE
    # -------------------------------------------------

    input_image = Image.open(
        IMAGE_PATH
    ).convert("RGB")


    tensor = transform(
        input_image
    ).unsqueeze(0).to(DEVICE)


    # -------------------------------------------------
    # INFERENCE
    # -------------------------------------------------

    with torch.no_grad():

        output = model(tensor)

        if isinstance(output, dict):

            if "J_hat" in output:

                pred = output["J_hat"][0].cpu()

            else:

                first_key = list(output.keys())[0]

                pred = output[first_key][0].cpu()

        else:

            pred = output[0].cpu()


    # -------------------------------------------------
    # CLAMP RGB RANGE
    # -------------------------------------------------

    pred = torch.clamp(pred, 0, 1)


    # -------------------------------------------------
    # CONVERT OUTPUT IMAGE
    # -------------------------------------------------

    output_image = transforms.ToPILImage()(pred)


    # -------------------------------------------------
    # SAVE OUTPUT
    # -------------------------------------------------

    output_path = os.path.join(
        OUTPUT_DIR,
        f"dehazed_{image_name}"
    )

    output_image.save(output_path)

    print("Saved:", output_path)


    # -------------------------------------------------
    # CREATE SINGLE COMPARISON FRAME
    # -------------------------------------------------

    input_resized = input_image.resize(
        output_image.size
    )

    combined_width = (
        input_resized.width +
        output_image.width
    )

    combined_height = max(
        input_resized.height,
        output_image.height
    )

    combined_image = Image.new(
        "RGB",
        (combined_width, combined_height)
    )

    # LEFT = INPUT
    combined_image.paste(
        input_resized,
        (0, 0)
    )

    # RIGHT = OUTPUT
    combined_image.paste(
        output_image,
        (input_resized.width, 0)
    )


    # -------------------------------------------------
    # DISPLAY RESULT
    # -------------------------------------------------

    plt.figure(figsize=(18, 8))

    plt.imshow(combined_image)

    plt.title(
        f"Image {idx+1}  |  LEFT = INPUT  |  RIGHT = OUTPUT",
        fontsize=16,
        fontweight="bold"
    )

    plt.axis("off")

    plt.show()