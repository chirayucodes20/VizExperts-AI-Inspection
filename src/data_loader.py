
import os
import json
import cv2
import numpy as np
from PIL import Image

# Project dataset path
DATASET_PATH = "dataset/main"

# File paths
real_path = os.path.join(DATASET_PATH, "BG_00.png")
cad_path = os.path.join(DATASET_PATH, "FG_00.png")
mask_path = os.path.join(DATASET_PATH, "Mask_00_00.bmp")
json_path = os.path.join(DATASET_PATH, "0000.json")


# STEP 1: Check files
print("\n========== FILE CHECK ==========")

files = [real_path, cad_path, mask_path, json_path]

for file in files:
    print(file, "EXISTS" if os.path.exists(file) else "NOT FOUND")


# STEP 2: Load images
print("\n========== IMAGE INSPECTION ==========")

real_img = cv2.imread(real_path, cv2.IMREAD_UNCHANGED)
cad_img = cv2.imread(cad_path, cv2.IMREAD_UNCHANGED)
mask_img = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

images = {
    "Real Image": real_img,
    "CAD Image": cad_img,
    "Mask Image": mask_img
}

for name, img in images.items():

    if img is None:
        print(name, ": FAILED TO LOAD")
        continue

    print("\n", name)
    print("Shape:", img.shape)
    print("Data type:", img.dtype)
    print("Minimum pixel:", img.min())
    print("Maximum pixel:", img.max())


# STEP 3: Inspect mask values
print("\n========== MASK INSPECTION ==========")

if mask_img is not None:

    print("Mask dimensions:", mask_img.shape)

    if len(mask_img.shape) == 3:
        mask_channel = mask_img[:, :, 2]
    else:
        mask_channel = mask_img

    values, counts = np.unique(
        mask_channel,
        return_counts=True
    )

    print("Unique pixel values:", len(values))

    print("\nPixel Value | Pixel Count")

    for value, count in zip(values, counts):
        print(f"{value:11} | {count}")


# STEP 4: Inspect JSON
print("\n========== JSON INSPECTION ==========")

with open(json_path, "r") as file:
    data = json.load(file)

print("JSON data type:", type(data))

if isinstance(data, dict):
    print("JSON keys:", list(data.keys()))

elif isinstance(data, list):
    print("Total JSON entries:", len(data))

print("\nJSON CONTENT PREVIEW:")
print(json.dumps(data, indent=4)[:5000])

print("\n========== INSPECTION COMPLETED ==========")
