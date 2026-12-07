
import cv2
import json
import numpy as np

# File paths
mask_path = "dataset/main/Mask_00_00.bmp"
json_path = "dataset/main/0000.json"

# Load mask
mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

# Load JSON
with open(json_path, "r") as file:
    data = json.load(file)

# Extract component information
components = data["Mask_00_00.bmp"]

print("\n========== MASK CHANNEL AUDIT ==========")

# OpenCV reads color images in BGR order
channel_names = ["BLUE", "GREEN", "RED"]

for index, channel_name in enumerate(channel_names):

    channel = mask[:, :, index]

    unique_values, counts = np.unique(
        channel,
        return_counts=True
    )

    pixel_map = dict(zip(unique_values, counts))

    print(f"\n{channel_name} CHANNEL")
    print("Unique values:", len(unique_values))
    print("Minimum:", channel.min())
    print("Maximum:", channel.max())

    matched = 0
    missing = []

    for component in components:

        stencil = component["StencilValue"]

        if stencil in pixel_map:
            matched += 1
        else:
            missing.append(
                (component["Name"], stencil)
            )

    print("JSON components with pixels:", matched)
    print("JSON components without pixels:", len(missing))

    if missing:
        print("\nMissing stencil values:")

        for name, value in missing:
            print(f"  {value}: {name}")


# Inspect actual RGB pixel combinations
print("\n========== PIXEL COLOR INSPECTION ==========")

sample_points = [
    (100, 100),
    (1500, 2000),
    (2000, 2000)
]

for y, x in sample_points:

    print(
        f"Pixel at ({x}, {y}):",
        mask[y, x]
    )

print("\n========== AUDIT COMPLETED ==========")
