
import cv2
import json
import numpy as np
import os

MASK_PATH = "dataset/main/Mask_00_00.bmp"
CAD_PATH = "dataset/main/FG_00.png"
JSON_PATH = "dataset/main/0000.json"

OUTPUT_DIR = "outputs/diagnostics"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load files
mask = cv2.imread(MASK_PATH, cv2.IMREAD_UNCHANGED)
cad = cv2.imread(CAD_PATH, cv2.IMREAD_UNCHANGED)

with open(JSON_PATH, "r") as file:
    data = json.load(file)

components = data["Mask_00_00.bmp"]

mask_channel = mask[:, :, 2]

# Components we want to investigate
selected_ids = [1, 3, 4, 5, 6, 11, 16, 28]

# Convert CAD to BGR
canvas = cad[:, :, :3].copy()

print("\n========== REGION VISUALIZATION ==========")

for component in components:

    stencil = component["StencilValue"]
    name = component["Name"]

    if stencil not in selected_ids:
        continue

    binary_mask = (
        mask_channel == stencil
    ).astype(np.uint8)

    if np.count_nonzero(binary_mask) == 0:
        continue

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary_mask,
            connectivity=8
        )
    )

    # Get connected region information
    regions = stats[1:]

    # Sort by area, largest first
    regions = sorted(
        regions,
        key=lambda r: r[cv2.CC_STAT_AREA],
        reverse=True
    )

    print(f"\n{name} | ID: {stencil}")
    print("Total regions:", len(regions))

    # Draw only the 10 largest regions
    for i, region in enumerate(regions[:10]):

        x = region[cv2.CC_STAT_LEFT]
        y = region[cv2.CC_STAT_TOP]

        w = region[cv2.CC_STAT_WIDTH]
        h = region[cv2.CC_STAT_HEIGHT]

        area = region[cv2.CC_STAT_AREA]

        # Distinguish largest region
        color = (0, 255, 0) if i == 0 else (0, 165, 255)

        cv2.rectangle(
            canvas,
            (x, y),
            (x + w, y + h),
            color,
            5
        )

        print(
            f"Region {i+1}: Area={area}, "
            f"X={x}, Y={y}, W={w}, H={h}"
        )

    # Save individual binary masks
    cv2.imwrite(
        f"{OUTPUT_DIR}/component_{stencil}.png",
        binary_mask * 255
    )


# Resize canvas for easier viewing
scale = 0.35

small_canvas = cv2.resize(
    canvas,
    None,
    fx=scale,
    fy=scale,
    interpolation=cv2.INTER_AREA
)

# Save diagnostic image
cv2.imwrite(
    f"{OUTPUT_DIR}/selected_regions.png",
    small_canvas
)

print("\nVisualization saved successfully!")
print("Folder:", OUTPUT_DIR)
print("Main image: selected_regions.png")
