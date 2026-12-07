
import cv2
import json
import numpy as np

MASK_PATH = "dataset/main/Mask_00_00.bmp"
JSON_PATH = "dataset/main/0000.json"

# Load mask
mask = cv2.imread(MASK_PATH, cv2.IMREAD_UNCHANGED)

# Extract red channel
mask_channel = mask[:, :, 2]

# Load JSON
with open(JSON_PATH, "r") as file:
    data = json.load(file)

components = data["Mask_00_00.bmp"]

print("\n========== CONNECTED COMPONENT ANALYSIS ==========")

for component in components:

    name = component["Name"]
    stencil = component["StencilValue"]

    binary_mask = (
        mask_channel == stencil
    ).astype(np.uint8)

    pixel_count = np.count_nonzero(binary_mask)

    if pixel_count == 0:
        print(f"\n{name}: NO MASK PIXELS")
        continue

    # Connected component analysis
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary_mask,
            connectivity=8
        )
    )

    # Exclude background (index 0)
    regions = stats[1:]

    # Sort regions by area, largest first
    regions = sorted(
        regions,
        key=lambda region: region[cv2.CC_STAT_AREA],
        reverse=True
    )

    print(f"\nComponent: {name}")
    print(f"Stencil ID: {stencil}")
    print(f"Total pixels: {pixel_count}")
    print(f"Separate regions: {count - 1}")

    print("Largest regions:")

    for region in regions[:5]:

        x = region[cv2.CC_STAT_LEFT]
        y = region[cv2.CC_STAT_TOP]

        w = region[cv2.CC_STAT_WIDTH]
        h = region[cv2.CC_STAT_HEIGHT]

        area = region[cv2.CC_STAT_AREA]

        print(
            f"  Area: {area:7} | "
            f"X: {x:4} | Y: {y:4} | "
            f"W: {w:4} | H: {h:4}"
        )

print("\n========== ANALYSIS COMPLETED ==========")
