
import cv2
import numpy as np
import os

OUTPUT = "outputs/diagnostics"

# Load real photograph
real = cv2.imread("dataset/main/BG_00.png")

# Load aligned stencil mask
aligned_mask = cv2.imread(
    f"{OUTPUT}/aligned_stencil_mask.png",
    cv2.IMREAD_GRAYSCALE
)

if real is None or aligned_mask is None:
    raise FileNotFoundError("Required images not found!")

# Five front washers and five corresponding hex nuts
selected_ids = [6, 7, 8, 9, 10, 22, 23, 24, 25, 26]

# Different colors for visualization
colors = [
    (0, 255, 0),
    (255, 0, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (0, 165, 255),
    (128, 0, 255),
    (255, 128, 0),
    (128, 255, 0)
]

overlay = real.copy()

print("\n========== FRONT COMPONENT OVERLAY ==========")

for stencil, color in zip(selected_ids, colors):

    # Extract individual component
    binary = (
        aligned_mask == stencil
    ).astype(np.uint8)

    # Find connected regions
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    region_count = 0

    for i in range(1, count):

        area = stats[i, cv2.CC_STAT_AREA]

        # Visualization only: ignore tiny fragments
        if area < 100:
            continue

        component_region = (
            labels == i
        ).astype(np.uint8) * 255

        contours, _ = cv2.findContours(
            component_region,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(
            overlay,
            contours,
            -1,
            color,
            3
        )

        region_count += 1

    print(
        f"Stencil {stencil}: "
        f"{region_count} visible regions"
    )

# Save result
cv2.imwrite(
    f"{OUTPUT}/front_component_overlay.png",
    overlay
)

print("\nOverlay saved successfully!")
print(f"{OUTPUT}/front_component_overlay.png")
