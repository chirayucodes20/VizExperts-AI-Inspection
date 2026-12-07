
import cv2
import json
import numpy as np
import pandas as pd
import os

# ==========================================
# STEP 1: FILE PATHS
# ==========================================

MASK_PATH = "dataset/main/Mask_00_00.bmp"
CAD_PATH = "dataset/main/FG_00.png"
JSON_PATH = "dataset/main/0000.json"

OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# STEP 2: LOAD DATA
# ==========================================

mask = cv2.imread(MASK_PATH, cv2.IMREAD_UNCHANGED)
cad = cv2.imread(CAD_PATH, cv2.IMREAD_UNCHANGED)

with open(JSON_PATH, "r") as file:
    json_data = json.load(file)

components = json_data["Mask_00_00.bmp"]

# OpenCV BGR order: index 2 = RED
mask_channel = mask[:, :, 2]

print("Mask loaded:", mask.shape)
print("CAD loaded:", cad.shape)
print("Total JSON components:", len(components))


# ==========================================
# STEP 3: CREATE VISUALIZATION
# ==========================================

height, width = mask_channel.shape

colored_mask = np.zeros(
    (height, width, 3),
    dtype=np.uint8
)

overlay = cad[:, :, :3].copy()

# Component statistics
component_stats = []


# ==========================================
# STEP 4: EXTRACT EACH COMPONENT
# ==========================================

for component in components:

    name = component["Name"]
    stencil = component["StencilValue"]

    # Extract component pixels
    binary_mask = (
        mask_channel == stencil
    ).astype(np.uint8)

    pixel_count = int(
        np.count_nonzero(binary_mask)
    )

    # Generate deterministic color
    color = (
        (stencil * 37) % 256,
        (stencil * 67) % 256,
        (stencil * 97) % 256
    )

    if pixel_count > 0:

        # Color component in segmentation map
        colored_mask[binary_mask == 1] = color

        # Find bounding box
        points = cv2.findNonZero(binary_mask)

        x, y, w, h = cv2.boundingRect(points)

        # Component status
        status = "PRESENT_IN_MASK"

        # Draw bounding box on CAD
        cv2.rectangle(
            overlay,
            (x, y),
            (x + w, y + h),
            color,
            4
        )

    else:

        x, y, w, h = 0, 0, 0, 0
        status = "NO_MASK_PIXELS"

    component_stats.append({
        "Component_Name": name,
        "Stencil_Value": stencil,
        "Pixel_Count": pixel_count,
        "Status": status,
        "X": x,
        "Y": y,
        "Width": w,
        "Height": h
    })

    print(
        f"{name:55} | "
        f"ID: {stencil:2} | "
        f"Pixels: {pixel_count:8} | "
        f"{status}"
    )


# ==========================================
# STEP 5: CREATE OVERLAY
# ==========================================

alpha = 0.45

colored_pixels = np.any(
    colored_mask != 0,
    axis=2
)

overlay[colored_pixels] = cv2.addWeighted(
    cad[:, :, :3][colored_pixels],
    1 - alpha,
    colored_mask[colored_pixels],
    alpha,
    0
)


# ==========================================
# STEP 6: SAVE RESULTS
# ==========================================

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "colored_mask.png"),
    colored_mask
)

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "cad_component_overlay.png"),
    overlay
)

df = pd.DataFrame(component_stats)

df.to_csv(
    os.path.join(OUTPUT_DIR, "component_stats.csv"),
    index=False
)

print("\n========== PROCESSING COMPLETED ==========")

print("Total components:", len(component_stats))

print(
    "Components in mask:",
    sum(s["Pixel_Count"] > 0 for s in component_stats)
)

print(
    "Components without mask pixels:",
    sum(s["Pixel_Count"] == 0 for s in component_stats)
)

print("\nGenerated files:")
print("outputs/colored_mask.png")
print("outputs/cad_component_overlay.png")
print("outputs/component_stats.csv")
