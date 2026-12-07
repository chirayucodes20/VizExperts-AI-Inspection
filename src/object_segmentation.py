
import cv2
import numpy as np
import os

# =====================================
# STEP 1: LOAD IMAGES
# =====================================

real = cv2.imread("dataset/main/BG_00.png")
cad = cv2.imread("dataset/main/FG_00.png")

cad_mask_original = cv2.imread(
    "dataset/main/Mask_00_00.bmp",
    cv2.IMREAD_UNCHANGED
)

if real is None or cad is None or cad_mask_original is None:
    raise FileNotFoundError("Input files not found!")

OUTPUT = "outputs/diagnostics"
os.makedirs(OUTPUT, exist_ok=True)


# =====================================
# STEP 2: REAL IMAGE SEGMENTATION
# =====================================

# Approximate object rectangle in ORIGINAL image coordinates
# Format: x, y, width, height

real_roi = (1100, 150, 2100, 2300)

mask = np.zeros(real.shape[:2], np.uint8)

bg_model = np.zeros((1, 65), np.float64)
fg_model = np.zeros((1, 65), np.float64)

cv2.grabCut(
    real,
    mask,
    real_roi,
    bg_model,
    fg_model,
    5,
    cv2.GC_INIT_WITH_RECT
)

real_mask = np.where(
    (mask == cv2.GC_FGD) |
    (mask == cv2.GC_PR_FGD),
    255,
    0
).astype(np.uint8)

real_segmented = cv2.bitwise_and(
    real,
    real,
    mask=real_mask
)


# =====================================
# STEP 3: CAD MASK EXTRACTION
# =====================================

# OpenCV BGR: red channel is index 2
cad_mask = np.where(
    cad_mask_original[:, :, 2] > 0,
    255,
    0
).astype(np.uint8)

cad_segmented = cv2.bitwise_and(
    cad,
    cad,
    mask=cad_mask
)


# =====================================
# STEP 4: SAVE RESULTS
# =====================================

cv2.imwrite(
    f"{OUTPUT}/real_mask.png",
    real_mask
)

cv2.imwrite(
    f"{OUTPUT}/real_segmented.png",
    real_segmented
)

cv2.imwrite(
    f"{OUTPUT}/cad_mask.png",
    cad_mask
)

cv2.imwrite(
    f"{OUTPUT}/cad_segmented.png",
    cad_segmented
)


# =====================================
# STEP 5: SUMMARY
# =====================================

print("\n========== SEGMENTATION SUMMARY ==========")

print("Real foreground pixels:", np.count_nonzero(real_mask))
print("CAD foreground pixels:", np.count_nonzero(cad_mask))

print("\nAll four output images saved successfully!")
