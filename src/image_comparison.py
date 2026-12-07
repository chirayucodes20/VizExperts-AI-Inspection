
import cv2
import numpy as np
import os

# =====================================
# STEP 1: LOAD IMAGES
# =====================================

real_path = "dataset/main/BG_00.png"
cad_path = "dataset/main/FG_00.png"

real = cv2.imread(real_path, cv2.IMREAD_UNCHANGED)
cad = cv2.imread(cad_path, cv2.IMREAD_UNCHANGED)

if real is None or cad is None:
    raise FileNotFoundError("Could not load input images!")

print("\n========== IMAGE INFORMATION ==========")

print("Real image shape:", real.shape)
print("CAD image shape:", cad.shape)

# =====================================
# STEP 2: INSPECT ALPHA CHANNEL
# =====================================

for name, image in [("REAL", real), ("CAD", cad)]:

    print(f"\n{name} IMAGE")

    if image.shape[2] == 4:

        alpha = image[:, :, 3]

        print("Alpha minimum:", alpha.min())
        print("Alpha maximum:", alpha.max())

        print(
            "Transparent pixels:",
            np.count_nonzero(alpha == 0)
        )

        print(
            "Opaque pixels:",
            np.count_nonzero(alpha == 255)
        )

    else:
        print("No alpha channel found")


# =====================================
# STEP 3: CONVERT TO BGR
# =====================================

real_bgr = real[:, :, :3].copy()
cad_bgr = cad[:, :, :3].copy()

# =====================================
# STEP 4: RESIZE IMAGES
# =====================================

target_width = 1008
target_height = 756

real_small = cv2.resize(
    real_bgr,
    (target_width, target_height)
)

cad_small = cv2.resize(
    cad_bgr,
    (target_width, target_height)
)

# =====================================
# STEP 5: ADD IMAGE LABELS
# =====================================

font = cv2.FONT_HERSHEY_SIMPLEX

cv2.putText(
    real_small,
    "REAL IMAGE",
    (30, 50),
    font,
    1.2,
    (0, 255, 0),
    3
)

cv2.putText(
    cad_small,
    "CAD IMAGE",
    (30, 50),
    font,
    1.2,
    (0, 255, 255),
    3
)

# =====================================
# STEP 6: SIDE BY SIDE COMPARISON
# =====================================

comparison = np.hstack(
    (real_small, cad_small)
)

os.makedirs("outputs/diagnostics", exist_ok=True)

output_path = "outputs/diagnostics/image_comparison.png"

cv2.imwrite(output_path, comparison)

print("\nComparison saved:", output_path)

print("\n========== COMPLETED ==========")
