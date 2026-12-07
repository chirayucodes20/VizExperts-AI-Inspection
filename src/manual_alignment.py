
import cv2
import numpy as np
import os

# =====================================
# STEP 1: LOAD IMAGES
# =====================================

REAL_PATH = "dataset/main/BG_00.png"
CAD_PATH = "dataset/main/FG_00.png"

OUTPUT = "outputs/diagnostics"
os.makedirs(OUTPUT, exist_ok=True)

real = cv2.imread(REAL_PATH)
cad = cv2.imread(CAD_PATH)

if real is None or cad is None:
    raise FileNotFoundError("Input images not found!")


# =====================================
# STEP 2: CLICK FOUR POINTS
# =====================================

def select_points(image, window_name):

    points = []

    # Resize for easier clicking
    scale = 0.5

    display = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale
    )

    def mouse_callback(event, x, y, flags, param):

        if event == cv2.EVENT_LBUTTONDOWN:

            if len(points) < 4:

                original_x = int(x / scale)
                original_y = int(y / scale)

                points.append([
                    original_x,
                    original_y
                ])

                print(
                    f"{window_name}: Point {len(points)} "
                    f"= ({original_x}, {original_y})"
                )

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL
    )

    cv2.setMouseCallback(
        window_name,
        mouse_callback
    )

    while True:

        preview = display.copy()

        for i, point in enumerate(points):

            x = int(point[0] * scale)
            y = int(point[1] * scale)

            cv2.circle(
                preview,
                (x, y),
                7,
                (0, 255, 0),
                -1
            )

            cv2.putText(
                preview,
                f"P{i+1}",
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        cv2.imshow(window_name, preview)

        key = cv2.waitKey(20) & 0xFF

        if key == 13 and len(points) == 4:
            break

        # Press R to reset points
        if key == ord('r'):
            points.clear()
            print("Points reset!")

        # Press ESC to exit
        if key == 27:
            cv2.destroyAllWindows()
            raise RuntimeError("Point selection cancelled!")

    cv2.destroyWindow(window_name)

    return np.array(
        points,
        dtype=np.float32
    )


# =====================================
# STEP 3: SELECT REAL IMAGE POINTS
# =====================================

print("\nSelect REAL image corners.")

print("Order: P1, P2, P3, P4")
print("Press R to reset.")
print("Press ENTER after four clicks.")

real_points = select_points(
    real,
    "REAL IMAGE - Select 4 Corners"
)


# =====================================
# STEP 4: SELECT CAD IMAGE POINTS
# =====================================

print("\nSelect CAD image corners.")

print("Use EXACTLY the same order.")

cad_points = select_points(
    cad,
    "CAD IMAGE - Select 4 Corners"
)


# =====================================
# STEP 5: CALCULATE HOMOGRAPHY
# =====================================

H, status = cv2.findHomography(
    cad_points,
    real_points,
    method=0
)

if H is None:
    raise RuntimeError("Homography calculation failed!")

print("\n========== HOMOGRAPHY ==========")
print(H)

# =====================================
# STEP 6: WARP CAD IMAGE
# =====================================

height, width = real.shape[:2]

aligned_cad = cv2.warpPerspective(
    cad,
    H,
    (width, height)
)

cv2.imwrite(
    f"{OUTPUT}/aligned_cad.png",
    aligned_cad
)

# =====================================
# STEP 7: WARP CAD MASK
# =====================================

cad_mask = cv2.imread(
    "dataset/main/Mask_00_00.bmp",
    cv2.IMREAD_UNCHANGED
)

# Extract stencil channel
stencil_channel = cad_mask[:, :, 2]

# Warp each stencil ID separately using nearest-neighbor
aligned_mask = cv2.warpPerspective(
    stencil_channel,
    H,
    (width, height),
    flags=cv2.INTER_NEAREST
)

cv2.imwrite(
    f"{OUTPUT}/aligned_stencil_mask.png",
    aligned_mask
)

# =====================================
# STEP 8: CREATE COMPARISON
# =====================================

comparison = cv2.addWeighted(
    real,
    0.5,
    aligned_cad,
    0.5,
    0
)

cv2.imwrite(
    f"{OUTPUT}/alignment_comparison.png",
    comparison
)

print("\nAlignment completed!")

print("Saved:")
print("aligned_cad.png")
print("aligned_stencil_mask.png")
print("alignment_comparison.png")
