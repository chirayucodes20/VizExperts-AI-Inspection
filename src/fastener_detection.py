
import cv2
import numpy as np
import pandas as pd
import os

OUTPUT = "outputs/diagnostics"

# Load original real image and aligned CAD stencil
real = cv2.imread("dataset/main/BG_00.png")
stencil = cv2.imread(
    f"{OUTPUT}/aligned_stencil_mask.png",
    cv2.IMREAD_GRAYSCALE
)

if real is None or stencil is None:
    raise FileNotFoundError("Required images not found!")

gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)

# Five expected front-facing washer locations
washer_ids = [6, 7, 8, 9, 10]

result = real.copy()
report = []

print("\n========== FASTENER DETECTION ==========")

for stencil_id in washer_ids:

    # Locate expected component in aligned CAD mask
    ys, xs = np.where(stencil == stencil_id)

    if len(xs) == 0:
        print(f"ID {stencil_id}: No CAD mask pixels")
        continue

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    # Expand expected region
    pad_x = max(50, int((x_max - x_min) * 0.8))
    pad_y = max(50, int((y_max - y_min) * 0.8))

    x1 = max(0, x_min - pad_x)
    y1 = max(0, y_min - pad_y)

    x2 = min(real.shape[1], x_max + pad_x)
    y2 = min(real.shape[0], y_max + pad_y)

    roi = gray[y1:y2, x1:x2]

    blurred = cv2.GaussianBlur(
        roi,
        (9, 9),
        2
    )

    # Detect circular structures
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=30,
        param1=100,
        param2=28,
        minRadius=20,
        maxRadius=180
    )

    detected = False

    if circles is not None:

        circles = np.round(
            circles[0]
        ).astype(int)

        for cx, cy, radius in circles:

            # Convert ROI coordinates to full image coordinates
            global_x = x1 + cx
            global_y = y1 + cy

            cv2.circle(
                result,
                (global_x, global_y),
                radius,
                (0, 255, 0),
                4
            )

            cv2.circle(
                result,
                (global_x, global_y),
                5,
                (0, 0, 255),
                -1
            )

            detected = True

    status = "CANDIDATE_FOUND" if detected else "NOT_DETECTED"

    report.append({
        "Stencil_ID": stencil_id,
        "Expected_X": int((x_min + x_max) / 2),
        "Expected_Y": int((y_min + y_max) / 2),
        "Status": status
    })

    color = (0, 255, 0) if detected else (0, 0, 255)

    cv2.rectangle(
        result,
        (x1, y1),
        (x2, y2),
        color,
        3
    )

    print(f"Stencil {stencil_id}: {status}")


# Save visualization
cv2.imwrite(
    f"{OUTPUT}/fastener_detection.png",
    result
)

# Save preliminary report
pd.DataFrame(report).to_csv(
    "outputs/fastener_detection_report.csv",
    index=False
)

print("\nDetection experiment completed!")
print("Image: fastener_detection.png")
print("Report: outputs/fastener_detection_report.csv")
