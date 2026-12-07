
import cv2
import json
import numpy as np
import pandas as pd

MASK_PATH = "dataset/main/Mask_00_00.bmp"
JSON_PATH = "dataset/main/0000.json"

# Load mask
mask = cv2.imread(MASK_PATH, cv2.IMREAD_UNCHANGED)

# Extract stencil channel
mask_channel = mask[:, :, 2]

# Load component mapping
with open(JSON_PATH, "r") as file:
    data = json.load(file)

components = data["Mask_00_00.bmp"]

report = []

print("\n========== COMPONENT REGION STATISTICS ==========")

for component in components:

    name = component["Name"]
    stencil = component["StencilValue"]

    binary_mask = (
        mask_channel == stencil
    ).astype(np.uint8)

    total_pixels = int(np.count_nonzero(binary_mask))

    if total_pixels == 0:
        report.append({
            "Name": name,
            "Stencil": stencil,
            "Total_Pixels": 0,
            "Total_Regions": 0,
            "Largest_Region": 0,
            "Largest_Region_Percentage": 0,
            "Regions_10_plus": 0,
            "Regions_50_plus": 0,
            "Regions_100_plus": 0
        })
        continue

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary_mask,
            connectivity=8
        )
    )

    # Remove background
    areas = stats[1:, cv2.CC_STAT_AREA]

    largest = int(np.max(areas))

    total_regions = len(areas)

    percentage = (
        largest / total_pixels
    ) * 100

    regions_10 = int(np.sum(areas >= 10))
    regions_50 = int(np.sum(areas >= 50))
    regions_100 = int(np.sum(areas >= 100))

    report.append({
        "Name": name,
        "Stencil": stencil,
        "Total_Pixels": total_pixels,
        "Total_Regions": total_regions,
        "Largest_Region": largest,
        "Largest_Region_Percentage": round(
            percentage, 2
        ),
        "Regions_10_plus": regions_10,
        "Regions_50_plus": regions_50,
        "Regions_100_plus": regions_100
    })

    print(
        f"{name} | "
        f"Regions: {total_regions} | "
        f"Largest: {largest} | "
        f"Coverage: {percentage:.2f}%"
    )


# Create DataFrame
df = pd.DataFrame(report)

# Save report
df.to_csv(
    "outputs/region_analysis.csv",
    index=False
)

print("\n========== SUMMARY ==========")

print("Total mapped components:", len(df))

print(
    "Components without pixels:",
    (df["Total_Pixels"] == 0).sum()
)

print(
    "Components with multiple regions:",
    (df["Total_Regions"] > 1).sum()
)

print("\nReport saved: outputs/region_analysis.csv")
