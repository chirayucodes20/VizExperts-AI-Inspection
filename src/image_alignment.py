
import cv2
import numpy as np
import os

# =====================================
# STEP 1: LOAD SEGMENTED IMAGES
# =====================================

OUTPUT = "outputs/diagnostics"

real = cv2.imread(
    f"{OUTPUT}/real_segmented.png"
)

cad = cv2.imread(
    f"{OUTPUT}/cad_segmented.png"
)

real_mask = cv2.imread(
    f"{OUTPUT}/real_mask.png",
    cv2.IMREAD_GRAYSCALE
)

cad_mask = cv2.imread(
    f"{OUTPUT}/cad_mask.png",
    cv2.IMREAD_GRAYSCALE
)

if any(x is None for x in [real, cad, real_mask, cad_mask]):
    raise FileNotFoundError("Segmentation files missing!")

# =====================================
# STEP 2: CONVERT TO GRAYSCALE
# =====================================

real_gray = cv2.cvtColor(
    real,
    cv2.COLOR_BGR2GRAY
)

cad_gray = cv2.cvtColor(
    cad,
    cv2.COLOR_BGR2GRAY
)

# =====================================
# STEP 3: INITIALIZE ORB
# =====================================

orb = cv2.ORB_create(
    nfeatures=3000,
    scaleFactor=1.2,
    nlevels=8
)

# =====================================
# STEP 4: DETECT FEATURES
# =====================================

real_keypoints, real_descriptors = orb.detectAndCompute(
    real_gray,
    real_mask
)

cad_keypoints, cad_descriptors = orb.detectAndCompute(
    cad_gray,
    cad_mask
)

print("\n========== ORB FEATURE ANALYSIS ==========")

print("Real keypoints:", len(real_keypoints))
print("CAD keypoints:", len(cad_keypoints))

if real_descriptors is None or cad_descriptors is None:
    raise RuntimeError("ORB could not find sufficient features!")

# =====================================
# STEP 5: MATCH FEATURES
# =====================================

matcher = cv2.BFMatcher(
    cv2.NORM_HAMMING,
    crossCheck=False
)

matches = matcher.knnMatch(
    cad_descriptors,
    real_descriptors,
    k=2
)

# Lowe's ratio test
good_matches = []

for pair in matches:

    if len(pair) < 2:
        continue

    m, n = pair

    if m.distance < 0.75 * n.distance:
        good_matches.append(m)

print("Good matches:", len(good_matches))

# =====================================
# STEP 6: ESTIMATE HOMOGRAPHY
# =====================================

if len(good_matches) >= 4:

    cad_points = np.float32([
        cad_keypoints[m.queryIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    real_points = np.float32([
        real_keypoints[m.trainIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    H, inlier_mask = cv2.findHomography(
        cad_points,
        real_points,
        cv2.RANSAC,
        5.0
    )

    if H is not None:

        inliers = inlier_mask.ravel().astype(bool)

        print("Homography estimated successfully")
        print("RANSAC inliers:", np.count_nonzero(inliers))

        selected_matches = [
            match
            for match, valid in zip(good_matches, inliers)
            if valid
        ]

        # Visualize inlier matches
        match_image = cv2.drawMatches(
            cad,
            cad_keypoints,
            real,
            real_keypoints,
            selected_matches[:50],
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )

        # Resize for easier viewing
        h, w = match_image.shape[:2]

        match_image = cv2.resize(
            match_image,
            (1200, int(h * 1200 / w))
        )

        cv2.imwrite(
            f"{OUTPUT}/orb_matches.png",
            match_image
        )

        print("Saved: orb_matches.png")

        # Save homography
        np.savetxt(
            f"{OUTPUT}/homography.txt",
            H
        )

    else:
        print("Homography estimation failed")

else:
    print("Not enough good matches for homography")

print("\n========== ALIGNMENT ANALYSIS COMPLETED ==========")
