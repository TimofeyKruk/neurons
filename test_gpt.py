import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt

def to_rootsift(desc):
    if desc is None:
        return None
    desc = desc.astype(np.float32)
    desc /= (desc.sum(axis=1, keepdims=True) + 1e-12)  # L1 norm
    return np.sqrt(desc)                                # element-wise sqrt

# --- images ---
img1 = cv.imread('DATA/neurons_logo.jpg', cv.IMREAD_GRAYSCALE)        # template
# img2 = cv.imread('/Users/timofey.kruk/ITRex/neurons/DATA/Video_1/frame_000000.jpg', cv.IMREAD_GRAYSCALE)           # scene
img2 = cv.imread('/Users/timofey.kruk/ITRex/neurons/DATA/Video_1/frame_000025.jpg', cv.IMREAD_GRAYSCALE)           # scene

# --- SIFT tuned ---
sift = cv.SIFT_create(nfeatures=4000, nOctaveLayers=4,
                      contrastThreshold=0.02, edgeThreshold=5, sigma=1.6)

kp1, des1 = sift.detectAndCompute(img1, None)
kp2, des2 = sift.detectAndCompute(img2, None)

# RootSIFT descriptors (keeps classical matching; improves robustness)
des1 = to_rootsift(des1)
des2 = to_rootsift(des2)

# --- Matching: FLANN KD-tree (or use BFMatcher with crossCheck=True) ---
index_params = dict(algorithm=1, trees=5)      # KD-tree for SIFT
search_params = dict(checks=128)               # more checks => better, slower
flann = cv.FlannBasedMatcher(index_params, search_params)

# 2-NN both directions
m12 = flann.knnMatch(des1, des2, k=2)
m21 = flann.knnMatch(des2, des1, k=2)

# Lowe ratio
ratio = 0.75
good12 = [m for m, n in m12 if m.distance < ratio * n.distance]
good21 = [m for m, n in m21 if m.distance < ratio * n.distance]

# Mutual-1NN filter (symmetric matching)
rev = {m.queryIdx: (m.trainIdx, m.distance) for m in good21}  # q in img2 -> (t in img1)
mutual = []
for m in good12:
    r = rev.get(m.trainIdx, None)
    if r is not None and r[0] == m.queryIdx:
        mutual.append(m)

matches = mutual

# --- Optional geometric pre-filter (GMS) if contrib is available ---
try:
    mask = cv.xfeatures2d.matchGMS(img1.shape[:2], img2.shape[:2],
                                   kp1, kp2, matches,
                                   withRotation=True, withScale=True,
                                   thresholdFactor=6)
    matches = [m for m, keep in zip(matches, mask) if keep]
except Exception:
    pass  # skip if contrib not installed

print(f"after filtering: {len(matches)} matches")

if len(matches) >= 4:
    src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    # Scale-aware reprojection threshold
    thr = 0.003 * max(img2.shape[:2])   # ~3px per 1000px of image size
    # Robust homography (USAC/MAGSAC)
    M, inlierMask = cv.findHomography(src, dst, method=cv.USAC_MAGSAC,
                                      ransacReprojThreshold=thr,
                                      confidence=0.999, maxIters=10000)
    inlierMask = inlierMask.ravel().tolist() if inlierMask is not None else None
else:
    M, inlierMask = None, None

# --- Draw result ---
if M is not None and inlierMask is not None and sum(inlierMask) >= 4:
    h, w = img1.shape
    corners = np.float32([[0, 0], [0, h-1], [w-1, h-1], [w-1, 0]]).reshape(-1, 1, 2)
    proj = cv.perspectiveTransform(corners, M).astype(np.int32)
    img2_vis = cv.cvtColor(img2, cv.COLOR_GRAY2BGR)
    cv.polylines(img2_vis, [proj], True, (0, 255, 0), 3, cv.LINE_AA)
else:
    img2_vis = cv.cvtColor(img2, cv.COLOR_GRAY2BGR)

draw_params = dict(matchColor=(0, 255, 0), singlePointColor=None,
                   matchesMask=inlierMask, flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
vis = cv.drawMatches(img1, kp1, img2_vis, kp2, matches, None, **draw_params)

plt.imshow(vis[..., ::-1]); plt.title('SIFT + RootSIFT + Mutual NN + USAC-MAGSAC'); plt.axis('off'); plt.show()
