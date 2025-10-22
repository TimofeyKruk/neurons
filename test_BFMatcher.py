import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt


def to_rootsift(desc):
    if desc is None:
        return None
    desc = desc.astype(np.float32)
    desc /= (desc.sum(axis=1, keepdims=True) + 1e-12)  # L1 norm
    return np.sqrt(desc)


MIN_MATCH_COUNT = 4
img1 = cv.imread('DATA/neurons_logo.jpg', cv.IMREAD_GRAYSCALE)

# img2 = cv.imread("DATA/neurons_frame.jpg", cv.IMREAD_GRAYSCALE)  # trainImage
# img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_1/frame_000025.jpg", cv.IMREAD_GRAYSCALE)
img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_1/frame_000000.jpg", cv.IMREAD_GRAYSCALE)
# img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_4/frame_000050.jpg", cv.IMREAD_GRAYSCALE)
# img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_4/frame_000150.jpg", cv.IMREAD_GRAYSCALE)
# img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_3/frame_000350.jpg", cv.IMREAD_GRAYSCALE)
# img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_2/frame_000100.jpg", cv.IMREAD_GRAYSCALE)  # Hard
# img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_2/frame_000175.jpg", cv.IMREAD_GRAYSCALE)  # Hard
# img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/screenshot_neurons.jpg", cv.IMREAD_GRAYSCALE)  # Hard
# img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/screenshot_neuronsR.jpg", cv.IMREAD_GRAYSCALE)  # Hard
# img2 = cv.resize(img2, (640, 640))

# Initiate SIFT detector
# sift = cv.SIFT_create()
sift = cv.SIFT_create(
    nfeatures=4000,  # cap to keep runtime bounded
    nOctaveLayers=4,
    contrastThreshold=0.02,  # a bit lower than default 0.04 → more small features
    edgeThreshold=5,  # stricter than default 10 → fewer spurious edge points
    sigma=1.6
)

# find the keypoints and descriptors with SIFT
kp1, des1 = sift.detectAndCompute(img1, None)
kp2, des2 = sift.detectAndCompute(img2, None)

# # RootSIFT descriptors (keeps classical matching; improves robustness)
# des1 = to_rootsift(des1)
# des2 = to_rootsift(des2)
# --- OPTION A: BFMatcher with cross-check (recommended for single-template matching) ---



# Create a brute-force matcher for float (SIFT) descriptors with cross-check enabled
bf = cv.BFMatcher(cv.NORM_L2, crossCheck=True)

# Cross-checked 1-NN matches (A->B and B->A must agree)
matches = bf.match(des1, des2)

# Sort by descriptor distance (optional but nice for capping to top-N)
matches = sorted(matches, key=lambda m: m.distance)

# If you want, keep only the best N to speed up homography (optional)
N = 128  # adjust as you like
good = matches[:min(N, len(matches))]

print("found - {}/{}".format(len(good), MIN_MATCH_COUNT))

# ... then keep your homography code unchanged:
if len(good) > MIN_MATCH_COUNT:
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    # (optional but better than fixed 5.0) scale-aware threshold + USAC if available
    thr = 0.003 * max(img2.shape[:2])
    method = getattr(cv, 'USAC_MAGSAC', cv.RANSAC)
    M, mask = cv.findHomography(src_pts, dst_pts, method, thr, 0.999, 10000)

    matchesMask = None if mask is None else mask.ravel().tolist()
    h, w = img1.shape
    pts = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
    if M is not None:
        dst = cv.perspectiveTransform(pts, M)
        img2 = cv.polylines(img2, [np.int32(dst)], True, 255, 3, cv.LINE_AA)
else:
    print("Not enough matches are found - {}/{}".format(len(good), MIN_MATCH_COUNT))
    matchesMask = None







draw_params = dict(matchColor=(0, 255, 0),  # draw matches in green color
                   singlePointColor=None,
                   matchesMask=matchesMask,  # draw only inliers
                   flags=2)
img3 = cv.drawMatches(img1, kp1, img2, kp2, good, None, **draw_params)
plt.imshow(img3, 'gray'), plt.show()
print("Done! BF Matcher")
