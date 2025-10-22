import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt

MIN_MATCH_COUNT = 10
img1 = cv.imread('DATA/neurons_logo.jpg', cv.IMREAD_GRAYSCALE)
# img1 = cv.resize(img1, None, fx=2, fy=2)
# img1 = cv.resize(img1, (640, 640))


# img2 = cv.imread("DATA/neurons_frame.jpg", cv.IMREAD_GRAYSCALE)  # trainImage
img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_1/frame_000025.jpg", cv.IMREAD_GRAYSCALE)
img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_1/frame_000000.jpg", cv.IMREAD_GRAYSCALE)
img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_1/frame_000012.jpg", cv.IMREAD_GRAYSCALE)
img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_4/frame_000050.jpg", cv.IMREAD_GRAYSCALE)
img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_4/frame_000150.jpg", cv.IMREAD_GRAYSCALE)
img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_3/frame_000350.jpg", cv.IMREAD_GRAYSCALE)
img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_2/frame_000100.jpg", cv.IMREAD_GRAYSCALE)  # Hard
img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_2/frame_000175.jpg", cv.IMREAD_GRAYSCALE)  # Hard
img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/screenshot_neurons.jpg", cv.IMREAD_GRAYSCALE)  # Hard
img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/screenshot_neuronsR.jpg", cv.IMREAD_GRAYSCALE)  # Hard
# img2 = cv.resize(img2, (640, 640))

# Initiate SIFT detector
# sift = cv.SIFT_create()
sift = cv.SIFT_create(
    nfeatures=4000,  # cap to keep runtime bounded
    # nOctaveLayers=3,
    contrastThreshold=0.02,  # a bit lower than default 0.04 → more small features
    edgeThreshold=5,  # stricter than default 10 → fewer spurious edge points
    sigma=1.6,
    enable_precise_upscale=True,
)
# find the keypoints and descriptors with SIFT
kp1, des1 = sift.detectAndCompute(img1, None)
kp2, des2 = sift.detectAndCompute(img2, None)
index_params = dict(algorithm=1, trees=5)
search_params = dict(checks=128)
flann = cv.FlannBasedMatcher(index_params, search_params)

# matches = flann.knnMatch(des1, des2, k=2)
# # store all the good matches as per Lowe's ratio test.
# good = []
# for m, n in matches:
#     if m.distance < 0.7 * n.distance:
#         good.append(m)

# 2-NN both directions
m12 = flann.knnMatch(des1, des2, k=2)
m21 = flann.knnMatch(des2, des1, k=2)
ratio = 0.7
good12 = [m for m, n in m12 if m.distance < ratio * n.distance]
good21 = [m for m, n in m21 if m.distance < ratio * n.distance]
# Mutual-1NN filter (symmetric matching)
rev = {m.queryIdx: (m.trainIdx, m.distance) for m in good21}  # q in img2 -> (t in img1)
mutual = []
for m in good12:
    r = rev.get(m.trainIdx, None)
    if r is not None and r[0] == m.queryIdx:
        mutual.append(m)
good = mutual

# AKAZE - often more robust than SIFT for certain patterns
detector = cv.AKAZE_create(
    descriptor_type=cv.AKAZE_DESCRIPTOR_MLDB,
    threshold=0.0001,  # Lower = more features
    # nOctaves=4,
    # nOctaveLayers=4
)

kp1A, des1A = detector.detectAndCompute(img1, None)
kp2A, des2A = detector.detectAndCompute(img2, None)

# AKAZE uses Hamming distance
matcher = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=False)
matchesA = matcher.knnMatch(des1A, des2A, k=2)
goodA = []
for m, n in matchesA:
    if m.distance < 0.7 * n.distance:
        goodA.append(m)

print("found - {}/{}".format(len(good)+len(goodA), MIN_MATCH_COUNT))
if len(good) + len(goodA) >= MIN_MATCH_COUNT:
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    src_ptsA = np.float32([kp1A[m.queryIdx].pt for m in goodA]).reshape(-1, 1, 2)
    dst_ptsA = np.float32([kp2A[m.trainIdx].pt for m in goodA]).reshape(-1, 1, 2)

    thr = 0.005 * max(img2.shape[:2])
    print(thr)  # ≈ 3 px on a 1000 px image, 6 px on 2000 px
    # M, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 5.0)

    src_pts = np.concatenate((src_pts, src_ptsA), axis=0)
    dst_pts = np.concatenate((dst_pts, dst_ptsA), axis=0)

    M, mask = cv.findHomography(src_pts, dst_pts, cv.USAC_MAGSAC)
    matchesMask = mask.ravel().tolist()
    h, w = img1.shape
    pts = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
    dst = cv.perspectiveTransform(pts, M)
    img2 = cv.polylines(img2, [np.int32(dst)], True, 205, 6, cv.LINE_AA)
else:
    print("Not enough matches are found - {}/{}".format(len(good), MIN_MATCH_COUNT))
    matchesMask = None

draw_params = dict(matchColor=(0, 255, 0),  # draw matches in green color
                   singlePointColor=None,
                   # matchesMask=matchesMask,  # draw only inliers
                   flags=2)
img3 = cv.drawMatches(img1, kp1, img2, kp2, good, None, **draw_params)
# plt.figure(figsize=(30, 18))
plt.figure(figsize=(10, 6))
plt.imshow(img3), plt.show()
print("Done!")
