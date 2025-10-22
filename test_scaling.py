import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt


# -------------------- helpers --------------------

def resize_long_side(img, long_side=640):
    """Return resized image and scale factor s (coarse = s * full)."""
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= long_side:
        return img.copy(), 1.0
    s = long_side / float(m)
    return cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA), s


# def offset_keypoints(kps, dx, dy):
#     """Create a new list of KeyPoints shifted by (dx, dy) (for drawMatches on full image)."""
#     out = []
#     for k in kps:
#         out.append(cv.KeyPoint(x=k.pt[0] + dx, y=k.pt[1] + dy, _size=k.size,
#                                _angle=k.angle, _response=k.response,
#                                _octave=k.octave, _class_id=k.class_id))
#     return out


def padded_roi_from_poly(poly, img_shape, pad=20):
    """poly: 4x1x2 float32 polygon in full-res coords. Return [x0,y0,x1,y1]."""
    H, W = img_shape[:2]
    x, y, w, h = cv.boundingRect(poly.astype(np.int32))
    x0 = max(0, x - pad);
    y0 = max(0, y - pad)
    x1 = min(W, x + w + pad);
    y1 = min(H, y + h + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


# -------------------- input --------------------

MIN_MATCH_COUNT = 10
img1 = cv.imread('DATA/neurons_logo.jpg', cv.IMREAD_GRAYSCALE)  # template

# Use your frame here (full-resolution scene)
# img2 = cv.imread("DATA/neurons_frame.jpg", cv.IMREAD_GRAYSCALE)
img2 = cv.imread("DATA/Video_1/frame_000000.jpg", cv.IMREAD_GRAYSCALE)

assert img1 is not None and img2 is not None, "Check image paths."

# -------------------- SIFT (defaults, as in your code) --------------------
sift = cv.SIFT_create()
kp1, des1 = sift.detectAndCompute(img1, None)

# -------------------- FLANN params (as in your code) --------------------
index_params = dict(algorithm=0, trees=20)  # same as your snippet
search_params = dict(checks=150)
flann = cv.FlannBasedMatcher(index_params, search_params)

# -------------------- COARSE STAGE --------------------
img2_coarse, s = resize_long_side(img2, long_side=640)
kp2c, des2c = sift.detectAndCompute(img2_coarse, None)

matches_c = flann.knnMatch(des1, des2c, k=2)

good_c = []
for m, n in matches_c:
    if m.distance < 0.7 * n.distance:  # same Lowe ratio as your code
        good_c.append(m)

print("COARSE: found - {}/{}".format(len(good_c), MIN_MATCH_COUNT))

M_coarse, mask_c = None, None
if len(good_c) > MIN_MATCH_COUNT:
    src_c = np.float32([kp1[m.queryIdx].pt for m in good_c]).reshape(-1, 1, 2)
    dst_c = np.float32([kp2c[m.trainIdx].pt for m in good_c]).reshape(-1, 1, 2)

    # Same homography call as your original code
    M_coarse, mask_c = cv.findHomography(src_c, dst_c, cv.RANSAC, 5.0)
    matchesMask_c = None if mask_c is None else mask_c.ravel().tolist()

    # Project template corners onto COARSE image
    h1, w1 = img1.shape
    tmpl = np.float32([[0, 0], [0, h1 - 1], [w1 - 1, h1 - 1], [w1 - 1, 0]]).reshape(-1, 1, 2)
    if M_coarse is not None:
        dst_poly_coarse = cv.perspectiveTransform(tmpl, M_coarse)  # coarse coords
        # Lift to FULL-RES coords by dividing by the scale (coarse = s * full)
        dst_poly_full = (dst_poly_coarse / s).astype(np.float32)
    else:
        dst_poly_full = None
else:
    matchesMask_c = None
    dst_poly_full = None

# -------------------- REFINE STAGE (ROI in full-res) --------------------
M_final, matchesMask_f, good_f, kp2r, roi_offset = None, None, None, None, (0, 0)

if dst_poly_full is not None:
    roi_box = padded_roi_from_poly(dst_poly_full, img2.shape, pad=20)
    if roi_box is not None:
        x0, y0, x1, y1 = roi_box
        roi = img2[y0:y1, x0:x1]

        kp2r, des2r = sift.detectAndCompute(roi, None)
        matches_r = flann.knnMatch(des1, des2r, k=2)

        good_f = []
        for m, n in matches_r:
            if m.distance < 0.7 * n.distance:
                good_f.append(m)

        print("REFINE: found - {}/{}".format(len(good_f), MIN_MATCH_COUNT))

        if len(good_f) > MIN_MATCH_COUNT:
            src_f = np.float32([kp1[m.queryIdx].pt for m in good_f]).reshape(-1, 1, 2)
            # Destination points are in ROI coordinates → shift them to full-res
            dst_f = np.float32([(
                kp2r[m.trainIdx].pt[0] + x0,
                kp2r[m.trainIdx].pt[1] + y0
            ) for m in good_f]).reshape(-1, 1, 2)

            M_final, mask_f = cv.findHomography(src_f, dst_f, cv.RANSAC, 5.0)
            matchesMask_f = None if mask_f is None else mask_f.ravel().tolist()
            roi_offset = (x0, y0)

# -------------------- DRAW RESULT --------------------
# Decide which stage to visualize: prefer refine if available
use_refine = (M_final is not None and matchesMask_f is not None and sum(matchesMask_f) >= 4)

if use_refine:
    M = M_final
    matchesMask = matchesMask_f
    good = good_f
    # For drawMatches on full image, shift ROI keypoints by (x0,y0)
    kp2_for_draw = offset_keypoints(kp2r, roi_offset[0], roi_offset[1])
else:
    M = M_coarse
    matchesMask = matchesMask_c
    good = good_c
    kp2_for_draw = kp2c  # will be drawn on the COARSE image below

# Prepare image for drawing polygon (always on full-res)
img2_draw = img2.copy()
if M is not None:
    h1, w1 = img1.shape
    tmpl = np.float32([[0, 0], [0, h1 - 1], [w1 - 1, h1 - 1], [w1 - 1, 0]]).reshape(-1, 1, 2)
    poly_full = cv.perspectiveTransform(tmpl, M).astype(np.int32)
    cv.polylines(img2_draw, [poly_full], True, 255, 3, cv.LINE_AA)

# Compose side-by-side visualization:
# If refine was used, draw matches on the full-res image; otherwise draw on the coarse image.
if use_refine:
    second_img = img2_draw
else:
    # For coarse visualization we must show the coarse image
    # (drawMatches expects the same image used to compute kp2c)
    # So we also draw the polygon in coarse resolution
    img2_coarse_draw = img2_coarse.copy()
    if M_coarse is not None:
        poly_c = cv.perspectiveTransform(tmpl, M_coarse).astype(np.int32)
        cv.polylines(img2_coarse_draw, [poly_c], True, 255, 3, cv.LINE_AA)
    second_img = img2_coarse_draw

draw_params = dict(matchColor=(0, 255, 0),
                   singlePointColor=None,
                   matchesMask=matchesMask,
                   flags=2)

img_matches = cv.drawMatches(img1, kp1, second_img, kp2_for_draw, good, None, **draw_params)

plt.figure(figsize=(10, 6))
plt.imshow(img_matches, cmap='gray')
plt.title('Coarse→Fine SIFT + FLANN (your original parameters)')
plt.axis('off')
plt.show()

print("Done!")
