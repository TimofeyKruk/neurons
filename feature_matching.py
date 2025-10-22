import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt

MIN_MATCH_COUNT = 5


class FeatureMatching:
    def __init__(self):
        # self.sift = cv.SIFT_create()
        # self.sift = cv.SIFT_create(
        #     nfeatures=4000,  # cap to keep runtime bounded
        #     nOctaveLayers=4,
        #     contrastThreshold=0.02,  # a bit lower than default 0.04 → more small features
        #     edgeThreshold=5,  # stricter than default 10 → fewer spurious edge points
        #     sigma=1.6
        # )

        self.sift = cv.SIFT_create(
            nfeatures=4000,  # cap to keep runtime bounded
            # nOctaveLayers=3,
            contrastThreshold=0.02,  # a bit lower than default 0.04 → more small features
            edgeThreshold=5,  # stricter than default 10 → fewer spurious edge points
            sigma=1.6,
            enable_precise_upscale=True,
        )
        index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=128)
        self.flann = cv.FlannBasedMatcher(index_params, search_params)

    def run(self, img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
        # img2 = cv.resize(img2, (640, 640))

        kp1, des1 = self.sift.detectAndCompute(img1, None)
        kp2, des2 = self.sift.detectAndCompute(img2, None)

        if des2 is None:
            return None

        # matches = self.flann.knnMatch(des1, des2, k=2)
        # # store all the good matches as per Lowe's ratio test.
        # good = []
        # for m, n in matches:
        #     if m.distance < 0.7 * n.distance:
        #         good.append(m)

        # 2-NN both directions
        m12 = self.flann.knnMatch(des1, des2, k=2)
        m21 = self.flann.knnMatch(des2, des1, k=2)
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

        # print("found - {}/{}".format(len(good), MIN_MATCH_COUNT))

        if len(good) >= MIN_MATCH_COUNT:
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

            # M, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 5.0)
            M, mask = cv.findHomography(src_pts, dst_pts, cv.USAC_MAGSAC)

            matchesMask = mask.ravel().tolist()
            h, w = img1.shape
            pts = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)

            # print("M: ", M)
            if M is not None:
                dst = cv.perspectiveTransform(pts, M)
                return dst
            else:
                return None
        else:
            print("Not enough matches are found - {}/{}".format(len(good), MIN_MATCH_COUNT))
            matchesMask = None
            return None

#
#
# img1 = cv.imread('DATA/neurons_logo.jpg', cv.IMREAD_GRAYSCALE)
#
# # img2 = cv.imread("DATA/neurons_frame.jpg", cv.IMREAD_GRAYSCALE)  # trainImage
# img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_4/frame_000050.jpg", cv.IMREAD_GRAYSCALE)
# # img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_4/frame_000150.jpg", cv.IMREAD_GRAYSCALE)
# # img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_3/frame_000350.jpg", cv.IMREAD_GRAYSCALE)
# # img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_2/frame_000100.jpg", cv.IMREAD_GRAYSCALE)  # Hard
# # img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_2/frame_000175.jpg", cv.IMREAD_GRAYSCALE)  # Hard
# # img2 = cv.resize(img2, (640, 640))
#
#
# print("found - {}/{}".format(len(good), MIN_MATCH_COUNT))
#
#
#
# draw_params = dict(matchColor=(0, 255, 0),  # draw matches in green color
#                    singlePointColor=None,
#                    matchesMask=matchesMask,  # draw only inliers
#                    flags=2)
# img3 = cv.drawMatches(img1, kp1, img2, kp2, good, None, **draw_params)
# plt.imshow(img3, 'gray'), plt.show()
# print("Done!")
