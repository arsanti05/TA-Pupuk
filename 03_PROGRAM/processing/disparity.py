"""
==========================================================
DISPARITY GENERATION MODULE
==========================================================
"""

import cv2
import numpy as np


def create_disparity(grayL, grayR, stereo):
    """
    Generate disparity map using StereoSGBM.
    """

    disparity = stereo.compute(
        grayL,
        grayR
    ).astype(np.float32)

    disparity /= 16.0

    disparity[disparity < 0] = 0

    disp_gray = cv2.normalize(
        disparity,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    disp_gray = disp_gray.astype(np.uint8)

    disp_color = cv2.applyColorMap(
        disp_gray,
        cv2.COLORMAP_JET
    )

    return disparity, disp_gray, disp_color
