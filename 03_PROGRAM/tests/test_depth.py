import cv2
import numpy as np


# ==========================================================
# CREATE DEPTH
# ==========================================================

def create_depth(disparity, Q):
    """
    Mengubah disparity menjadi koordinat 3D menggunakan
    matriks reprojection Q.

    Parameter
    ---------
    disparity : np.ndarray
        Disparity hasil StereoSGBM.

    Q : np.ndarray
        Reprojection Matrix hasil stereo calibration.

    Return
    ------
    depth_map : np.ndarray
        Nilai Z (meter).

    points_3D : np.ndarray
        Koordinat 3D (X,Y,Z).
    """

    # ----------------------------------------------
    # Reproject disparity menjadi koordinat 3D
    # ----------------------------------------------

    if disparity is None:
        raise ValueError("Disparity tidak boleh None.")

    if Q is None:
        raise ValueError("Matrix Q tidak boleh None.")

    points_3D = cv2.reprojectImageTo3D(
        disparity,
        Q
    )

    # ----------------------------------------------
    # Ambil koordinat Z
    # ----------------------------------------------

    depth_map = points_3D[:, :, 2]

    # ----------------------------------------------
    # Hilangkan nilai tidak valid
    # ----------------------------------------------

    depth_map[np.isinf(depth_map)] = 0

    depth_map[np.isnan(depth_map)] = 0

    depth_map[depth_map < 0] = 0

    return depth_map, points_3D


# ==========================================================
# VISUALIZATION
# ==========================================================

def normalize_depth(depth_map):

    depth_vis = cv2.normalize(

        depth_map,

        None,

        0,

        255,

        cv2.NORM_MINMAX

    )

    depth_vis = np.uint8(depth_vis)

    depth_vis = cv2.applyColorMap(

        depth_vis,

        cv2.COLORMAP_TURBO

    )

    return depth_vis
