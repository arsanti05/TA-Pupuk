"""
==========================================================
DEPTH RECONSTRUCTION MODULE
==========================================================
"""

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

    # ----------------------------------------------
    # Mask disparity valid
    # ----------------------------------------------

    valid_mask = np.isfinite(disparity) & (disparity > 0)

    # ----------------------------------------------
    # Reproject ke 3D
    # ----------------------------------------------

    points_3D = cv2.reprojectImageTo3D(
        disparity,
        Q
    )

    points_3D = points_3D / 1000.0

    valid_mask = np.isfinite(disparity) & (disparity > 0)

    # ==========================================
    # REMOVE INVALID DEPTH
    # ==========================================

    invalid = (
        np.isnan(points_3D[:,:,2])
        |
        np.isinf(points_3D[:,:,2])
        |
        (points_3D[:,:,2] < -2.0)
        |
        (points_3D[:,:,2] > 0)
    )

    points_3D[invalid] = np.nan

    # ----------------------------------------------
    # Titik yang disparity=0 dianggap invalid
    # ----------------------------------------------

    points_3D[~valid_mask] = np.nan

    # ----------------------------------------------
    # Depth map
    # ----------------------------------------------

    depth_map = points_3D[:, :, 2].copy()

    depth_map[np.isnan(depth_map)] = 0

    depth_map[np.isinf(depth_map)] = 0

    depth_map[depth_map < 0] = 0

    valid_mask = (
        np.isfinite(points_3D[:, :, 2]) &
        (points_3D[:, :, 2] > 0)
    )

    z = points_3D[:,:,2]

    print("="*60)
    print("POINT 3D")
    print("Z min :", np.nanmin(z))
    print("Z max :", np.nanmax(z))
    print("Jumlah Z>0 :", np.count_nonzero(z>0))
    print("Jumlah Z<0 :", np.count_nonzero(z<0))
    print("="*60)
    print("=" * 50)
    print("DEPTH DEBUG")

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
