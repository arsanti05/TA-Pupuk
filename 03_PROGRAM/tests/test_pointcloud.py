import numpy as np
import open3d as o3d
from config.config import (
    VOXEL_SIZE,
    NB_NEIGHBORS,
    STD_RATIO,
)


# ==========================================================
# CREATE POINT CLOUD
# ==========================================================

def create_point_cloud(points_3D, colors=None):
    """
    Mengubah hasil reprojectImageTo3D menjadi Open3D PointCloud.

    Parameters
    ----------
    points_3D : np.ndarray
        Output dari cv2.reprojectImageTo3D()

    colors : np.ndarray (optional)
        Citra RGB/BGR hasil rectification.

    Returns
    -------
    pcd : open3d.geometry.PointCloud
    """

    if points_3D is None:
        raise ValueError("points_3D tidak boleh None.")

    xyz = points_3D.reshape(-1, 3)

    valid = np.isfinite(xyz).all(axis=1)

    valid &= xyz[:, 2] > 0

    xyz = xyz[valid]

    if len(xyz) == 0:
        raise ValueError("Tidak ada titik 3D yang valid.")

    pcd = o3d.geometry.PointCloud()

    pcd.points = o3d.utility.Vector3dVector(xyz)

    if colors is not None:

        rgb = colors.reshape(-1, 3)

        rgb = rgb[valid]

        rgb = rgb.astype(np.float64) / 255.0

        pcd.colors = o3d.utility.Vector3dVector(rgb)

    return pcd


# ==========================================================
# REMOVE OUTLIER
# ==========================================================

def remove_outlier(pcd):

    pcd, _ = pcd.remove_statistical_outlier(

        nb_neighbors=NB_NEIGHBORS,

        std_ratio=STD_RATIO

    )

    return pcd


# ==========================================================
# VOXEL DOWNSAMPLE
# ==========================================================

def downsample(
    pcd,
    voxel_size=VOXEL_SIZE
):

    return pcd.voxel_down_sample(voxel_size)


# ==========================================================
# SAVE POINT CLOUD
# ==========================================================

def save_point_cloud(pcd, filename):

    o3d.io.write_point_cloud(

        filename,

        pcd

    )


# ==========================================================
# GET NUMBER OF POINTS
# ==========================================================

def count_points(pcd):

    return np.asarray(pcd.points).shape[0]
