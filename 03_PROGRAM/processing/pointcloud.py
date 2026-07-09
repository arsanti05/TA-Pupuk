"""
Point Cloud Reconstruction Module

Input :
    depth map

Output :
    Open3D PointCloud
"""
import numpy as np
import open3d as o3d
from project_config.config import (
    VOXEL_SIZE,
    NB_NEIGHBORS,
    STD_RATIO,
    MIN_DEPTH_DISTANCE,
    MAX_DEPTH_DISTANCE
)


# ==========================================================
# CREATE POINT CLOUD
# ==========================================================

def create_point_cloud(points_3D, colors=None):
    # 1. TETAP PAKAI NUMPY (Ini yang bikin cepat)
    xyz = points_3D.reshape(-1, 3)
    valid = np.isfinite(xyz).all(axis=1)
    xyz = xyz[valid]

    # Filter jarak
    depth_mask = (xyz[:,2] > MIN_DEPTH_DISTANCE) & (xyz[:,2] < MAX_DEPTH_DISTANCE)
    xyz = xyz[depth_mask]

    if xyz.shape[0] == 0:
        # Kita buat objek kosong agar program tidak crash saat dicek len()-nya
        pcd = o3d.geometry.PointCloud()
        return pcd

    # 2. UBAH BALIK JADI OBJEK OPEN3D (Ini agar tidak error lagi)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)

    # Tambahkan warna jika ada (opsional)
    if colors is not None:
        rgb = colors.reshape(-1, 3)
        rgb = rgb[valid]
        rgb = rgb[depth_mask] # Sesuaikan mask warnanya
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
