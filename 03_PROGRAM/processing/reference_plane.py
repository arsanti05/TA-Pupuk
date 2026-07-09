"""
Reference Plane Estimation Module

Input :
    Point Cloud

Output :
    Plane Model
"""
import numpy as np
import open3d as o3d
from pathlib import Path
print("REFERENCE PLANE FILE BERHASIL DIBACA")

# ==========================================================
# FIT REFERENCE PLANE
# ==========================================================

def fit_reference_plane(
    pcd,
    distance_threshold=0.001,
    ransac_n=3,
    num_iterations=300
):
    """
    Mengestimasi bidang conveyor menggunakan RANSAC.

    Parameters
    ----------
    pcd : open3d.geometry.PointCloud

    distance_threshold : float
        Threshold RANSAC (meter)

    ransac_n : int

    num_iterations : int

    Returns
    -------
    plane_model : tuple
        (a,b,c,d)

    plane_cloud : PointCloud

    outlier_cloud : PointCloud
    """

    if len(pcd.points) == 0:
        raise ValueError("Point cloud kosong.")

    plane_model, inliers = pcd.segment_plane(
        distance_threshold=distance_threshold,
        ransac_n=ransac_n,
        num_iterations=num_iterations
    )
    plane_model = np.asarray(
        plane_model,
        dtype=np.float64
    )

    # Pastikan normal selalu menghadap kamera

    if plane_model[2] < 0:
        plane_model = -plane_model
        
    if len(inliers) == 0:
        raise RuntimeError(
            "Reference plane gagal ditemukan."
        )

    plane_cloud = pcd.select_by_index(inliers)

    outlier_cloud = pcd.select_by_index(
        inliers,
        invert=True
    )

    return plane_model, plane_cloud, outlier_cloud


# ==========================================================
# SAVE PLANE
# ==========================================================

def save_plane(
    plane_model,
    filename
):

    filename = Path(filename)

    filename.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        filename,
        np.asarray(plane_model)
    )


# ==========================================================
# LOAD PLANE
# ==========================================================

def load_plane(filename):

    filename = Path(filename)

    if not filename.exists():
        raise FileNotFoundError(
            f"Reference plane tidak ditemukan: {filename}"
        )

    plane = np.load(filename)

    if plane.shape != (4,):
        raise ValueError(
            "Format reference plane tidak valid."
        )

    return plane

# ==========================================================
# SEGMENT OBJECT FROM SAVED PLANE
# ==========================================================

def segment_object_from_plane(
    pcd,
    plane_model,
    height_threshold=0.01
):
    """
    Memisahkan objek dari conveyor menggunakan
    reference plane yang sudah disimpan.

    Parameters
    ----------
    pcd : open3d.geometry.PointCloud

    plane_model : ndarray
        (a,b,c,d)

    height_threshold : float
        Jarak minimum titik terhadap plane.

    Returns
    -------
    plane_cloud : PointCloud

    object_cloud : PointCloud
    """

    points = np.asarray(pcd.points)

    if len(points) == 0:
        raise ValueError(
            "Point cloud kosong."
        )

    plane_model = np.asarray(
        plane_model,
        dtype=np.float64
    )

    if plane_model[2] < 0:
        plane_model = -plane_model

    a, b, c, d = plane_model

    distance = (
        a * points[:, 0] +
        b * points[:, 1] +
        c * points[:, 2] +
        d
    )

    distance /= np.sqrt(
        a*a +
        b*b +
        c*c
    )
    print("="*60)
    print("PLANE MODEL :", plane_model)
    print("Normal Z    :", c)
    print("Distance Min:", np.min(distance))
    print("Distance Max:", np.max(distance))
    print("="*60)

    plane_index = np.where(
        np.abs(distance) <= height_threshold
    )[0]

    object_index = np.where(
        distance > height_threshold
    )[0]

    plane_cloud = pcd.select_by_index(
        plane_index
    )

    object_cloud = pcd.select_by_index(
        object_index
    )

    return plane_cloud, object_cloud

# ==========================================================
# VISUALIZATION
# ==========================================================

def colorize_plane(
    plane_cloud,
    object_cloud
):

    plane_cloud.paint_uniform_color(

        [0,1,0]

    )

    object_cloud.paint_uniform_color(

        [1,0,0]

    )

    return plane_cloud, object_cloud


# ==========================================================
# SHOW
# ==========================================================

def visualize_plane(
    plane_cloud,
    object_cloud
):

    o3d.visualization.draw_geometries(

        [

            plane_cloud,

            object_cloud

        ]

    )
print("VERSI BARU REFERENCE PLANE")
print("ADA SEGMENT =", "segment_object_from_plane" in globals())
print("SEGMENT ADA =", "segment_object_from_plane" in globals())
