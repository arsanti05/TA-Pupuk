import numpy as np
from scipy.stats import binned_statistic_2d
from project_config.config import GRID_SIZE

def estimate_volume(object_cloud, plane_model):
    points = np.asarray(object_cloud.points)
    
    # 1. Jika titik terlalu sedikit, langsung kembalikan 0
    if len(points) < 10:  # Batas aman minimal 10 titik
        return 0.0

    # 2. Hitung tinggi (height)
    a, b, c, d = plane_model
    height = (a * points[:, 0] + b * points[:, 1] + c * points[:, 2] + d)
    height /= np.sqrt(a*a + b*b + c*c)
    height = np.abs(height)

    valid_mask = height > 0
    points = points[valid_mask]
    height = height[valid_mask]

    if len(points) == 0:
        return 0.0

    x = points[:, 0]
    y = points[:, 1]

    xmin, xmax = np.min(x), np.max(x)
    ymin, ymax = np.min(y), np.max(y)

    # 3. Kunci perbaikan ada di sini:
    # Kita cek apakah rentang X dan Y cukup besar untuk dibuat grid
    if (xmax - xmin) < GRID_SIZE or (ymax - ymin) < GRID_SIZE:
        return 0.0

    x_bins = np.arange(xmin, xmax + GRID_SIZE, GRID_SIZE)
    y_bins = np.arange(ymin, ymax + GRID_SIZE, GRID_SIZE)

    # Cek sekali lagi apakah bins yang terbentuk valid
    if len(x_bins) < 2 or len(y_bins) < 2:
        return 0.0

    stat, _, _, _ = binned_statistic_2d(
        x, y, height, 
        statistic='max', 
        bins=[x_bins, y_bins]
    )

    valid_heights = stat[~np.isnan(stat)]

    cell_area = GRID_SIZE * GRID_SIZE
    volume = np.sum(valid_heights) * cell_area

    return volume
