import numpy as np
from config.config import GRID_SIZE

# ==========================================================
# POINT TO PLANE DISTANCE
# ==========================================================

def point_to_plane_distance(points, plane):
    """
    Menghitung jarak setiap titik terhadap bidang conveyor.

    plane = (a,b,c,d)

    ax + by + cz + d = 0
    """

    a, b, c, d = plane

    distance = (

        a * points[:, 0] +

        b * points[:, 1] +

        c * points[:, 2] +

        d

    )

    norm = np.sqrt(a*a + b*b + c*c)

    if norm == 0:
        raise ValueError("Reference plane tidak valid.")

    distance /= norm

    return distance


# ==========================================================
# GRID INTEGRATION
# ==========================================================

def estimate_volume(

    pcd,

    plane,

    grid_size=GRID_SIZE

):

    """
    Menghitung volume pupuk menggunakan
    Grid Integration.

    Return:
        volume (m3)
    """

    if pcd is None:
        raise ValueError("Point cloud tidak boleh None.")

    if plane is None:
        raise ValueError("Reference plane tidak boleh None.")
    
    points = np.asarray(

        pcd.points

    )

    if len(points) == 0:

        return 0.0

    height = point_to_plane_distance(

        points,

        plane

    )

    valid = height > 0

    points = points[valid]

    height = height[valid]

    if len(points) == 0:

        return 0.0

    x = points[:, 0]

    y = points[:, 1]

    xmin = np.min(x)

    xmax = np.max(x)

    ymin = np.min(y)

    ymax = np.max(y)

    volume = 0.0

    xs = np.arange(

        xmin,

        xmax,

        grid_size

    )

    ys = np.arange(

        ymin,

        ymax,

        grid_size

    )

    for gx in xs:

        for gy in ys:

            mask = (

                (x >= gx)

                &

                (x < gx + grid_size)

                &

                (y >= gy)

                &

                (y < gy + grid_size)

            )

            if np.any(mask):

                h = np.max(

                    height[mask]

                )

                volume += (

                    h *

                    grid_size *

                    grid_size

                )

    return volume
