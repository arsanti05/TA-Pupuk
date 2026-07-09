"""
MAIN PIPELINE (Final Clean Version)
"""

import cv2
import json
import time
import numpy as np

from acquisition.camera_utils import open_camera
from processing.disparity import create_disparity
from processing.depth import create_depth, normalize_depth
from processing.pointcloud import (
    create_point_cloud,
    downsample
)
from processing.reference_plane import (
    load_plane,
    segment_object_from_plane
)
from processing.volume import estimate_volume

from project_config.config import (
    LEFT_CAMERA,
    RIGHT_CAMERA,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    VIDEO_FPS,
    CALIB_FILE,
    SGBM_CONFIG_FILE,
    ROI_X,
    ROI_Y,
    ROI_WIDTH,
    ROI_HEIGHT,
    REFERENCE_PLANE_FILE,
    MIN_POINTS_THRESHOLD,
)

# -------------------------
# Load Calibration & Plane
# -------------------------
calib = np.load(CALIB_FILE)
mapLx, mapLy, mapRx, mapRy, Q = calib["mapLx"], calib["mapLy"], calib["mapRx"], calib["mapRy"], calib["Q"]

plane_model = load_plane(REFERENCE_PLANE_FILE)

# -------------------------
# Load SGBM config
# -------------------------
with open(SGBM_CONFIG_FILE) as f:
    cfg = json.load(f)

block = int(cfg["blockSize"])
if block % 2 == 0: block += 1

stereo = cv2.StereoSGBM_create(
    minDisparity=int(cfg["minDisparity"]),
    numDisparities=int(cfg["numDisparities"]),
    blockSize=block,
    P1=8 * 3 * block * block,
    P2=32 * 3 * block * block,
    uniquenessRatio=int(cfg["uniquenessRatio"]),
    speckleWindowSize=int(cfg["speckleWindowSize"]),
    speckleRange=int(cfg["speckleRange"]),
    disp12MaxDiff=1,
    preFilterCap=63,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
)

capL = open_camera(LEFT_CAMERA, FRAME_WIDTH, FRAME_HEIGHT, VIDEO_FPS)
capR = open_camera(RIGHT_CAMERA, FRAME_WIDTH, FRAME_HEIGHT, VIDEO_FPS)

last = time.time()
volume_history = []

while True:
    okL, frameL = capL.read()
    okR, frameR = capR.read()

    if not(okL and okR): break

    # Preprocessing
    left = cv2.remap(frameL, mapLx, mapLy, cv2.INTER_LINEAR)[ROI_Y:ROI_Y + ROI_HEIGHT, ROI_X:ROI_X + ROI_WIDTH]
    right = cv2.remap(frameR, mapRx, mapRy, cv2.INTER_LINEAR)[ROI_Y:ROI_Y + ROI_HEIGHT, ROI_X:ROI_X + ROI_WIDTH]
    
    grayL = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

    # Pipeline
    disparity, disp_gray, disp_color = create_disparity(grayL, grayR, stereo)
    depth_map, points3d = create_depth(disparity, Q)
    depth_color = normalize_depth(depth_map)
    
    pcd = create_point_cloud(points3d, left)
    pcd = downsample(pcd)

    if len(pcd.points) == 0:
        print("Peringatan: Point cloud kosong, skipping frame...")
        continue # Melompati sisa loop agar tidak error
    
    plane_cloud, object_cloud = segment_object_from_plane(pcd, plane_model)

    # --- PERHITUNGAN VOLUME (DENGAN SMOOTHING) ---
    print(f"DEBUG - Jumlah titik terdeteksi: {len(object_cloud.points)}") # Kita tambahkan print ini
    
    if len(object_cloud.points) > MIN_POINTS_THRESHOLD:
        current_vol = estimate_volume(object_cloud, plane_model)
        volume_history.append(current_vol)
        if len(volume_history) > 10: volume_history.pop(0)
        volume = sum(volume_history) / len(volume_history)
        print(f"DEBUG - Volume Terhitung: {volume * 1000000:.2f} cm3") # Kita tambahkan print ini
    else:
        volume = 0.0
        volume_history = []
        print("DEBUG - Objek terlalu kecil (di bawah threshold)")

    # FPS Calculation
    now = time.time()
    fps = 1.0 / max(now - last, 1e-6)
    last = now

    # --- TAMPILAN GUI ---
    # Volume (cm3)
    cv2.putText(
        depth_color,
        f"Volume : {volume * 1000000:.2f} cm3", 
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (255, 255, 255), 2
    )

    # FPS
    cv2.putText(
        depth_color,
        f"FPS : {fps:.2f}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (255, 255, 255), 2
    )

    # Concatenate & Show
    top = cv2.hconcat([left, right])
    bottom = cv2.hconcat([disp_color, depth_color])
    display = cv2.vconcat([top, bottom])
    display = cv2.resize(display, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    
    cv2.imshow("MAIN PIPELINE", display)

    if cv2.waitKey(1) & 0xFF in [27, ord("q")]:
        break

capL.release()
capR.release()
cv2.destroyAllWindows()
