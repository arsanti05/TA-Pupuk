"""
CREATE REFERENCE PLANE

Program ini dijalankan SATU KALI saat conveyor kosong.
Hasilnya berupa reference_plane.npy yang akan dipakai
oleh main.py saat realtime.
"""

import cv2
import json
import numpy as np
    
from acquisition.camera_utils import open_camera

from processing.disparity import create_disparity
from processing.depth import create_depth
from processing.pointcloud import (
    create_point_cloud,
    downsample,
)
from processing.reference_plane import (
    fit_reference_plane,
    save_plane,
)

from project_config.config import (
    LEFT_CAMERA,
    RIGHT_CAMERA,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    VIDEO_FPS,
    CALIB_FILE,
    SGBM_CONFIG_FILE,
    REFERENCE_PLANE_FILE,

    ROI_X,
    ROI_Y,
    ROI_WIDTH,
    ROI_HEIGHT,
)

# ==========================================================
# LOAD CALIBRATION
# ==========================================================

calib = np.load(CALIB_FILE)

mapLx = calib["mapLx"]
mapLy = calib["mapLy"]

mapRx = calib["mapRx"]
mapRy = calib["mapRy"]

Q = calib["Q"]

# ==========================================================
# LOAD SGBM
# ==========================================================

with open(SGBM_CONFIG_FILE) as f:
    cfg = json.load(f)

block = int(cfg["blockSize"])

if block % 2 == 0:
    block += 1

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

# ==========================================================
# CAMERA
# ==========================================================

capL = open_camera(
    LEFT_CAMERA,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    VIDEO_FPS
)

capR = open_camera(
    RIGHT_CAMERA,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    VIDEO_FPS
)

print("\n====================================")
print("Tekan SPACE saat conveyor kosong")
print("====================================")

while True:

    okL, frameL = capL.read()
    okR, frameR = capR.read()

    if not (okL and okR):
        continue

    left = cv2.remap(frameL, mapLx, mapLy, cv2.INTER_LINEAR)
    right = cv2.remap(frameR, mapRx, mapRy, cv2.INTER_LINEAR)

    left = left[
        ROI_Y:ROI_Y+ROI_HEIGHT,
        ROI_X:ROI_X+ROI_WIDTH
    ]

    right = right[
        ROI_Y:ROI_Y+ROI_HEIGHT,
        ROI_X:ROI_X+ROI_WIDTH
    ]

    preview = cv2.hconcat([left, right])

    preview = cv2.resize(
        preview,
        None,
        fx=0.7,
        fy=0.7
    )

    cv2.imshow(
        "Reference Plane Preview",
        preview
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord(" "):

        grayL = cv2.cvtColor(
            left,
            cv2.COLOR_BGR2GRAY
        )

        grayR = cv2.cvtColor(
            right,
            cv2.COLOR_BGR2GRAY
        )

        disparity, _, _ = create_disparity(
            grayL,
            grayR,
            stereo
        )

        depth_map, points3d = create_depth(
            disparity,
            Q
        )

        pcd = create_point_cloud(
            points3d,
            left
        )

        pcd = downsample(pcd)

        plane_model, plane_cloud, object_cloud = fit_reference_plane(
            pcd
        )

        save_plane(
            plane_model,
            REFERENCE_PLANE_FILE
        )

        print("\nReference Plane berhasil disimpan.")
        print(plane_model)

        break

capL.release()
capR.release()

cv2.destroyAllWindows()
