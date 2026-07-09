import cv2
import json
import time
import numpy as np

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from acquisition.camera_utils import open_camera

from project_config.config import (
    VIDEO_STEREO,
    DISPARITY_DIR,
    DEPTH_DIR,
    POINTCLOUD_DIR,
    CALIB_FILE,
    SGBM_CONFIG_FILE,
    LEFT_CAMERA,
    RIGHT_CAMERA,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    VIDEO_FPS,
)

from processing.disparity import create_disparity

# ==========================================================
# LOAD CALIBRATION
# ==========================================================

if not CALIB_FILE.exists():

    raise FileNotFoundError(
        f"\nCalibration file tidak ditemukan\n{CALIB_FILE}"
    )

calib = np.load(CALIB_FILE)

mapLx = calib["mapLx"]

mapLy = calib["mapLy"]

mapRx = calib["mapRx"]

mapRy = calib["mapRy"]

Q = calib["Q"]

baseline = calib["baseline_m"]

image_width = calib["image_width"]

image_height = calib["image_height"]

print("="*60)
print("Calibration Loaded Successfully")
print("="*60)

# ==========================================================
# LOAD SGBM CONFIG
# ==========================================================

if not SGBM_CONFIG_FILE.exists():

    raise FileNotFoundError(
        "\nsgbm_config.json belum ada.\nJalankan stereo_sgbm_tuner.py dahulu."
    )

with open(SGBM_CONFIG_FILE, "r") as f:

    cfg = json.load(f)

print("=" * 60)
print("StereoSGBM Config Loaded Successfully")
print("=" * 60)

# ==========================================================
# CREATE SGBM
# ==========================================================

blockSize = int(cfg["blockSize"])

if blockSize % 2 == 0:

    blockSize += 1

stereo = cv2.StereoSGBM_create(

    minDisparity=int(cfg["minDisparity"]),

    numDisparities=int(cfg["numDisparities"]),

    blockSize=blockSize,

    P1=8 * 3 * blockSize * blockSize,

    P2=32 * 3 * blockSize * blockSize,

    disp12MaxDiff=1,

    uniquenessRatio=int(cfg["uniquenessRatio"]),

    speckleWindowSize=int(cfg["speckleWindowSize"]),

    speckleRange=int(cfg["speckleRange"]),

    preFilterCap=63,

    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY

)

print("=" * 60)
print("StereoSGBM Initialized Successfully")
print("=" * 60)

# ==========================================================
# CAMERA INITIALIZATION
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

print("=" * 60)
print("Camera Ready")
print("=" * 60)

# ==========================================================
# SESSION
# ==========================================================

SESSION = time.strftime("%Y%m%d_%H%M%S")

recording = False

writer = None

last_time = time.time()

# ==========================================================
# MAIN LOOP
# ==========================================================

print("="*60)
print("StereoSGBM LIVE Started")
print("="*60)

WINDOW_NAME = "StereoSGBM LIVE"

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    WINDOW_NAME,
    1600,
    900)


while True:

    # ------------------------------------------------------
    # Capture Stereo Frame
    # ------------------------------------------------------

    retL, frameL = capL.read()
    retR, frameR = capR.read()
    
    if not retL or not retR:
        print("ERROR : Gagal membaca kamera.")
        break

    # ------------------------------------------------------
    # Rectification
    # ------------------------------------------------------
    left_rect = cv2.remap(
        frameL,
        mapLx,
        mapLy,
        cv2.INTER_LINEAR
    )

    right_rect = cv2.remap(
        frameR,
        mapRx,
        mapRy,
        cv2.INTER_LINEAR
    )

    # ------------------------------------------------------
    # Convert to Gray
    # ------------------------------------------------------
    grayL = cv2.cvtColor(
        left_rect,
        cv2.COLOR_BGR2GRAY
    )

    grayR = cv2.cvtColor(
        right_rect,
        cv2.COLOR_BGR2GRAY
    )

    # ------------------------------------------------------
    # Stereo Matching
    # ------------------------------------------------------

    disparity, disp_gray, disp_color = create_disparity(
        grayL,
        grayR,
        stereo
    )

    if np.max(disparity) == 0:

        cv2.putText(

            disp_color,
    
            "WARNING : NO DISPARITY",

            (20,70),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.8,

            (0,0,255),

            2

        )


    # ------------------------------------------------------
    # FPS
    # ------------------------------------------------------
    current_time = time.time()

    dt = current_time - last_time

    fps = 1 / dt if dt > 0 else 0

    last_time = current_time

    # ------------------------------------------------------
    # Overlay Left Camera
    # ------------------------------------------------------
    cv2.putText(

        left_rect,

        f"FPS : {fps:.2f}",

        (20,30),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.7,

        (0,255,0),

        2

    )

    cv2.putText(

        left_rect,

        f"Session : {SESSION}",

        (20,60),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.6,

        (255,255,0),

        2

    )

    cv2.putText(

        left_rect,

        "LEFT CAMERA",

        (20,90),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.6,

        (0,255,255),

        2

    )

    # ------------------------------------------------------
    # Overlay Right Camera
    # ------------------------------------------------------
    cv2.putText(

        right_rect,

        "RIGHT CAMERA",

        (20,30),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.6,

        (0,255,255),

        2

    )

    # ------------------------------------------------------
    # Recording Status
    # ------------------------------------------------------
    status = "ON" if recording else "OFF"

    color = (0,0,255) if recording else (0,255,0)

    cv2.putText(

        right_rect,

        f"REC : {status}",

        (20,60),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.7,

        color,

        2

    )

    # ------------------------------------------------------
    # Display Title
    # ------------------------------------------------------
    cv2.putText(

        disp_color,

        "DISPARITY MAP",

        (20,30),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.7,

        (255,255,255),

        2

    )

    # ------------------------------------------------------
    # Combine Display
    # ------------------------------------------------------

    top = cv2.hconcat([

        left_rect,

        right_rect

    ])


    bottom = cv2.hconcat([

        cv2.cvtColor(
            disp_gray,
            cv2.COLOR_GRAY2BGR
        ),

        disp_color

    ])

    display = cv2.vconcat([
        top,
        bottom
    ])

    # ------------------------------------------------------
    # Record Video
    # ------------------------------------------------------

    if recording and writer is not None:
        writer.write(top)

    # ------------------------------------------------------
    # Display Window
    # ------------------------------------------------------
    cv2.imshow(
        WINDOW_NAME,
        display
    )

    # ======================================================
    # ======== BAGIAN DEPTH AKAN DITAMBAHKAN DISINI =========
    # ======================================================

    # depth = create_depth(disparity, Q)

    # point_cloud = create_point_cloud(depth)

    # volume = estimate_volume(point_cloud)

    # ======================================================

    key = cv2.waitKey(1) & 0xFF

    # ==========================================================
    # KEYBOARD CONTROL
    # ==========================================================

    # ----------------------------------------------------------
    # R = START / STOP RECORDING
    # ----------------------------------------------------------
    if key == ord("r"):

        if not recording:

            timestamp = time.strftime("%Y%m%d_%H%M%S")
            
            filename = VIDEO_STEREO / f"stereo_{timestamp}.mp4"

            writer = cv2.VideoWriter(

                str(filename),

                cv2.VideoWriter_fourcc(*"mp4v"),

                VIDEO_FPS,

                (

                    top.shape[1],

                    top.shape[0]

                )

            )

            recording = True

            print("="*50)
            print("Recording Started")
            print(filename)
            print("="*50)

        else:

            recording = False

            if writer is not None:

                writer.release()

                writer = None

            print("="*50)
            print("Recording Stopped")
            print("="*50)

    # ----------------------------------------------------------
    # S = SAVE DISPARITY
    # ----------------------------------------------------------
    elif key == ord("s"):

        timestamp = time.strftime("%Y%m%d_%H%M%S")

        # ==========================================
        # Save Color Disparity (Visualisasi)
        # ==========================================
        png_file = DISPARITY_DIR / f"disparity_{timestamp}.png"

        cv2.imwrite(
            str(png_file),
            disp_color
        )

        # ==========================================
        # Save Raw Disparity (Float32)
        # ==========================================
        npy_file = DISPARITY_DIR / f"disparity_{timestamp}.npy"

        np.save(
            str(npy_file),
            disparity
        )

        print(f"Shape : {disparity.shape}")
        print(f"Type  : {disparity.dtype}")

        print("=" * 50)
        print("Disparity Saved Successfully")
        print(f"PNG : {png_file}")
        print(f"NPY : {npy_file}")
        print("=" * 50)

    # ----------------------------------------------------------
    # C = SAVE COMBINED DISPLAY
    # ----------------------------------------------------------
    elif key == ord("c"):

        timestamp = time.strftime("%Y%m%d_%H%M%S")

        save_name = DISPARITY_DIR / f"display_{timestamp}.png"

        cv2.imwrite(

            str(save_name),

            display

        )

        print("="*50)
        print("Display Saved")
        print(save_name)
        print("="*50)

    # ----------------------------------------------------------
    # ESC or Q = EXIT
    # ----------------------------------------------------------
    elif key == 27 or key == ord("q"):
        
        print("="*50)
        print("Closing Program...")
        print("="*50)

        break

# ==============================================================
# RELEASE
# ==============================================================

print()

print("="*60)
print("Release Camera")
print("="*60)

if writer is not None:

    writer.release()

capL.release()

capR.release()

cv2.destroyAllWindows()

print()

print("="*60)
print("StereoSGBM LIVE Closed Successfully")
print("="*60)
