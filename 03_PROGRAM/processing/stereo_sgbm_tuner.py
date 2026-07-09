
# stereo_sgbm_tuner.py
import cv2
import json
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from acquisition.camera_utils import open_camera

from project_config.config import (
    LEFT_CAMERA,
    RIGHT_CAMERA,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    CALIB_FILE,
    SGBM_CONFIG_FILE,
)

if not CALIB_FILE.exists():
    raise FileNotFoundError(
        f"File kalibrasi tidak ditemukan:\n{CALIB_FILE}"
    )
data=np.load(CALIB_FILE)
mapLx=data["mapLx"]
mapLy=data["mapLy"]

mapRx=data["mapRx"]
mapRy=data["mapRy"]

capL = open_camera(
    LEFT_CAMERA,
    FRAME_WIDTH,
    FRAME_HEIGHT
)

capR = open_camera(
    RIGHT_CAMERA,
    FRAME_WIDTH,
    FRAME_HEIGHT
)

WINDOW_NAME = "StereoSGBM Tuner"

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    WINDOW_NAME,
    1600,
    900
)

def nothing(x): pass
cv2.createTrackbar("NumDisp x16",WINDOW_NAME,8,20,nothing)
cv2.createTrackbar("BlockSize",WINDOW_NAME,5,25,nothing)
cv2.createTrackbar("Unique",WINDOW_NAME,10,50,nothing)
cv2.createTrackbar("SpeckleWin",WINDOW_NAME,100,300,nothing)
cv2.createTrackbar("SpeckleRange",WINDOW_NAME,32,100,nothing)

while True:

    okL, left = capL.read()
    okR, right = capR.read()

    if not okL or left is None:
        print("Frame kiri gagal.")
        continue

    if not okR or right is None:
        print("Frame kanan gagal.")
        continue

    if not(okL and okR): break
    left=cv2.remap(left,mapLx,mapLy,cv2.INTER_LINEAR)
    right=cv2.remap(right,mapRx,mapRy,cv2.INTER_LINEAR)
    gL=cv2.cvtColor(left,cv2.COLOR_BGR2GRAY)
    gR=cv2.cvtColor(right,cv2.COLOR_BGR2GRAY)
    print(
        cv2.getWindowProperty(
            WINDOW_NAME,
            cv2.WND_PROP_VISIBLE
        )
    )
    nd=max(16,cv2.getTrackbarPos("NumDisp x16",WINDOW_NAME)*16)
    bs=cv2.getTrackbarPos("BlockSize",WINDOW_NAME)
    if bs<3: bs=3
    if bs%2==0: bs+=1
    uq=cv2.getTrackbarPos("Unique",WINDOW_NAME)
    sw=cv2.getTrackbarPos("SpeckleWin",WINDOW_NAME)
    sr=cv2.getTrackbarPos("SpeckleRange",WINDOW_NAME)
    stereo=cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=nd,
        blockSize=bs,
        P1=8*bs*bs,
        P2=32*bs*bs,
        uniquenessRatio=uq,
        speckleWindowSize=sw,
        speckleRange=sr,
        disp12MaxDiff=1,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )
    disp=stereo.compute(gL,gR).astype(np.float32)/16
    d=cv2.normalize(disp,None,0,255,cv2.NORM_MINMAX).astype('uint8')
    color=cv2.applyColorMap(d,cv2.COLORMAP_JET)
    view = cv2.vconcat([
        cv2.hconcat([left, right]),
        cv2.hconcat([
            cv2.cvtColor(d, cv2.COLOR_GRAY2BGR),
            color
        ])
    ])
    cv2.imshow(WINDOW_NAME, view)
    k=cv2.waitKey(1)&0xFF
    if k==ord('s'):
        cfg={
            "minDisparity":0,
            "numDisparities":nd,
            "blockSize":bs,
            "uniquenessRatio":uq,
            "speckleWindowSize":sw,
            "speckleRange":sr
            }
        out = SGBM_CONFIG_FILE
        out.parent.mkdir(parents=True,exist_ok=True)
        with open(out,"w") as f: json.dump(cfg,f,indent=4)
        print("Saved",out)
    if k==ord('q'): break
capL.release(); capR.release(); cv2.destroyAllWindows()
