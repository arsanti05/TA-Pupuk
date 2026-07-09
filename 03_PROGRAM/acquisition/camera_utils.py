import cv2
import time


def configure_camera(cap, width, height, fps=30):

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    print("=" * 40)
    print("Camera Configuration")
    print("=" * 40)

    print("Requested Width  :", width)
    print("Requested Height :", height)
    print("Requested FPS    :", fps)

    print()

    print("Actual Width     :", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    print("Actual Height    :", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print("Actual FPS       :", cap.get(cv2.CAP_PROP_FPS))

    print("=" * 40)

def open_camera(index, width, height, fps=30):

    print(f"Membuka kamera index {index} ...")

    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)

    if not cap.isOpened():
        raise RuntimeError(
            f"Kamera {index} gagal dibuka."
        )

    configure_camera(
        cap,
        width,
        height,
        fps
    )

    time.sleep(0.5)

    ret, frame = cap.read()

    if not ret or frame is None:
        cap.release()
        raise RuntimeError(
            f"Kamera {index} terbuka tetapi frame gagal dibaca."
        )

    print(
        f"Kamera {index} berhasil "
        f"({frame.shape[1]} x {frame.shape[0]})"
    )

    return cap
