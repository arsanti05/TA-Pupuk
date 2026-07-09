import cv2
import time
from pathlib import Path

# =====================================================
# KONFIGURASI KAMERA FINAL
# =====================================================
CAM_LEFT = 0
CAM_RIGHT = 1
BACKEND = cv2.CAP_DSHOW

# Untuk kalibrasi tidak perlu FPS tinggi
WIDTH = 1280
HEIGHT = 720
FPS = 15

# Jumlah inner corner checkerboard
CHECKERBOARD = (9, 6)

# Preview kecil agar ringan
PREVIEW_WIDTH = 640
PREVIEW_HEIGHT = 360

# =====================================================
# FOLDER PENYIMPANAN
# =====================================================
BASE_DIR = Path.home() / "Documents" / "TA_PUPUK"

LEFT_DIR = BASE_DIR / "01_DATA_RAW" / "checkerboard" / "left"
RIGHT_DIR = BASE_DIR / "01_DATA_RAW" / "checkerboard" / "right"

LEFT_DIR.mkdir(parents=True, exist_ok=True)
RIGHT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# SETTING KAMERA
# =====================================================
def configure_camera(cap):
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


# =====================================================
# BUKA KAMERA
# =====================================================
def open_camera(index, name):
    print(f"Membuka {name} index {index} dengan DSHOW...")

    cap = cv2.VideoCapture(index, BACKEND)

    if not cap.isOpened():
        print(f"{name} gagal dibuka.")
        return None

    configure_camera(cap)

    time.sleep(0.5)

    ret, frame = cap.read()

    if not ret or frame is None:
        print(f"{name} terbuka, tapi frame gagal dibaca.")
        cap.release()
        return None

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"{name} berhasil dibuka.")
    print(f"Index    : {index}")
    print(f"Resolusi : {actual_width} x {actual_height}")
    print(f"FPS      : {actual_fps}")
    print("")

    return cap


# =====================================================
# FORMAT BGR
# =====================================================
def ensure_bgr(frame):
    if frame is None:
        return None

    if len(frame.shape) == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    elif len(frame.shape) == 3 and frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    return frame


# =====================================================
# RESIZE PREVIEW
# =====================================================
def resize_preview(frame):
    frame = ensure_bgr(frame)

    frame = cv2.resize(
        frame,
        (PREVIEW_WIDTH, PREVIEW_HEIGHT),
        interpolation=cv2.INTER_AREA
    )

    return frame


# =====================================================
# NOMOR FILE OTOMATIS
# =====================================================
def get_next_number():
    files = list(LEFT_DIR.glob("calib_*_left.png"))

    numbers = []

    for file in files:
        try:
            number = int(file.stem.split("_")[1])
            numbers.append(number)
        except:
            pass

    if len(numbers) == 0:
        return 1

    return max(numbers) + 1


# =====================================================
# DETEKSI CHECKERBOARD SAAT TOMBOL S DITEKAN
# =====================================================
def detect_checkerboard(frame):
    frame = ensure_bgr(frame)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    found, corners = cv2.findChessboardCorners(
        gray,
        CHECKERBOARD,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    if found:
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001
        )

        cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            criteria
        )

    return found


# =====================================================
# SIMPAN PASANGAN GAMBAR
# =====================================================
def save_pair(frame_left, frame_right):
    number = get_next_number()

    left_path = LEFT_DIR / f"calib_{number:04d}_left.png"
    right_path = RIGHT_DIR / f"calib_{number:04d}_right.png"

    cv2.imwrite(str(left_path), frame_left)
    cv2.imwrite(str(right_path), frame_right)

    print("==========================================")
    print(f"PAIR {number:04d} BERHASIL DISIMPAN")
    print(f"LEFT  : {left_path}")
    print(f"RIGHT : {right_path}")
    print("==========================================")


# =====================================================
# LABEL PREVIEW
# =====================================================
def add_label(frame, text):
    cv2.rectangle(
        frame,
        (0, 0),
        (frame.shape[1], 45),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        text,
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2
    )

    return frame


# =====================================================
# PROGRAM UTAMA
# =====================================================
def main():
    print("==========================================")
    print("PROGRAM AKUISISI KAMERA STEREO ANTI-LAG")
    print("==========================================")
    print("")

    print("KONFIGURASI:")
    print("Backend      : DSHOW")
    print(f"Kamera kiri  : {CAM_LEFT}")
    print(f"Kamera kanan : {CAM_RIGHT}")
    print(f"Resolusi     : {WIDTH} x {HEIGHT}")
    print(f"FPS          : {FPS}")
    print("")

    cap_left = open_camera(CAM_LEFT, "KAMERA KIRI")
    cap_right = open_camera(CAM_RIGHT, "KAMERA KANAN")

    if cap_left is None or cap_right is None:
        print("Program dihentikan karena salah satu kamera gagal.")
        return

    print("TOMBOL:")
    print("[S] / [SPACE] : Cek checkerboard lalu simpan")
    print("[A]           : Paksa simpan tanpa cek checkerboard")
    print("[Q] / [ESC]   : Keluar")
    print("")

    cv2.namedWindow("Akuisisi Kamera Stereo Anti-Lag", cv2.WINDOW_NORMAL)

    while True:
        # Grab dulu agar frame kiri-kanan lebih sinkron
        cap_left.grab()
        cap_right.grab()

        ret_left, frame_left = cap_left.retrieve()
        ret_right, frame_right = cap_right.retrieve()

        if not ret_left or frame_left is None:
            print("Frame kamera kiri gagal dibaca.")
            continue

        if not ret_right or frame_right is None:
            print("Frame kamera kanan gagal dibaca.")
            continue

        raw_left = ensure_bgr(frame_left.copy())
        raw_right = ensure_bgr(frame_right.copy())

        preview_left = resize_preview(frame_left)
        preview_right = resize_preview(frame_right)

        preview_left = add_label(preview_left, "LEFT CAM 0")
        preview_right = add_label(preview_right, "RIGHT CAM 1")

        combined = cv2.hconcat([preview_left, preview_right])

        cv2.rectangle(
            combined,
            (0, combined.shape[0] - 42),
            (combined.shape[1], combined.shape[0]),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            combined,
            "S/SPACE = CEK & SAVE | A = FORCE SAVE | Q/ESC = EXIT",
            (20, combined.shape[0] - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.imshow("Akuisisi Kamera Stereo Anti-Lag", combined)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == ord("Q") or key == 27:
            print("Program dihentikan.")
            break

        elif key == ord("s") or key == ord("S") or key == 32:
            print("Mengecek checkerboard...")

            found_left = detect_checkerboard(raw_left)
            found_right = detect_checkerboard(raw_right)

            print(f"LEFT  DETECTED : {found_left}")
            print(f"RIGHT DETECTED : {found_right}")

            if found_left and found_right:
                save_pair(raw_left, raw_right)
            else:
                print("Checkerboard belum terdeteksi di kedua kamera.")
                print("Atur posisi checkerboard lalu tekan S lagi.")

        elif key == ord("a") or key == ord("A"):
            print("Force save dilakukan.")
            save_pair(raw_left, raw_right)

    cap_left.release()
    cap_right.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
