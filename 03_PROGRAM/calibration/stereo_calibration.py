import cv2
import numpy as np
import csv
import re
from pathlib import Path

# =====================================================
# STEREO CAMERA CALIBRATION - TA PUPUK
# =====================================================
# Catatan penting:
# 1. Kamera tidak perlu terkoneksi untuk menjalankan file ini,
#    karena program membaca gambar checkerboard yang sudah tersimpan.
# 2. Jika kamera bergeser setelah pengambilan checkerboard, ambil ulang data checkerboard.
# 3. Resolusi data checkerboard harus sama dengan resolusi data empty belt dan pupuk test.
# 4. Ukuran kotak checkerboard wajib sesuai ukuran asli.

# =====================================================
# KONFIGURASI CHECKERBOARD
# =====================================================
# Jumlah inner corner checkerboard, bukan jumlah kotak.
CHECKERBOARD = (9, 6)

# Ukuran satu kotak checkerboard dalam mm.
# Sesuaikan dengan ukuran asli. Berdasarkan info terakhir: 23.5 mm.
SQUARE_SIZE_MM = 23.5
SQUARE_SIZE_M = SQUARE_SIZE_MM / 1000.0

# Minimal jumlah pasangan valid.
MIN_VALID_PAIRS = 10

# =====================================================
# FOLDER
# =====================================================
BASE_DIR = Path.home() / "Documents" / "TA_PUPUK"

LEFT_DIR = BASE_DIR / "01_DATA_RAW" / "checkerboard" / "left"
RIGHT_DIR = BASE_DIR / "01_DATA_RAW" / "checkerboard" / "right"

CALIB_DIR = BASE_DIR / "02_KALIBRASI"
OUTPUT_DIR = CALIB_DIR / "hasil_kalibrasi"

CALIB_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CALIB_FILE = CALIB_DIR / "stereo_calib.npz"
VALID_PAIRS_CSV = OUTPUT_DIR / "valid_pairs.csv"
RECTIFIED_SAMPLE = OUTPUT_DIR / "rectified_sample.jpg"
SUMMARY_TXT = OUTPUT_DIR / "calibration_summary.txt"


# =====================================================
# UTILITAS
# =====================================================
def extract_number(path, side):
    pattern = rf"calib_(\d+)_{side}"
    match = re.search(pattern, path.stem)
    if match:
        return int(match.group(1))
    return None


def collect_image_pairs():
    left_files = {}
    right_files = {}

    for ext in ["*.png", "*.jpg", "*.jpeg"]:
        for file in LEFT_DIR.glob(ext):
            number = extract_number(file, "left")
            if number is not None:
                left_files[number] = file

        for file in RIGHT_DIR.glob(ext):
            number = extract_number(file, "right")
            if number is not None:
                right_files[number] = file

    pair_numbers = sorted(set(left_files.keys()) & set(right_files.keys()))
    return [(number, left_files[number], right_files[number]) for number in pair_numbers]


def create_object_points():
    cols, rows = CHECKERBOARD
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= SQUARE_SIZE_M
    return objp


def find_checkerboard_corners(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        + cv2.CALIB_CB_NORMALIZE_IMAGE
        + cv2.CALIB_CB_FAST_CHECK
    )

    found, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, flags)

    if found:
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001
        )
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

    return found, corners, gray


def save_corner_debug(image, corners, found, number, side):
    debug = image.copy()
    cv2.drawChessboardCorners(debug, CHECKERBOARD, corners, found)
    output_path = OUTPUT_DIR / f"corner_{side}_{number:04d}.jpg"
    cv2.imwrite(str(output_path), debug)


def save_valid_pairs_csv(valid_data):
    with open(VALID_PAIRS_CSV, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["pair_number", "left_image", "right_image", "status"])
        writer.writerows(valid_data)


def draw_horizontal_lines(image, step=40):
    output = image.copy()
    h, w = output.shape[:2]
    for y in range(0, h, step):
        cv2.line(output, (0, y), (w, y), (0, 255, 0), 1)
    return output


def save_rectified_sample(left_image, right_image, mapLx, mapLy, mapRx, mapRy):
    left_rect = cv2.remap(left_image, mapLx, mapLy, cv2.INTER_LINEAR)
    right_rect = cv2.remap(right_image, mapRx, mapRy, cv2.INTER_LINEAR)
    combined = cv2.hconcat([left_rect, right_rect])
    combined = draw_horizontal_lines(combined)
    cv2.imwrite(str(RECTIFIED_SAMPLE), combined)


def save_summary(lines):
    with open(SUMMARY_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# =====================================================
# PROGRAM UTAMA
# =====================================================
def main():
    print("==========================================")
    print("STEREO CAMERA CALIBRATION - TA PUPUK")
    print("==========================================")
    print("")

    print("Konfigurasi:")
    print(f"Checkerboard inner corner : {CHECKERBOARD}")
    print(f"Ukuran kotak checkerboard : {SQUARE_SIZE_MM} mm")
    print(f"Folder kiri               : {LEFT_DIR}")
    print(f"Folder kanan              : {RIGHT_DIR}")
    print(f"Output kalibrasi          : {CALIB_FILE}")
    print("")

    pairs = collect_image_pairs()
    print(f"Jumlah pasangan gambar ditemukan: {len(pairs)}")
    print("")

    if len(pairs) == 0:
        print("Tidak ada pasangan gambar. Cek folder checkerboard left dan right.")
        return

    objp = create_object_points()

    objpoints = []
    imgpoints_left = []
    imgpoints_right = []
    valid_data = []
    valid_pairs = []
    image_size = None

    for number, left_path, right_path in pairs:
        left_img = cv2.imread(str(left_path))
        right_img = cv2.imread(str(right_path))

        if left_img is None or right_img is None:
            print(f"PAIR {number:04d} gagal dibaca.")
            valid_data.append([number, str(left_path), str(right_path), "image_read_failed"])
            continue

        if left_img.shape[:2] != right_img.shape[:2]:
            print(f"PAIR {number:04d} ukuran kiri-kanan berbeda. Dilewati.")
            valid_data.append([number, str(left_path), str(right_path), "image_size_mismatch"])
            continue

        current_image_size = (left_img.shape[1], left_img.shape[0])

        if image_size is None:
            image_size = current_image_size
        elif current_image_size != image_size:
            print(f"PAIR {number:04d} ukuran berbeda dari pair sebelumnya. Dilewati.")
            valid_data.append([number, str(left_path), str(right_path), "different_image_size"])
            continue

        found_left, corners_left, _ = find_checkerboard_corners(left_img)
        found_right, corners_right, _ = find_checkerboard_corners(right_img)

        if found_left and found_right:
            objpoints.append(objp.copy())
            imgpoints_left.append(corners_left)
            imgpoints_right.append(corners_right)
            valid_pairs.append((number, left_img, right_img))
            valid_data.append([number, str(left_path), str(right_path), "valid"])

            save_corner_debug(left_img, corners_left, found_left, number, "left")
            save_corner_debug(right_img, corners_right, found_right, number, "right")

            print(f"PAIR {number:04d} VALID")
        else:
            status = f"left={found_left}, right={found_right}"
            valid_data.append([number, str(left_path), str(right_path), status])
            print(f"PAIR {number:04d} TIDAK VALID | {status}")

    save_valid_pairs_csv(valid_data)

    print("")
    print("==========================================")
    print("RINGKASAN DETEKSI")
    print("==========================================")
    print(f"Total pair ditemukan : {len(pairs)}")
    print(f"Pair valid           : {len(objpoints)}")
    print(f"Minimal pair valid   : {MIN_VALID_PAIRS}")
    print("")

    if len(objpoints) < MIN_VALID_PAIRS:
        print("Jumlah pair valid terlalu sedikit.")
        print("Ambil ulang gambar checkerboard sampai minimal 10 pair valid.")
        print("Idealnya 25-40 pair valid.")
        return

    print("Melakukan kalibrasi kamera kiri...")
    ret_left, mtx_left, dist_left, rvecs_left, tvecs_left = cv2.calibrateCamera(
        objpoints,
        imgpoints_left,
        image_size,
        None,
        None
    )

    print("Melakukan kalibrasi kamera kanan...")
    ret_right, mtx_right, dist_right, rvecs_right, tvecs_right = cv2.calibrateCamera(
        objpoints,
        imgpoints_right,
        image_size,
        None,
        None
    )

    print("Melakukan stereo calibration...")
    stereo_criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        1e-5
    )
    stereo_flags = cv2.CALIB_FIX_INTRINSIC

    ret_stereo, mtx_left, dist_left, mtx_right, dist_right, R, T, E, F = cv2.stereoCalibrate(
        objpoints,
        imgpoints_left,
        imgpoints_right,
        mtx_left,
        dist_left,
        mtx_right,
        dist_right,
        image_size,
        criteria=stereo_criteria,
        flags=stereo_flags
    )

    print("Melakukan stereo rectification...")
    R1, R2, P1, P2, Q, roi_left, roi_right = cv2.stereoRectify(
        mtx_left,
        dist_left,
        mtx_right,
        dist_right,
        image_size,
        R,
        T,
        alpha=0
    )

    print("Membuat undistort-rectify maps...")
    mapLx, mapLy = cv2.initUndistortRectifyMap(
        mtx_left, dist_left, R1, P1, image_size, cv2.CV_32FC1
    )
    mapRx, mapRy = cv2.initUndistortRectifyMap(
        mtx_right, dist_right, R2, P2, image_size, cv2.CV_32FC1
    )

    baseline_m = float(np.linalg.norm(T))

    print("Menyimpan hasil kalibrasi...")
    np.savez_compressed(
        str(CALIB_FILE),

        image_width=image_size[0],
        image_height=image_size[1],

        checkerboard_cols=CHECKERBOARD[0],
        checkerboard_rows=CHECKERBOARD[1],
        square_size_mm=SQUARE_SIZE_MM,
        square_size_m=SQUARE_SIZE_M,

        ret_left=ret_left,
        ret_right=ret_right,
        ret_stereo=ret_stereo,

        mtx_left=mtx_left,
        dist_left=dist_left,
        mtx_right=mtx_right,
        dist_right=dist_right,

        R=R,
        T=T,
        E=E,
        F=F,

        R1=R1,
        R2=R2,
        P1=P1,
        P2=P2,
        Q=Q,

        roi_left=roi_left,
        roi_right=roi_right,

        mapLx=mapLx,
        mapLy=mapLy,
        mapRx=mapRx,
        mapRy=mapRy,

        baseline_m=baseline_m
    )

    sample_number, sample_left, sample_right = valid_pairs[0]
    save_rectified_sample(sample_left, sample_right, mapLx, mapLy, mapRx, mapRy)

    lines = [
        "HASIL KALIBRASI STEREO CAMERA",
        "==========================================",
        f"Image size              : {image_size[0]} x {image_size[1]}",
        f"Checkerboard            : {CHECKERBOARD}",
        f"Square size             : {SQUARE_SIZE_MM} mm",
        f"Valid pairs             : {len(objpoints)}",
        f"RMS kamera kiri         : {ret_left}",
        f"RMS kamera kanan        : {ret_right}",
        f"RMS stereo calibration  : {ret_stereo}",
        f"Baseline estimasi       : {baseline_m:.6f} meter",
        f"File kalibrasi          : {CALIB_FILE}",
        f"CSV pair valid          : {VALID_PAIRS_CSV}",
        f"Contoh rectification    : {RECTIFIED_SAMPLE}",
    ]
    save_summary(lines)

    print("")
    print("==========================================")
    print("HASIL KALIBRASI")
    print("==========================================")
    for line in lines[2:]:
        print(line)

    print("")
    print("Kalibrasi selesai.")
    print("Lanjutkan dengan menjalankan check_calibration_result.py")


if __name__ == "__main__":
    main()
