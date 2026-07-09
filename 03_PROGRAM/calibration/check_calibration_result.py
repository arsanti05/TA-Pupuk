import cv2
import numpy as np
import re
import csv
from pathlib import Path

# =====================================================
# CHECK HASIL STEREO CALIBRATION - TA PUPUK
# =====================================================
# Program ini mengecek apakah hasil rectification sudah rapi.
# Kamera tidak perlu terkoneksi karena program membaca gambar checkerboard yang sudah tersimpan.

# =====================================================
# FOLDER
# =====================================================
BASE_DIR = Path.home() / "Documents" / "TA_PUPUK"

CALIB_FILE = BASE_DIR / "02_KALIBRASI" / "stereo_calib.npz"

LEFT_DIR = BASE_DIR / "01_DATA_RAW" / "checkerboard" / "left"
RIGHT_DIR = BASE_DIR / "01_DATA_RAW" / "checkerboard" / "right"

OUTPUT_DIR = BASE_DIR / "02_KALIBRASI" / "hasil_kalibrasi"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_IMAGE = OUTPUT_DIR / "verification_rectified_best.jpg"
REPORT_CSV = OUTPUT_DIR / "rectification_check_report.csv"
SUMMARY_TXT = OUTPUT_DIR / "rectification_check_summary.txt"


# =====================================================
# UTILITAS
# =====================================================
def extract_number(path, side):
    pattern = rf"calib_(\d+)_{side}"
    match = re.search(pattern, path.stem)
    if match:
        return int(match.group(1))
    return None


def collect_pairs():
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


def detect_checkerboard(image, checkerboard):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    found, corners = cv2.findChessboardCorners(
        gray,
        checkerboard,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    if found:
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001
        )
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

    return found, corners


def draw_horizontal_lines(image, step=40):
    output = image.copy()
    h, w = output.shape[:2]

    for y in range(0, h, step):
        cv2.line(output, (0, y), (w, y), (0, 255, 0), 1)

    return output


def resize_preview(image, width=1200):
    h, w = image.shape[:2]
    ratio = width / w
    height = int(h * ratio)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def save_report_csv(rows):
    with open(REPORT_CSV, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "pair_number",
            "mean_vertical_error_px",
            "max_vertical_error_px",
            "status"
        ])
        writer.writerows(rows)


def save_summary(lines):
    with open(SUMMARY_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# =====================================================
# PROGRAM UTAMA
# =====================================================
def main():
    print("==========================================")
    print("CHECK HASIL STEREO CALIBRATION - TA PUPUK")
    print("==========================================")
    print("")

    if not CALIB_FILE.exists():
        print("File stereo_calib.npz tidak ditemukan.")
        print(f"Cek lokasi: {CALIB_FILE}")
        return

    calib = np.load(str(CALIB_FILE))

    required_keys = ["mapLx", "mapLy", "mapRx", "mapRy", "Q"]

    missing = [key for key in required_keys if key not in calib.files]

    if len(missing) > 0:
        print("File kalibrasi ada, tapi isinya belum lengkap.")
        print(f"Key yang hilang: {missing}")
        return

    mapLx = calib["mapLx"]
    mapLy = calib["mapLy"]
    mapRx = calib["mapRx"]
    mapRy = calib["mapRy"]

    if "checkerboard_cols" in calib.files and "checkerboard_rows" in calib.files:
        checkerboard = (
            int(calib["checkerboard_cols"]),
            int(calib["checkerboard_rows"])
        )
    else:
        checkerboard = (9, 6)

    print("File kalibrasi ditemukan.")
    print(f"Lokasi file : {CALIB_FILE}")
    print(f"Checkerboard: {checkerboard}")

    if "square_size_mm" in calib.files:
        print(f"Square size : {float(calib['square_size_mm']):.3f} mm")

    if "ret_left" in calib.files:
        print(f"RMS kamera kiri        : {float(calib['ret_left'])}")

    if "ret_right" in calib.files:
        print(f"RMS kamera kanan       : {float(calib['ret_right'])}")

    if "ret_stereo" in calib.files:
        print(f"RMS stereo calibration : {float(calib['ret_stereo'])}")

    if "baseline_m" in calib.files:
        print(f"Baseline estimasi      : {float(calib['baseline_m']):.6f} meter")

    if "image_width" in calib.files and "image_height" in calib.files:
        print(f"Image size kalibrasi   : {int(calib['image_width'])} x {int(calib['image_height'])}")

    print("")

    pairs = collect_pairs()

    if len(pairs) == 0:
        print("Tidak ada pasangan gambar checkerboard.")
        return

    print(f"Jumlah pasangan gambar ditemukan: {len(pairs)}")
    print("Mencari pasangan terbaik untuk verifikasi rectification...")
    print("")

    best_result = None
    report_rows = []

    for number, left_path, right_path in pairs:
        left_img = cv2.imread(str(left_path))
        right_img = cv2.imread(str(right_path))

        if left_img is None or right_img is None:
            report_rows.append([number, "", "", "image_read_failed"])
            continue

        left_rect = cv2.remap(left_img, mapLx, mapLy, cv2.INTER_LINEAR)
        right_rect = cv2.remap(right_img, mapRx, mapRy, cv2.INTER_LINEAR)

        found_left, corners_left = detect_checkerboard(left_rect, checkerboard)
        found_right, corners_right = detect_checkerboard(right_rect, checkerboard)

        if found_left and found_right:
            y_left = corners_left[:, 0, 1]
            y_right = corners_right[:, 0, 1]

            dy = np.abs(y_left - y_right)

            mean_dy = float(np.mean(dy))
            max_dy = float(np.max(dy))

            print(f"PAIR {number:04d} | mean vertical error: {mean_dy:.3f} px | max: {max_dy:.3f} px")

            report_rows.append([number, f"{mean_dy:.6f}", f"{max_dy:.6f}", "valid"])

            if best_result is None or mean_dy < best_result["mean_dy"]:
                best_result = {
                    "number": number,
                    "mean_dy": mean_dy,
                    "max_dy": max_dy,
                    "left_rect": left_rect,
                    "right_rect": right_rect
                }
        else:
            status = f"left={found_left}, right={found_right}"
            report_rows.append([number, "", "", status])

    save_report_csv(report_rows)

    print("")

    if best_result is None:
        print("Checkerboard tidak terdeteksi pada gambar hasil rectification.")
        print("Cek manual file hasil kalibrasi atau ulang data checkerboard.")
        return

    combined = cv2.hconcat([best_result["left_rect"], best_result["right_rect"]])
    combined = draw_horizontal_lines(combined)

    text = (
        f"PAIR {best_result['number']:04d} | "
        f"mean dy = {best_result['mean_dy']:.3f}px | "
        f"max dy = {best_result['max_dy']:.3f}px"
    )

    cv2.rectangle(combined, (0, 0), (combined.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(
        combined,
        text,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    cv2.imwrite(str(OUTPUT_IMAGE), combined)

    if best_result["mean_dy"] < 1.0:
        status_final = "BAGUS"
        note = "Kamera sudah terkalibrasi dan rectification sudah rapi."
    elif best_result["mean_dy"] < 2.0:
        status_final = "CUKUP"
        note = "Kalibrasi masih bisa dipakai, tetapi cek visual garis horizontal."
    else:
        status_final = "KURANG BAGUS"
        note = "Sebaiknya ulang kalibrasi dengan gambar checkerboard yang lebih baik."

    lines = [
        "HASIL VERIFIKASI RECTIFICATION",
        "==========================================",
        f"Best pair              : {best_result['number']:04d}",
        f"Mean vertical error    : {best_result['mean_dy']:.3f} pixel",
        f"Max vertical error     : {best_result['max_dy']:.3f} pixel",
        f"Output image           : {OUTPUT_IMAGE}",
        f"Report CSV             : {REPORT_CSV}",
        f"STATUS                 : {status_final}",
        note,
    ]
    save_summary(lines)

    print("==========================================")
    print("HASIL VERIFIKASI")
    print("==========================================")
    for line in lines[2:]:
        print(line)

    print("")
    print(f"STATUS: {status_final}")
    print(note)
    print("")
    print("Tekan tombol apa saja pada window gambar untuk keluar.")

    preview = resize_preview(combined)
    cv2.imshow("Verification Rectified Result", preview)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
