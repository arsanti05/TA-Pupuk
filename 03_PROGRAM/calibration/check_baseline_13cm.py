import numpy as np
import csv
from pathlib import Path

# =====================================================
# CHECK BASELINE KALIBRASI 13 CM - TA PUPUK
# =====================================================
# Fungsi:
# 1. Membaca file stereo_calib.npz
# 2. Mengecek baseline hasil kalibrasi
# 3. Membandingkan baseline hasil kalibrasi dengan baseline fisik 13 cm
# 4. Mengecek apakah ukuran checkerboard di file kalibrasi masih 25 mm atau sudah 23.5 mm
#
# Catatan:
# - Kamera TIDAK perlu terkoneksi untuk menjalankan program ini.
# - Program ini tidak membaca laporan PDF.
# - Program ini membaca hasil kalibrasi yang tersimpan di stereo_calib.npz.
# - Jika PDF tertulis 12 cm tetapi baseline hasil kalibrasi mendekati 13 cm,
#   maka yang perlu direvisi adalah laporan PDF-nya, bukan kalibrasinya.

EXPECTED_BASELINE_CM = 13.0
EXPECTED_BASELINE_M = EXPECTED_BASELINE_CM / 100.0

ACTUAL_SQUARE_SIZE_MM = 23.5

SAFE_TOLERANCE_M = 0.005      # 5 mm
WARNING_TOLERANCE_M = 0.010   # 10 mm

BASE_DIR = Path.home() / "Documents" / "TA_PUPUK"

CALIB_FILE = BASE_DIR / "02_KALIBRASI" / "stereo_calib.npz"

OUTPUT_DIR = BASE_DIR / "02_KALIBRASI" / "hasil_kalibrasi"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_TXT = OUTPUT_DIR / "baseline_check_13cm_report.txt"
REPORT_CSV = OUTPUT_DIR / "baseline_check_13cm_report.csv"


def meter_to_cm(value_m):
    return value_m * 100.0


def meter_to_mm(value_m):
    return value_m * 1000.0


def get_float_from_npz(calib, key, default=None):
    if key in calib.files:
        return float(np.array(calib[key]).squeeze())
    return default


def get_baseline_from_calibration(calib):
    if "baseline_m" in calib.files:
        return float(np.array(calib["baseline_m"]).squeeze()), "baseline_m"

    if "T" in calib.files:
        T = np.array(calib["T"]).reshape(-1)
        baseline_m = float(np.linalg.norm(T))
        return baseline_m, "norm(T)"

    return None, None


def classify_baseline(baseline_m):
    diff_m = abs(baseline_m - EXPECTED_BASELINE_M)

    if diff_m <= SAFE_TOLERANCE_M:
        return "AMAN", "Baseline hasil kalibrasi mendekati baseline fisik 13 cm."

    if diff_m <= WARNING_TOLERANCE_M:
        return "CUKUP", "Baseline masih cukup dekat, tetapi sebaiknya cek lagi pengukuran fisik dan hasil kalibrasi."

    return "TIDAK AMAN", "Baseline terlalu jauh dari 13 cm. Cek ukuran checkerboard atau ulang kalibrasi."


def classify_square_size(stored_square_size_mm):
    if stored_square_size_mm is None:
        return "TIDAK TERDETEKSI", "File kalibrasi tidak menyimpan square_size_mm."

    diff = abs(stored_square_size_mm - ACTUAL_SQUARE_SIZE_MM)

    if diff <= 0.1:
        return "AMAN", "Ukuran checkerboard di file kalibrasi sudah sesuai dengan ukuran asli."

    return "PERLU ULANG KALIBRASI", (
        f"File kalibrasi memakai square_size_mm = {stored_square_size_mm:.3f} mm, "
        f"sedangkan ukuran asli = {ACTUAL_SQUARE_SIZE_MM:.3f} mm."
    )


def save_reports(rows, text_lines):
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(text_lines))

    with open(REPORT_CSV, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["parameter", "value", "unit", "note"])
        writer.writerows(rows)


def main():
    print("==========================================")
    print("CHECK BASELINE KALIBRASI 13 CM - TA PUPUK")
    print("==========================================")
    print("")

    if not CALIB_FILE.exists():
        print("File stereo_calib.npz tidak ditemukan.")
        print(f"Cek lokasi: {CALIB_FILE}")
        return

    calib = np.load(str(CALIB_FILE))

    baseline_m, baseline_source = get_baseline_from_calibration(calib)

    if baseline_m is None:
        print("Baseline tidak ditemukan.")
        print("File kalibrasi harus memiliki key baseline_m atau T.")
        return

    stored_square_size_mm = get_float_from_npz(calib, "square_size_mm", None)

    ret_left = get_float_from_npz(calib, "ret_left", None)
    ret_right = get_float_from_npz(calib, "ret_right", None)
    ret_stereo = get_float_from_npz(calib, "ret_stereo", None)

    image_width = get_float_from_npz(calib, "image_width", None)
    image_height = get_float_from_npz(calib, "image_height", None)

    baseline_status, baseline_note = classify_baseline(baseline_m)
    square_status, square_note = classify_square_size(stored_square_size_mm)

    diff_from_13_m = baseline_m - EXPECTED_BASELINE_M
    diff_from_13_cm = meter_to_cm(diff_from_13_m)
    diff_from_13_mm = meter_to_mm(diff_from_13_m)

    diff_from_12_m = baseline_m - 0.12
    diff_from_12_cm = meter_to_cm(diff_from_12_m)

    corrected_baseline_m = None
    corrected_note = ""

    if stored_square_size_mm is not None and stored_square_size_mm > 0:
        corrected_baseline_m = baseline_m * (ACTUAL_SQUARE_SIZE_MM / stored_square_size_mm)
        corrected_note = (
            "Estimasi baseline jika diskalakan ulang berdasarkan ukuran checkerboard asli. "
            "Ini hanya diagnosis, bukan pengganti kalibrasi ulang."
        )

    print("File kalibrasi ditemukan:")
    print(CALIB_FILE)
    print("")

    print("==========================================")
    print("DATA KALIBRASI")
    print("==========================================")
    print(f"Sumber baseline          : {baseline_source}")
    print(f"Baseline hasil kalibrasi : {baseline_m:.6f} m")
    print(f"Baseline hasil kalibrasi : {meter_to_cm(baseline_m):.3f} cm")
    print(f"Baseline fisik target    : {EXPECTED_BASELINE_M:.6f} m")
    print(f"Baseline fisik target    : {EXPECTED_BASELINE_CM:.3f} cm")
    print(f"Selisih dari 13 cm       : {diff_from_13_cm:+.3f} cm ({diff_from_13_mm:+.2f} mm)")
    print(f"Selisih dari 12 cm       : {diff_from_12_cm:+.3f} cm")
    print("")

    if stored_square_size_mm is not None:
        print(f"Square size di kalibrasi : {stored_square_size_mm:.3f} mm")
    else:
        print("Square size di kalibrasi : tidak ditemukan")

    print(f"Square size asli         : {ACTUAL_SQUARE_SIZE_MM:.3f} mm")
    print("")

    if corrected_baseline_m is not None:
        print("==========================================")
        print("DIAGNOSIS SKALA CHECKERBOARD")
        print("==========================================")
        print(f"Baseline tersimpan       : {meter_to_cm(baseline_m):.3f} cm")
        print(f"Baseline koreksi skala   : {meter_to_cm(corrected_baseline_m):.3f} cm")
        print("Catatan                  :")
        print(corrected_note)
        print("")

    print("==========================================")
    print("STATUS")
    print("==========================================")
    print(f"Status baseline          : {baseline_status}")
    print(f"Catatan baseline         : {baseline_note}")
    print("")
    print(f"Status checkerboard      : {square_status}")
    print(f"Catatan checkerboard     : {square_note}")
    print("")

    if baseline_status == "AMAN" and square_status == "AMAN":
        final_status = "AMAN UNTUK LANJUT"
        final_recommendation = (
            "Kalibrasi aman. Jika laporan PDF masih menulis baseline 12 cm, "
            "revisi laporan menjadi 13 cm."
        )
    elif square_status != "AMAN":
        final_status = "ULANG KALIBRASI DENGAN SQUARE_SIZE_MM = 23.5"
        final_recommendation = (
            "Jalankan ulang stereo_calibration.py setelah mengubah SQUARE_SIZE_MM menjadi 23.5. "
            "Kamera tidak perlu terkoneksi jika gambar checkerboard lama masih ada dan kamera tidak bergeser."
        )
    elif baseline_status == "CUKUP":
        final_status = "CUKUP, TAPI CEK ULANG FISIK"
        final_recommendation = (
            "Baseline cukup dekat dengan 13 cm. Ukur ulang jarak antar kamera secara fisik, "
            "lalu pastikan hasil check_calibration_result.py tetap BAGUS."
        )
    else:
        final_status = "BELUM AMAN"
        final_recommendation = (
            "Baseline hasil kalibrasi terlalu jauh dari 13 cm. "
            "Cek ulang ukuran checkerboard, pasangan gambar, dan posisi kamera. "
            "Jika perlu ambil ulang checkerboard dan kalibrasi ulang."
        )

    print(f"FINAL STATUS             : {final_status}")
    print(f"REKOMENDASI              : {final_recommendation}")
    print("")

    rows = [
        ["calib_file", str(CALIB_FILE), "-", "file kalibrasi yang dicek"],
        ["baseline_source", baseline_source, "-", "sumber baseline"],
        ["baseline_result", f"{baseline_m:.9f}", "m", "baseline hasil kalibrasi"],
        ["baseline_result", f"{meter_to_cm(baseline_m):.6f}", "cm", "baseline hasil kalibrasi"],
        ["expected_baseline", f"{EXPECTED_BASELINE_M:.9f}", "m", "baseline fisik target"],
        ["expected_baseline", f"{EXPECTED_BASELINE_CM:.6f}", "cm", "baseline fisik target"],
        ["difference_from_13cm", f"{diff_from_13_cm:.6f}", "cm", "selisih dari baseline 13 cm"],
        ["difference_from_13cm", f"{diff_from_13_mm:.6f}", "mm", "selisih dari baseline 13 cm"],
        ["difference_from_12cm", f"{diff_from_12_cm:.6f}", "cm", "selisih dari baseline 12 cm"],
        ["stored_square_size", "" if stored_square_size_mm is None else f"{stored_square_size_mm:.6f}", "mm", "ukuran checkerboard di file kalibrasi"],
        ["actual_square_size", f"{ACTUAL_SQUARE_SIZE_MM:.6f}", "mm", "ukuran checkerboard asli"],
        ["baseline_status", baseline_status, "-", baseline_note],
        ["checkerboard_status", square_status, "-", square_note],
        ["final_status", final_status, "-", final_recommendation],
    ]

    if corrected_baseline_m is not None:
        rows.append([
            "corrected_baseline_estimate",
            f"{meter_to_cm(corrected_baseline_m):.6f}",
            "cm",
            corrected_note
        ])

    if ret_left is not None:
        rows.append(["ret_left", f"{ret_left:.9f}", "px", "RMS kamera kiri"])
    if ret_right is not None:
        rows.append(["ret_right", f"{ret_right:.9f}", "px", "RMS kamera kanan"])
    if ret_stereo is not None:
        rows.append(["ret_stereo", f"{ret_stereo:.9f}", "px", "RMS stereo calibration"])
    if image_width is not None and image_height is not None:
        rows.append(["image_size", f"{int(image_width)} x {int(image_height)}", "px", "ukuran gambar kalibrasi"])

    text_lines = [
        "CHECK BASELINE KALIBRASI 13 CM - TA PUPUK",
        "==========================================",
        f"File kalibrasi          : {CALIB_FILE}",
        f"Sumber baseline         : {baseline_source}",
        f"Baseline hasil          : {baseline_m:.6f} m",
        f"Baseline hasil          : {meter_to_cm(baseline_m):.3f} cm",
        f"Baseline target         : {EXPECTED_BASELINE_M:.6f} m",
        f"Baseline target         : {EXPECTED_BASELINE_CM:.3f} cm",
        f"Selisih dari 13 cm      : {diff_from_13_cm:+.3f} cm ({diff_from_13_mm:+.2f} mm)",
        f"Selisih dari 12 cm      : {diff_from_12_cm:+.3f} cm",
        f"Square size kalibrasi   : {'tidak ditemukan' if stored_square_size_mm is None else f'{stored_square_size_mm:.3f} mm'}",
        f"Square size asli        : {ACTUAL_SQUARE_SIZE_MM:.3f} mm",
        "",
        f"Status baseline         : {baseline_status}",
        f"Catatan baseline        : {baseline_note}",
        f"Status checkerboard     : {square_status}",
        f"Catatan checkerboard    : {square_note}",
        "",
        f"FINAL STATUS            : {final_status}",
        f"REKOMENDASI             : {final_recommendation}",
    ]

    if corrected_baseline_m is not None:
        text_lines.extend([
            "",
            "DIAGNOSIS SKALA CHECKERBOARD",
            "==========================================",
            f"Baseline tersimpan      : {meter_to_cm(baseline_m):.3f} cm",
            f"Baseline koreksi skala  : {meter_to_cm(corrected_baseline_m):.3f} cm",
            corrected_note,
        ])

    save_reports(rows, text_lines)

    print("==========================================")
    print("REPORT DISIMPAN")
    print("==========================================")
    print(f"TXT : {REPORT_TXT}")
    print(f"CSV : {REPORT_CSV}")
    print("")


if __name__ == "__main__":
    main()
