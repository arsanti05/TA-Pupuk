import cv2
import time
import csv
from pathlib import Path

# =====================================================
# SETTING TEST
# =====================================================
MAX_CAMERA_INDEX = 10

WIDTH = 1280
HEIGHT = 720
FPS = 30

BASE_DIR = Path.home() / "Documents" / "TA_PUPUK"
OUT_DIR = BASE_DIR / "05_HASIL" / "camera_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_RESULT = OUT_DIR / "camera_scan_result.csv"

# Backend kamera Windows
BACKENDS = [
    ("DSHOW", cv2.CAP_DSHOW),
    ("MSMF", cv2.CAP_MSMF),
    ("ANY", cv2.CAP_ANY),
]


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
# TEST SATU KAMERA
# =====================================================
def test_camera(index, backend_name, backend):
    result = {
        "index": index,
        "backend": backend_name,
        "opened": "NO",
        "read_ok": "NO",
        "actual_width": "",
        "actual_height": "",
        "actual_fps": "",
        "frame_shape": "",
        "snapshot": ""
    }

    cap = cv2.VideoCapture(index, backend)

    if not cap.isOpened():
        cap.release()
        return result

    result["opened"] = "YES"

    configure_camera(cap)

    time.sleep(0.3)

    frame = None
    read_ok = False

    for _ in range(30):
        ret, temp_frame = cap.read()

        if ret and temp_frame is not None and temp_frame.size > 0:
            frame = temp_frame
            read_ok = True
            break

        time.sleep(0.05)

    if read_ok:
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)

        result["read_ok"] = "YES"
        result["actual_width"] = actual_width
        result["actual_height"] = actual_height
        result["actual_fps"] = actual_fps
        result["frame_shape"] = str(frame.shape)

        snapshot_path = OUT_DIR / f"camera_index_{index}_{backend_name}.jpg"
        cv2.imwrite(str(snapshot_path), frame)

        result["snapshot"] = str(snapshot_path)

    cap.release()
    time.sleep(0.2)

    return result


# =====================================================
# SIMPAN HASIL KE CSV
# =====================================================
def save_csv(results):
    fieldnames = [
        "index",
        "backend",
        "opened",
        "read_ok",
        "actual_width",
        "actual_height",
        "actual_fps",
        "frame_shape",
        "snapshot"
    ]

    with open(CSV_RESULT, mode="w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


# =====================================================
# RESIZE SNAPSHOT UNTUK PREVIEW
# =====================================================
def resize_preview(frame, width=900):
    h, w = frame.shape[:2]
    ratio = width / w
    height = int(h * ratio)
    return cv2.resize(frame, (width, height))


# =====================================================
# TAMPILKAN SNAPSHOT KAMERA YANG BERHASIL
# =====================================================
def show_snapshots(results):
    working = [r for r in results if r["read_ok"] == "YES"]

    if len(working) == 0:
        print("Tidak ada kamera yang berhasil menampilkan frame.")
        return

    print("")
    print("Menampilkan snapshot kamera yang terbaca.")
    print("Tekan tombol apa saja untuk lanjut ke kamera berikutnya.")
    print("Tekan Q atau ESC untuk keluar preview.")
    print("")

    for r in working:
        img = cv2.imread(r["snapshot"])

        if img is None:
            continue

        img = resize_preview(img)

        label = f"INDEX {r['index']} | BACKEND {r['backend']} | {r['actual_width']}x{r['actual_height']}"

        cv2.rectangle(
            img,
            (0, 0),
            (img.shape[1], 50),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            img,
            label,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        cv2.imshow("Camera Scan Result", img)

        key = cv2.waitKey(0) & 0xFF

        if key == ord("q") or key == ord("Q") or key == 27:
            break

    cv2.destroyAllWindows()


# =====================================================
# PROGRAM UTAMA
# =====================================================
def main():
    print("==========================================")
    print("TEST SEMUA INPUT KAMERA")
    print("==========================================")
    print(f"Scan kamera index 0 sampai {MAX_CAMERA_INDEX}")
    print(f"Target resolusi : {WIDTH} x {HEIGHT}")
    print(f"Target FPS      : {FPS}")
    print("")

    results = []

    for index in range(MAX_CAMERA_INDEX + 1):
        print("------------------------------------------")
        print(f"TEST CAMERA INDEX {index}")
        print("------------------------------------------")

        for backend_name, backend in BACKENDS:
            print(f"Mencoba index {index} dengan backend {backend_name}...")

            result = test_camera(index, backend_name, backend)
            results.append(result)

            if result["opened"] == "YES" and result["read_ok"] == "YES":
                print("STATUS : BERHASIL")
                print(f"Index  : {result['index']}")
                print(f"Backend: {result['backend']}")
                print(f"Size   : {result['actual_width']} x {result['actual_height']}")
                print(f"FPS    : {result['actual_fps']}")
                print(f"File   : {result['snapshot']}")
            elif result["opened"] == "YES" and result["read_ok"] == "NO":
                print("STATUS : TERBUKA TAPI FRAME GAGAL DIBACA")
            else:
                print("STATUS : TIDAK TERBUKA")

            print("")

    save_csv(results)

    print("==========================================")
    print("RINGKASAN KAMERA TERBACA")
    print("==========================================")

    working = [r for r in results if r["read_ok"] == "YES"]

    if len(working) == 0:
        print("Tidak ada kamera yang berhasil terbaca.")
    else:
        for r in working:
            print(
                f"INDEX {r['index']} | BACKEND {r['backend']} | "
                f"{r['actual_width']}x{r['actual_height']} | FPS {r['actual_fps']}"
            )

    print("")
    print(f"Hasil CSV disimpan di:")
    print(CSV_RESULT)
    print("")
    print(f"Snapshot kamera disimpan di:")
    print(OUT_DIR)
    print("")

    show_snapshots(results)


if __name__ == "__main__":
    main()
