from pathlib import Path

# =====================================================
# PROJECT ROOT
# =====================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# =====================================================
# DATASET
# =====================================================
DATA_RAW = PROJECT_ROOT / "02_DATA_RAW"

CHECKERBOARD_LEFT = DATA_RAW / "checkerboard" / "left"
CHECKERBOARD_RIGHT = DATA_RAW / "checkerboard" / "right"

EMPTY_LEFT = DATA_RAW / "empty_belt" / "left"
EMPTY_RIGHT = DATA_RAW / "empty_belt" / "right"

PUPUK_LEFT = DATA_RAW / "pupuk_test" / "left"
PUPUK_RIGHT = DATA_RAW / "pupuk_test" / "right"

VIDEO_STEREO = DATA_RAW / "video_stereo"

# =====================================================
# PROGRAM
# =====================================================
PROGRAM = PROJECT_ROOT / "03_PROGRAM"
CALIBRATION = PROGRAM / "calibration"

CALIB_FILE = CALIBRATION / "stereo_calib.npz"

PROCESSING = PROGRAM / "processing"

SGBM_CONFIG_FILE = PROCESSING / "sgbm_config.json"

REFERENCE_PLANE_FILE = CALIBRATION / "reference_plane.npy"

# =====================================================
# RESULT
# =====================================================
RESULT = PROJECT_ROOT / "05_HASIL"

CAMERA_TEST_DIR = RESULT / "camera_test"
VALIDATION_DIR = RESULT / "validation"
DISPARITY_DIR = RESULT / "disparity_map"
DEPTH_DIR = RESULT / "depth_map"
POINTCLOUD_DIR = RESULT / "point_cloud"
CSV_DIR = RESULT / "csv"
EXCEL_DIR = RESULT / "excel"
GRAPH_DIR = RESULT / "grafik"

# =====================================================
# LOG
# =====================================================
LOG = PROJECT_ROOT / "06_LOG"

LOG_PROGRAM = LOG / "log_program"
LOG_ERROR = LOG / "log_error"
LOG_TEST = LOG / "log_pengujian"

# =====================================================
# EXPORT
# =====================================================
EXPORT = PROJECT_ROOT / "07_EXPORT"

EXPORT_IMAGE = EXPORT / "gambar_bab4"
EXPORT_TABLE = EXPORT / "tabel_bab4"

# =====================================================
# CAMERA
# =====================================================
LEFT_CAMERA = 0
RIGHT_CAMERA = 1
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
VIDEO_FPS = 30

# =====================================================
# ROI CONVEYOR
# =====================================================

ROI_X = 220
ROI_Y = 180

ROI_WIDTH = 850
ROI_HEIGHT = 320

GRID_SIZE = 0.005
VOXEL_SIZE = 0.005
NB_NEIGHBORS = 20
STD_RATIO = 2.0

# =====================================================
# FILE FORMAT
# =====================================================

IMAGE_FORMAT = ".png"

POINTCLOUD_FORMAT = ".ply"

# =====================================================
# VOLUME
# =====================================================
MIN_HEIGHT = 0.0
MIN_POINTS_THRESHOLD = 20
MIN_HEIGHT = 0.0

# =====================================================
# FILTER DEPTH (Batas jarak pandang kamera)
# =====================================================
MAX_DEPTH_DISTANCE = -0.05  # Benda terdekat (misal: 5 cm)
MIN_DEPTH_DISTANCE = -0.50  # Benda terjauh (misal: 20 cm)

# =====================================================
# AUTO CREATE DIRECTORY
# =====================================================
folders = [
    CHECKERBOARD_LEFT,
    CHECKERBOARD_RIGHT,
    EMPTY_LEFT,
    EMPTY_RIGHT,
    PUPUK_LEFT,
    PUPUK_RIGHT,
    VIDEO_STEREO,

    CAMERA_TEST_DIR,
    VALIDATION_DIR,
    DISPARITY_DIR,
    DEPTH_DIR,
    POINTCLOUD_DIR,
    CSV_DIR,
    EXCEL_DIR,
    GRAPH_DIR,

    LOG_PROGRAM,
    LOG_ERROR,
    LOG_TEST,

    EXPORT_IMAGE,
    EXPORT_TABLE,
]

for folder in folders:
    folder.mkdir(parents=True, exist_ok=True)
