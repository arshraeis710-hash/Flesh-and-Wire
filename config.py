
from pathlib import Path


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"

PROCESSED_DATA_DIR = DATA_DIR / "processed"

DATASET_NAME = "tiny_genimage_v1"

DATASET_DIR = PROCESSED_DATA_DIR / DATASET_NAME

IMAGE_DIR = DATASET_DIR / "images"


# ==================================================
# 2. DATASET FILE PATHS
# ==================================================

TRAIN_CSV = DATASET_DIR / "train.csv"

VALIDATION_CSV = DATASET_DIR / "validation.csv"

TEST_CSV = DATASET_DIR / "test.csv"

MANIFEST_CSV = DATASET_DIR / "manifest.csv"

DATASET_SUMMARY = DATASET_DIR / "dataset_summary.json"


# ==================================================
# 3. CLASS CONFIGURATION
# ==================================================

CLASS_TO_IDX = {
    "Original": 0,
    "AI-generated": 1
}

IDX_TO_CLASS = {
    index: name
    for name, index in CLASS_TO_IDX.items()
}

NUM_CLASSES = len(CLASS_TO_IDX)


# ==================================================
# 4. GENERATOR CONFIGURATION
# ==================================================

GENERATOR_ID_TO_NAME = {
    0: "Real",
    1: "ADM",
    2: "BigGAN",
    3: "GLIDE",
    4: "Midjourney",
    5: "SD14",
    6: "SD15",
    7: "VQDM",
    8: "Wukong"
}


# ==================================================
# 5. COMMON MODEL CONFIGURATION
# ==================================================

IMAGE_SIZE = 224

IMAGE_CHANNELS = 3

RANDOM_SEED = 42

SUPPORTED_IMAGE_FORMATS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff"
}


# ==================================================
# 6. MODEL CONFIGURATION
# ==================================================

MODEL_NAMES = (
    "vit",
    "efficientnet"
)


# ==================================================
# 7. MODEL ARTIFACT PATHS
# ==================================================

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MODEL_ARTIFACT_DIRS = {
    "vit": ARTIFACTS_DIR / "vit",

    "efficientnet": ARTIFACTS_DIR / "efficientnet"
}

MODEL_WEIGHT_PATHS = {
    "vit": MODEL_ARTIFACT_DIRS["vit"] / "best_model.pth",

    "efficientnet": MODEL_ARTIFACT_DIRS["efficientnet"] / "best_model.pth"
}


# ==================================================
# 8. REPORT PATHS
# ==================================================

REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_REPORT_DIRS = {
    "vit": REPORTS_DIR / "vit",

    "efficientnet": REPORTS_DIR / "efficientnet"
}

MODEL_METRICS_PATHS = {
    "vit": MODEL_REPORT_DIRS["vit"] / "metrics.json",

    "efficientnet": MODEL_REPORT_DIRS["efficientnet"] / "metrics.json"
}


# ==================================================
# 9. DATASET SPLIT CONFIGURATION
# ==================================================

DATASET_SPLITS = {
    "train": TRAIN_CSV,

    "validation": VALIDATION_CSV,

    "test": TEST_CSV
}
