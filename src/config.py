from pathlib import Path


# ==========================================
# Project Paths
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "raw"
ARTIFACTS_DIR = ROOT_DIR / "artifacts" / "models"
REPORTS_DIR = ROOT_DIR / "reports"
SUBMISSIONS_DIR = ROOT_DIR / "submissions"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUBMISSION_PATH = DATA_DIR / "sample_submission.csv"


# ==========================================
# Training Configuration
# ==========================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5


# ==========================================
# Dataset Targets
# ==========================================

ID_COLUMN = "id"

REGRESSION_TARGET = "energy_mwh"
CLASSIFICATION_TARGET = "peak_overload"

TARGET_COLUMNS = [
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET
]


# ==========================================
# Numerical Features
# ==========================================

NUMERICAL_FEATURES = [
    "floor_area_m2",
    "year_built",
    "floors",
    "occupancy_pct",
    "month",
    "avg_temp_c",
    "humidity_pct",
    "solar_panels",
    "led_lighting_pct",
    "ev_chargers"
]


# ==========================================
# Categorical Features
# ==========================================

CATEGORICAL_FEATURES = [
    "building_type",
    "city",
    "day_type",
    "hvac_type",
    "insulation"
]


# ==========================================
# Combined Input Features
# ==========================================

FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


# ==========================================
# Hackathon Leaderboard Targets
# ==========================================

BASELINE_SCORE = 60.3
TARGET_SCORE = 67.9


# ==========================================
# Feature Engineering Configuration
# ==========================================

REFERENCE_YEAR = 2026
COOLING_BASE_TEMP = 22.0