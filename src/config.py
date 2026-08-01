import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models" / "trained"
REPORTS_DIR = BASE_DIR / "reports"
ARTIFACTS_DIR = BASE_DIR / "models" / "artifacts"

TARGET_COL = "Label"

TEST_SIZE = 0.15
VAL_SIZE = 0.15
RANDOM_STATE = 42

# Metadata Identifiers
ID_COLS = [
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Timestamp",
]

# Columns requiring log1p scaling (heavy right-skewed throughput/duration features)
LOG_TRANSFORM_COLS = [
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
]

# The 8 Constant Columns Identified in EDA
CONSTANT_COLS = [
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd URG Flags",
    "CWE Flag Count",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
]

# Divide-by-Zero Throughput Metrics Identified in EDA
THROUGHPUT_COLS = ["Flow Bytes/s", "Flow Packets/s"]
print(RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, ARTIFACTS_DIR)