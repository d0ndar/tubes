import pandas as pd
pd.set_option('future.infer_string', False)

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"

ARTIFACTS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

XLSX_FILES = sorted(DATA_DIR.glob("*.xlsx"))
SHEETS = ["НГП", "ОБС, НКТ"]

MODEL_NAME = "intfloat/multilingual-e5-small"

SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST = 0.70, 0.10, 0.20
RANDOM_SEED = 42

# Пороги из ТЗ — фиксируем ДО эксперимента
TARGET_HIT_RATE_AT_3 = 0.90
TARGET_EXTRACTION_ACCURACY = 0.90
TARGET_LATENCY_SEC = 1.0

TOP_K_CANDIDATES = 10000  # все (775), <1ms на CPU
TOP_K_RESULTS = 3

QUERIES_CSV = ARTIFACTS_DIR / "queries.csv"
CATALOG_CSV = ARTIFACTS_DIR / "catalog.csv"
EMB_NPY = ARTIFACTS_DIR / "catalog_embeddings.npy"
METRICS_JSON = ARTIFACTS_DIR / "metrics.json"
MANUAL_CSV = ARTIFACTS_DIR / "extraction_manual_check.csv"