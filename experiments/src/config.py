"""Paths, classes and limits shared by the experiments."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS = PROJECT_ROOT.parent / "data" / "commits.parquet"
RAW_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models_saved"

TARGET_CLASSES = ["feat", "fix", "docs", "refactor", "test"]
CLASS_TO_IDX = {c: i for i, c in enumerate(TARGET_CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}
NUM_CLASSES = len(TARGET_CLASSES)

SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
RANDOM_SEED = 42

MAX_MESSAGE_TOKENS = 64
MAX_DIFF_TOKENS = 384
MAX_TOTAL_TOKENS = 512
