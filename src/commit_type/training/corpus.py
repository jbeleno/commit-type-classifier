"""The commits the model learns from, and where they come from."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from commit_type.labels import LABELS

ROOT = Path(__file__).resolve().parents[3]
CORPUS = ROOT / "data" / "commits.parquet"
SHA256 = "636d21fd288da0ccca42e561d045e14cbb27f4c10883fe65b3d091b4a56633b0"


def load(path: Path = CORPUS) -> pd.DataFrame:
    """Read the corpus, refusing a file that is not the one behind the published figures."""
    with path.open("rb") as file:
        found = hashlib.file_digest(file, "sha256").hexdigest()
    if found != SHA256:
        raise ValueError(f"{path} is not the published corpus (sha256 {found})")
    return pd.read_parquet(path)


def answers(corpus: pd.DataFrame) -> np.ndarray:
    """Position in ``LABELS`` of the type each author declared."""
    position = {label: i for i, label in enumerate(LABELS)}
    return corpus["label"].map(position).to_numpy(dtype=np.int64)
