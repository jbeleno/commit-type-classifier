"""Rebuild ``data/commits.parquet`` from CommitBench.

Reads the first million rows of the training part of ``Maxscha/commitbench`` (about 750 MB,
CC BY-NC 4.0), keeps the commits whose author declared a type and takes the type out of the
message. The five types of the experiments are split in three; upkeep commits (``chore``,
``build`` and ``ci``), which came later, belong to no part.

Run:
    python -m src.data.build            # download, rebuild and compare with the published file
    python -m src.data.build --write    # the same, and replace it
    python -m src.data.build --shards train_0000.parquet train_0001.parquet ...
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

from src.config import CORPUS, RANDOM_SEED, RAW_DIR, TARGET_CLASSES
from src.data.preprocess import diff_to_text_and_features, extract_label, strip_prefix

SOURCE = "Maxscha/commitbench"
ROWS = 1_000_000
UPKEEP = {"build": "chore", "chore": "chore", "ci": "chore"}
READ = ["hash", "project", "diff_languages", "message", "diff"]
KEEP = [
    "hash", "project", "languages", "message", "diff", "files_changed", "lines_added",
    "lines_removed", "label", "split", "split_order",
]  # fmt: skip


def download() -> Path:
    from datasets import load_dataset

    target = RAW_DIR / "commitbench_first_million.parquet"
    if not target.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        rows = load_dataset(SOURCE, split="train", streaming=True).take(ROWS)
        writer = None
        for batch in rows.select_columns(READ).iter(batch_size=20_000):
            table = pa.table(batch)
            writer = writer or pq.ParquetWriter(target, table.schema)
            writer.write_table(table)
        writer.close()
    return target


def batches(shards: list[Path]) -> Iterator[pd.DataFrame]:
    left = ROWS
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=20_000, columns=READ):
            yield batch.to_pandas().head(left)
            left -= batch.num_rows
            if left <= 0:
                return


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.assign(label=raw["message"].map(extract_label).replace(UPKEEP))
    raw = raw[raw["label"].isin([*TARGET_CLASSES, "chore"])]
    facts = [diff_to_text_and_features(diff) for diff in raw["diff"]]
    raw = raw.assign(message=raw["message"].map(strip_prefix))
    raw[["diff", "files_changed", "lines_added", "lines_removed"]] = facts
    return raw[raw["message"] != ""].rename(columns={"diff_languages": "languages"})


def split(commits: pd.DataFrame) -> pd.DataFrame:
    """70/15/15 of the first five types, in the same proportion; upkeep goes last, unsplit."""
    upkeep = commits["label"] == "chore"
    commits, later = commits[~upkeep].copy(), commits[upkeep]
    train, rest = train_test_split(
        commits, train_size=0.7, random_state=RANDOM_SEED, stratify=commits["label"]
    )
    val, test = train_test_split(
        rest, train_size=0.5, random_state=RANDOM_SEED, stratify=rest["label"]
    )
    for name, part in (("train", train), ("val", val), ("test", test)):
        commits.loc[part.index, "split"] = name
        commits.loc[part.index, "split_order"] = range(len(part))
    everything = pd.concat([commits, later], ignore_index=True)
    return everything.astype({"split_order": "Int32"})[KEEP]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", nargs="+", type=Path, help="local parquet files, in order")
    parser.add_argument("--write", action="store_true", help="replace data/commits.parquet")
    args = parser.parse_args()

    found = pd.concat(map(clean, batches(args.shards or [download()])), ignore_index=True)
    corpus = split(found)
    published = pd.read_parquet(CORPUS) if CORPUS.exists() else pd.DataFrame()
    print(f"{len(corpus):,} commits; same as the published file: {corpus.equals(published)}")
    if args.write:
        corpus.to_parquet(CORPUS, index=False, compression="zstd", compression_level=19)


if __name__ == "__main__":
    main()
