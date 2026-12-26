"""Write the table of the LLMs asked to choose the type."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import MODELS_DIR

SUMMARY = MODELS_DIR / "reports" / "llm_classify" / "_summary.csv"
OUT = MODELS_DIR / "reports" / "llm_classify" / "comparison.md"


def main() -> int:
    if not SUMMARY.exists():
        print(f"missing {SUMMARY}", file=sys.stderr)
        return 1
    df = pd.read_csv(SUMMARY)
    df = df.drop_duplicates(subset=["model", "strategy", "sample_kind"], keep="last")
    df = df.sort_values("accuracy", ascending=False).reset_index(drop=True)

    pretty = df[["model", "strategy", "sample_kind", "n", "accuracy", "macro_f1",
                 "weighted_f1", "parse_failure_rate", "latency_ms_p50"]].copy()
    pretty["accuracy"] = (pretty["accuracy"] * 100).round(2).astype(str) + "%"
    pretty["macro_f1"] = pretty["macro_f1"].round(4)
    pretty["weighted_f1"] = pretty["weighted_f1"].round(4)
    pretty["parse_failure_rate"] = (pretty["parse_failure_rate"] * 100).round(1).astype(str) + "%"
    pretty["latency_ms_p50"] = pretty["latency_ms_p50"].round(0).astype(int)
    pretty.columns = ["model", "strategy", "sample", "n", "accuracy", "macro_F1",
                      "weighted_F1", "parse fail", "p50 ms"]
    leader = pretty.to_markdown(index=False)

    out = f"""# LLMs asked to choose the type

Each LLM reads the message and the diff of the same {int(df["n"].max())} test commits, drawn as they come, and
answers one of `feat`, `fix`, `docs`, `refactor`, `test`. Temperature 0, seed 42.

{leader}

How they compare with TF-IDF on those same commits, alone and voting: [ensembles.md](ensembles.md).
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(out)
    print(out)
    print(f"\n→ wrote {OUT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
