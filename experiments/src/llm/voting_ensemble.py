"""Does letting the LLMs vote beat TF-IDF alone? Every line is measured on the same commits.

Reads the answers each LLM left in ``models_saved/reports/llm_classify`` and the probabilities
TF-IDF left in ``models_saved/probs``; nothing is trained and Ollama is not needed.

Run:
    python -m src.llm.voting_ensemble
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.config import MODELS_DIR, RANDOM_SEED, TARGET_CLASSES
from src.utils import load_split

REPORT_DIR = MODELS_DIR / "reports" / "llm_classify"
QWEN_3B = "qwen2.5-coder_3b__rag"
PHI = "phi3.5_3.8b-mini-instruct-q4_K_M__rag"
QWEN_1B = "qwen2.5-coder_1.5b__rag"
FALLBACK = "fix"


def vote(answers: list[list[str]], weights: list[float]) -> list[str]:
    """The answer with most weight behind it; the first voter wins a tie."""
    winners = []
    for said in zip(*answers):
        score = dict.fromkeys(said, 0.0)
        for label, weight in zip(said, weights):
            score[label] += weight
        winners.append(max(score, key=score.__getitem__))
    return winners


def llm_answers(name: str, gold: list[str]) -> list[str]:
    rows = json.loads((REPORT_DIR / f"{name}.json").read_text())["rows"]
    if [row["gold"] for row in rows] != gold:
        raise ValueError(f"{name} was measured on other commits")
    return [row["pred"] or FALLBACK for row in rows]


def paired_interval(gold: np.ndarray, one: list[str], other: list[str]) -> tuple[float, float]:
    """95 % interval of the difference in accuracy between two answers to the same commits."""
    difference = (gold == np.array(one)).astype(float) - (gold == np.array(other))
    draws = np.random.default_rng(RANDOM_SEED).choice(difference, (10_000, len(gold)))
    low, high = np.quantile(draws.mean(axis=1), [0.025, 0.975])
    return float(low), float(high)


def compare() -> pd.DataFrame:
    test = load_split("test")
    probability = np.load(MODELS_DIR / "probs" / "baseline_tfidf__test.npy")
    sample = test.assign(tfidf=np.take(TARGET_CLASSES, probability.argmax(axis=1))).sample(
        n=200, random_state=RANDOM_SEED
    )
    gold = sample["label"].tolist()
    tfidf = sample["tfidf"].tolist()
    llm = {name: llm_answers(name, gold) for name in (QWEN_3B, PHI, QWEN_1B)}
    accuracy = {name: accuracy_score(gold, said) for name, said in llm.items()}
    trio = [llm[QWEN_3B], llm[PHI], tfidf]
    weights = [accuracy[QWEN_3B], accuracy[PHI], accuracy_score(gold, tfidf)]

    candidates = {
        "TF-IDF alone": tfidf,
        "qwen2.5-coder:3b alone": llm[QWEN_3B],
        "phi3.5:3.8b alone": llm[PHI],
        "One vote each, four voters": vote([*trio, llm[QWEN_1B]], [1, 1, 1, 1]),
        "Votes weighted by accuracy, three voters": vote(trio, weights),
        "The same with TF-IDF counted twice": vote(trio, [*weights[:2], 2 * weights[2]]),
    }
    rows = []
    for name, said in candidates.items():
        low, high = paired_interval(np.array(gold), said, tfidf)
        rows.append({
            "who decides": name,
            "accuracy": accuracy_score(gold, said),
            "macro F1": f1_score(gold, said, average="macro"),
            "differs from TF-IDF": sum(a != b for a, b in zip(said, tfidf)),
            "accuracy minus TF-IDF": f"{low:+.3f} to {high:+.3f}",
        })
    return pd.DataFrame(rows)


def main() -> None:
    table = compare()
    text = table.to_markdown(index=False, floatfmt=".3f")
    print(text)
    (REPORT_DIR / "ensembles.md").write_text(
        "# Do the LLMs add anything to TF-IDF?\n\n"
        "The same 200 test commits for every line, with a 95 % interval of the difference. "
        "Written by `python -m src.llm.voting_ensemble`.\n\n" + text + "\n"
    )


if __name__ == "__main__":
    main()
