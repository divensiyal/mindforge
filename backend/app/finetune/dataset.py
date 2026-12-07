"""Turn eval items into fine-tuning data, without letting test questions leak into training.

Why this matters: if the model trains on the exact questions we later score it on,
it just memorises them and the comparison against RAG is meaningless. So we split
first, then drop any training question that is nearly identical to a test question."""

import json
import random
from pathlib import Path

from app.eval.metrics import normalize
from app.eval.schemas import EvalItem
from app.rag.pipeline import BASE_SYSTEM


def split_items(
    items: list[EvalItem], test_frac: float = 0.3, seed: int = 7
) -> tuple[list[EvalItem], list[EvalItem]]:
    """Deterministic shuffle split. Same seed -> same split, so results are reproducible."""
    if len(items) < 2:
        return list(items), []
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    n_test = min(len(items) - 1, max(1, round(len(items) * test_frac)))
    return shuffled[n_test:], shuffled[:n_test]


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def drop_leaks(train: list[EvalItem], test: list[EvalItem], threshold: float = 0.8) -> list[EvalItem]:
    """Remove training items whose question is (almost) a test question."""
    test_sets = [set(normalize(t.question).split()) for t in test]
    kept = []
    for item in train:
        q = set(normalize(item.question).split())
        if all(_jaccard(q, ts) < threshold for ts in test_sets):
            kept.append(item)
    return kept


def to_sft_records(items: list[EvalItem]) -> list[dict]:
    """Chat-format records: system + question in, reference answer out."""
    return [
        {
            "messages": [
                {"role": "system", "content": BASE_SYSTEM},
                {"role": "user", "content": it.question},
                {"role": "assistant", "content": it.reference_answer},
            ]
        }
        for it in items
    ]


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
