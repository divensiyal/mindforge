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


PARAPHRASE_SYSTEM = (
    "You rewrite questions. Keep the exact meaning and the same answer; change the wording "
    "and sentence structure. Never add or remove facts."
)


def parse_string_list(text: str) -> list[str]:
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    return [s.strip() for s in data if isinstance(s, str) and s.strip()] if isinstance(data, list) else []


def augment_with_paraphrases(items: list[EvalItem], llm, n: int, concurrency: int = 4) -> list[EvalItem]:
    """Add n reworded copies of each TRAINING question (same answer).

    Fine-tuning learns a fact far more reliably when it sees it phrased several ways.
    Only call this on the training split: paraphrasing test questions would leak them."""
    from concurrent.futures import ThreadPoolExecutor

    from app.core.llm import LLMError

    if n <= 0 or not items:
        return list(items)

    def rewrite(item: EvalItem) -> list[str]:
        user = (f"Question: {item.question}\n\nWrite {n} rewordings. Reply with ONLY a JSON list of strings.")
        try:
            return parse_string_list(llm.chat(PARAPHRASE_SYSTEM, user).text)[:n]
        except LLMError:
            return []

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        rewrites = list(pool.map(rewrite, items))

    out = list(items)
    seen = {normalize(i.question) for i in items}
    for item, variants in zip(items, rewrites):
        for v in variants:
            if normalize(v) in seen:
                continue
            seen.add(normalize(v))
            out.append(item.model_copy(update={"id": f"{item.id}-p{len(out)}", "question": v}))
    return out
