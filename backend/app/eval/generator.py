"""Synthetic eval-set generation: turn raw documents into question/answer pairs,
each tied to the passage it came from."""

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from app.core.llm import LLMClient
from app.eval.documents import split_passages
from app.eval.schemas import Document, EvalItem, Passage

SYSTEM_PROMPT = (
    "You write evaluation questions for a document question-answering system. "
    "Given a passage, write questions that can be answered ONLY from the passage. "
    "Answers must be short (a phrase or one sentence) and copied or closely "
    "paraphrased from the passage. Do not write questions that need outside knowledge."
)


def _user_prompt(passage: Passage, n: int) -> str:
    return (
        f"Passage:\n{passage.text}\n\n"
        f"Write {n} question(s). Reply with ONLY a JSON list like "
        '[{"question": "...", "answer": "..."}].'
    )


def parse_qa_json(text: str) -> list[dict]:
    """Pull a JSON list out of a model reply, tolerating code fences and chatter."""
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    out = []
    for row in data if isinstance(data, list) else []:
        if isinstance(row, dict) and row.get("question") and row.get("answer"):
            out.append({"question": str(row["question"]).strip(), "answer": str(row["answer"]).strip()})
    return out


def _item_id(doc_id: str, question: str) -> str:
    return hashlib.sha1(f"{doc_id}|{question}".encode()).hexdigest()[:10]


def count_passages(documents: list[Document]) -> int:
    return sum(len(split_passages(d)) for d in documents)


def generate_with_llm(
    documents: list[Document],
    llm: LLMClient,
    per_passage: int = 2,
    concurrency: int = 1,
    on_passage: Callable[[], None] | None = None,
) -> list[EvalItem]:
    jobs = [(doc, passage) for doc in documents for passage in split_passages(doc)]

    def ask(job: tuple[Document, Passage]) -> str:
        reply = llm.chat(SYSTEM_PROMPT, _user_prompt(job[1], per_passage)).text
        if on_passage:
            on_passage()
        return reply

    if concurrency > 1:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            replies = list(pool.map(ask, jobs))
    else:
        replies = [ask(j) for j in jobs]

    items: list[EvalItem] = []
    seen: set[str] = set()
    for (doc, passage), reply in zip(jobs, replies):
        for qa in parse_qa_json(reply):
            # Drop answers the passage does not support: bad eval items poison every score.
            if qa["answer"].lower() not in passage.text.lower() and not _mostly_in(qa["answer"], passage.text):
                continue
            item_id = _item_id(doc.id, qa["question"])
            if item_id in seen:
                continue
            seen.add(item_id)
            items.append(
                EvalItem(
                    id=item_id,
                    doc_id=doc.id,
                    question=qa["question"],
                    reference_answer=qa["answer"],
                    source_passage=passage.text,
                )
            )
    return items


def _mostly_in(answer: str, passage: str, threshold: float = 0.7) -> bool:
    words = re.findall(r"\w+", answer.lower())
    if not words:
        return False
    pw = set(re.findall(r"\w+", passage.lower()))
    return sum(w in pw for w in words) / len(words) >= threshold


def generate_heuristic(documents: list[Document], per_passage: int = 2) -> list[EvalItem]:
    """Offline fallback for demos and tests when no LLM is configured.

    Picks sentences containing a number or capitalised term and asks the reader
    to fill in the blank. Lower quality than LLM generation, but deterministic.
    """
    items: list[EvalItem] = []
    for doc in documents:
        for passage in split_passages(doc):
            made = 0
            body = "\n".join(ln for ln in passage.text.splitlines() if not ln.lstrip().startswith("#"))
            for sentence in re.split(r"(?<=[.!?])\s+", body):
                sentence = sentence.strip()
                if made >= per_passage:
                    break
                match = re.search(r"\b(\d[\d,.]*|[A-Z][a-zA-Z]{3,})\b", sentence[1:])
                if not match or len(sentence.split()) < 6:
                    continue
                answer = match.group(1)
                blanked = sentence[1:].replace(answer, "_____", 1)
                question = f"Fill in the blank: {sentence[0]}{blanked}"
                items.append(
                    EvalItem(
                        id=_item_id(doc.id, question),
                        doc_id=doc.id,
                        question=question,
                        reference_answer=answer,
                        source_passage=passage.text,
                    )
                )
                made += 1
    return items
