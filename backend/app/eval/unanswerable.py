"""Trap questions: plausible, specific questions the documents do NOT answer.

Most RAG evaluations only ask answerable questions, so they never measure the failure
companies fear most: a confident, invented answer. Here every setup also gets questions
whose correct response is "I don't know"."""

import hashlib
import json
import re

from app.core.llm import LLMClient, LLMError
from app.eval.metrics import normalize
from app.eval.schemas import Document, EvalItem
from app.rag.chunker import chunk_documents
from app.rag.retrievers import BM25Retriever

UNANSWERABLE_SYSTEM = (
    "You write trap questions for testing a document question-answering system. Each question "
    "must sound specific and realistic for these documents (same topics, same kind of detail), "
    "but the documents must NOT contain the answer. Never ask about something the text states."
)

_STOP = {"the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are", "be", "must", "can",
         "with", "by", "at", "from", "what", "how", "many", "much", "which", "who", "when", "does", "do"}


def _id(question: str) -> str:
    return "u-" + hashlib.sha1(question.encode()).hexdigest()[:9]


def _content_words(text: str) -> set[str]:
    return {w for w in normalize(text).split() if w not in _STOP and len(w) > 2}


def _looks_answerable(question: str, retriever: BM25Retriever, threshold: float = 0.75) -> bool:
    """Drop a candidate whose content words are almost all in one retrieved chunk:
    the documents probably do answer it after all."""
    words = _content_words(question)
    if not words:
        return True
    for chunk, _ in retriever.search(question, 3):
        if len(words & _content_words(chunk.text)) / len(words) >= threshold:
            return True
    return False


def _excerpts(documents: list[Document], budget: int = 6000) -> str:
    per_doc = max(400, budget // max(1, len(documents)))
    parts = [f"[{d.id}]\n{d.text[:per_doc]}" for d in documents]
    return "\n\n".join(parts)[:budget]


def _too_similar(question: str, existing: list[str], threshold: float = 0.6) -> bool:
    q = _content_words(question)
    for e in existing:
        ew = _content_words(e)
        if q and ew and len(q & ew) / len(q | ew) >= threshold:
            return True
    return False


def generate_unanswerable_llm(
    documents: list[Document], llm: LLMClient, n: int, avoid: list[str] | None = None
) -> list[EvalItem]:
    if n <= 0 or not documents:
        return []
    user = (
        f"Documents:\n{_excerpts(documents)}\n\nWrite {n + 3} trap questions. For each, give the id of the "
        "document it is closest to and one short reason the documents don't answer it. Reply with ONLY a "
        'JSON list like [{"question": "...", "doc_id": "...", "why": "..."}].'
    )
    try:
        text = llm.chat(UNANSWERABLE_SYSTEM, user).text
    except LLMError:
        return []
    start, end = text.find("["), text.rfind("]")
    try:
        rows = json.loads(text[start : end + 1]) if start != -1 and end > start else []
    except json.JSONDecodeError:
        rows = []

    retriever = BM25Retriever()
    retriever.index(chunk_documents(documents, 80, 20))
    ids = [d.id for d in documents]
    seen = list(avoid or [])
    out: list[EvalItem] = []
    for i, row in enumerate(rows if isinstance(rows, list) else []):
        q = str(row.get("question", "")).strip() if isinstance(row, dict) else ""
        if len(q.split()) < 4 or _too_similar(q, seen) or _looks_answerable(q, retriever):
            continue
        doc_id = row.get("doc_id") if row.get("doc_id") in ids else ids[i % len(ids)]
        seen.append(q)
        out.append(EvalItem(id=_id(q), doc_id=doc_id, question=q, reference_answer="", source_passage="",
                            answerable=False, why_unanswerable=str(row.get("why", ""))[:200]))
        if len(out) == n:
            break
    return out


FICTIONAL_NAMES = ["Orion", "Nimbus", "Halcyon", "Quasar", "Meridian", "Vantage"]


def generate_unanswerable_heuristic(answerable: list[EvalItem], n: int) -> list[EvalItem]:
    """Offline fallback: take a real fill-in-the-blank sentence and swap a named system or
    role for one that doesn't exist ("through the Bastion gateway" -> "through the Orion
    gateway"). It reads naturally, and the documents cannot answer it."""
    out: list[EvalItem] = []
    for item in answerable:
        if len(out) >= n:
            break
        if "_____" not in item.question:
            continue
        body = item.question.split("Fill in the blank:", 1)[-1].strip()
        words = body.split()
        # A capitalised name that isn't the first word of the sentence (Bastion, Keyring, Pulse...).
        # Skip words next to the blank: swapping those changes the answer, not the subject.
        target = next(
            (w.strip(".,;:") for i, w in enumerate(words) if i > 0
             and re.fullmatch(r"[A-Z][a-z]{3,}[.,;:]?", w)
             and "_____" not in words[i - 1] and (i + 1 >= len(words) or "_____" not in words[i + 1])),
            None,
        )
        if not target:
            continue
        fake = FICTIONAL_NAMES[len(out) % len(FICTIONAL_NAMES)]
        q = "Fill in the blank: " + re.sub(rf"\b{re.escape(target)}\b", fake, body, count=1)
        out.append(EvalItem(
            id=_id(q), doc_id=item.doc_id, question=q, reference_answer="", source_passage="",
            answerable=False, why_unanswerable=f"The documents mention '{target}', not '{fake}'.",
        ))
    return out
