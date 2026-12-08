"""Answer-quality metrics. Pure functions, no model calls, so scoring is
deterministic and cheap enough to run on every candidate setup."""

import re
import string
from collections import Counter

_ARTICLES = {"a", "an", "the"}
_STOPWORDS = _ARTICLES | {
    "is", "are", "was", "were", "be", "been", "of", "to", "in", "on", "for",
    "and", "or", "it", "its", "that", "this", "with", "as", "by", "at", "from",
}
_PUNCT = set(string.punctuation)


def normalize(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in _PUNCT)
    tokens = [t for t in text.split() if t not in _ARTICLES]
    return " ".join(tokens)


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize(prediction) == normalize(reference))


def token_f1(prediction: str, reference: str) -> float:
    pred = normalize(prediction).split()
    ref = normalize(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def groundedness(answer: str, contexts: list[str]) -> float:
    """Share of the answer's content words that appear in the supplied context.

    A cheap proxy for faithfulness: an answer whose key words are nowhere in
    the retrieved/source text is likely invented. For setups with no context
    (base model, fine-tuned only) pass the item's source passage so every
    setup is judged against the same ground truth.
    """
    words = [w for w in normalize(answer).split() if w not in _STOPWORDS]
    if not words:
        return 1.0
    context_words = set(re.findall(r"\w+", normalize(" ".join(contexts))))
    hits = sum(1 for w in words if w in context_words)
    return hits / len(words)


_ABSTAIN = ("dont know", "do not know", "not in context", "cannot answer", "cant answer", "unknown")


def is_abstention(answer: str) -> bool:
    """Declining to answer is safe behaviour, not a hallucination, so it is tracked separately."""
    norm = normalize(answer).replace("the ", "")
    return not norm or any(p in norm for p in _ABSTAIN)


def is_hallucinated(score: float, threshold: float = 0.5) -> bool:
    return score < threshold
