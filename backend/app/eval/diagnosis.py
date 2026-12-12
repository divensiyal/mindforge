"""Root-cause diagnosis: for every answer, WHY it was right or wrong.

Uses only signals already computed (correctness, refusal, whether the retrieved context
contained the reference answer), so it costs no extra LLM calls:

  correct            right answer
  correct_refusal    trap question (documents don't answer it) and the setup said "I don't know"
  invented_answer    trap question and the setup made up an answer        -> hallucination
  retrieval_miss     the retriever never surfaced the passage with the answer
  generation_error   the answer WAS in the retrieved context, but the model got it wrong
  unneeded_refusal   the answer was in the context, but the model said "I don't know"
  knowledge_gap      no retrieval (base / fine-tuned) and the model didn't know
"""

CORRECT_THRESHOLD = 0.75

CATEGORIES = [
    "correct",
    "correct_refusal",
    "retrieval_miss",
    "generation_error",
    "unneeded_refusal",
    "knowledge_gap",
    "invented_answer",
]


def diagnose(answerable: bool, quality: float, abstained: bool, context_hit: bool | None) -> str:
    if not answerable:
        return "correct_refusal" if abstained else "invented_answer"
    if quality >= CORRECT_THRESHOLD:
        return "correct"
    if context_hit is None:
        return "knowledge_gap"
    if not context_hit:
        return "retrieval_miss"
    return "unneeded_refusal" if abstained else "generation_error"
