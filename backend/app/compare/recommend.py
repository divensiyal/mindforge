"""Turn a set of eval reports into a recommendation, with evidence.

1. Normalise each metric to 0..1 across the setups (best = 1, worst = 0).
2. Weight them by the user's priorities and pick the top weighted score.
3. Paired bootstrap on per-question F1: is the winner's quality lead over the
   runner-up real, or could it be noise from a small test set?
"""

import random

from pydantic import BaseModel, Field

from app.eval.schemas import EvalReport


class Priorities(BaseModel):
    quality: float = Field(default=0.4, ge=0)  # answer correctness (LLM judge, else reference recall)
    faithfulness: float = Field(default=0.3, ge=0)  # 1 - hallucination rate
    speed: float = Field(default=0.15, ge=0)  # average latency (lower is better)
    cost: float = Field(default=0.15, ge=0)  # total cost (lower is better)


class SystemScore(BaseModel):
    system_name: str
    weighted_score: float
    components: dict[str, float]  # normalised 0..1 per priority


class Significance(BaseModel):
    versus: str
    quality_diff: float  # winner minus runner-up, on shared questions
    ci_low: float
    ci_high: float
    p_value: float  # share of resamples where the winner is not ahead
    significant: bool


class Recommendation(BaseModel):
    winner: str
    ranking: list[SystemScore]
    significance: Significance | None
    reasons: list[str]


def _normalise(values: list[float], higher_is_better: bool, min_spread: float = 1e-12) -> list[float]:
    """Gaps smaller than min_spread count as ties, so timing noise can't pick a winner."""
    lo, hi = min(values), max(values)
    if hi - lo < min_spread:
        return [1.0] * len(values)
    scaled = [(v - lo) / (hi - lo) for v in values]
    return scaled if higher_is_better else [1 - s for s in scaled]


def paired_bootstrap(
    a: EvalReport, b: EvalReport, n_resamples: int = 2000, seed: int = 0, alpha: float = 0.05
) -> Significance | None:
    b_by_id = {s.item_id: s.quality for s in b.items}
    pairs = [(s.quality, b_by_id[s.item_id]) for s in a.items if s.item_id in b_by_id]
    if len(pairs) < 2:
        return None
    diffs = [x - y for x, y in pairs]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    p = sum(m <= 0 for m in means) / n_resamples
    return Significance(
        versus=b.system_name,
        quality_diff=sum(diffs) / n,
        ci_low=means[int(n_resamples * alpha / 2)],
        ci_high=means[int(n_resamples * (1 - alpha / 2)) - 1],
        p_value=p,
        significant=p < alpha,
    )


def recommend(reports: list[EvalReport], priorities: Priorities | None = None) -> Recommendation:
    if not reports:
        raise ValueError("need at least one report")
    pr = priorities or Priorities()
    weights = {"quality": pr.quality, "faithfulness": pr.faithfulness, "speed": pr.speed, "cost": pr.cost}
    total_w = sum(weights.values()) or 1.0

    comps = {
        "quality": _normalise([r.quality for r in reports], True),
        "faithfulness": _normalise([1 - r.hallucination_rate for r in reports], True),
        "speed": _normalise([r.avg_latency_s for r in reports], False, min_spread=0.005),
        "cost": _normalise([r.total_cost_usd for r in reports], False, min_spread=1e-4),
    }
    ranking = [
        SystemScore(
            system_name=r.system_name,
            weighted_score=sum(weights[k] * comps[k][i] for k in weights) / total_w,
            components={k: comps[k][i] for k in weights},
        )
        for i, r in enumerate(reports)
    ]
    # Ties go to the higher quality, then to the earlier (simpler) setup in the list.
    by_name = {r.system_name: r for r in reports}
    ranking.sort(key=lambda s: (round(s.weighted_score, 9), by_name[s.system_name].quality), reverse=True)

    winner = by_name[ranking[0].system_name]
    sig = paired_bootstrap(winner, by_name[ranking[1].system_name]) if len(ranking) > 1 else None
    return Recommendation(
        winner=winner.system_name, ranking=ranking, significance=sig,
        reasons=_reasons(winner, reports, sig),
    )


DISPLAY = {
    "base": "Base model", "rag-bm25": "RAG (BM25)", "rag-dense": "RAG (dense)", "rag-hybrid": "RAG (hybrid)",
    "finetuned": "Fine-tuned (LoRA)", "finetuned+rag": "Fine-tuned + RAG",
}


FAILURE_TEXT = {
    "retrieval_miss": "retrieval missing the right passage",
    "generation_error": "the model misreading a passage it was given",
    "unneeded_refusal": "refusing when the answer was in the context",
    "knowledge_gap": "not knowing the fact (no retrieval)",
    "invented_answer": "inventing answers to trap questions",
}


def display(name: str) -> str:
    return DISPLAY.get(name, name)


def _how(r: EvalReport) -> str:
    return "graded correct by the LLM judge" if r.quality_source == "judge" else "contain the reference answer (word recall)"


def _reasons(winner: EvalReport, reports: list[EvalReport], sig: Significance | None) -> list[str]:
    out = [
        f"{display(winner.system_name)}: {winner.quality:.0%} of answers {_how(winner)}, "
        f"{winner.hallucination_rate:.0%} hallucinated, {winner.abstention_rate:.0%} refused."
    ]
    base = next((r for r in reports if r.system_name == "base" and r is not winner), None)
    if base:
        out.append(
            f"Against the plain base model: {(winner.quality - base.quality) * 100:+.0f} quality points, "
            f"hallucinations {base.hallucination_rate:.0%} -> {winner.hallucination_rate:.0%}, "
            f"refusals {base.abstention_rate:.0%} -> {winner.abstention_rate:.0%}."
        )
    if winner.unanswerable_n:
        traps = f"On {winner.unanswerable_n} trap questions the documents can't answer, {display(winner.system_name)} " \
                f"said \"I don't know\" {winner.correct_refusal_rate:.0%} of the time"
        worst = min((r for r in reports if r.correct_refusal_rate is not None), key=lambda r: r.correct_refusal_rate)
        if worst is not winner and (worst.correct_refusal_rate or 0) < (winner.correct_refusal_rate or 0):
            traps += f"; {display(worst.system_name)} invented answers {1 - worst.correct_refusal_rate:.0%} of the time"
        out.append(traps + ".")
    failures = {k: v for k, v in winner.diagnosis.items() if k not in ("correct", "correct_refusal")}
    if failures:
        top, count = max(failures.items(), key=lambda kv: kv[1])
        out.append(f"Its most common failure is {FAILURE_TEXT.get(top, top)} ({count} of {winner.n} questions).")
    if sig:
        if sig.significant:
            out.append(
                f"The quality lead over {display(sig.versus)} is statistically real "
                f"({sig.quality_diff * 100:+.1f} points, 95% CI {sig.ci_low * 100:+.1f} to {sig.ci_high * 100:+.1f})."
            )
        else:
            out.append(
                f"The quality gap to {display(sig.versus)} is within noise (p = {sig.p_value:.2f}); "
                "pick on cost and speed, or add more test questions."
            )
    if winner.n < 30:
        out.append(f"Only {winner.n} test questions: treat this as a first signal, not a final verdict.")
    return out
