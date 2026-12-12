"""Run a candidate setup over an eval set and aggregate the results."""

import math
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from app.eval import metrics
from app.eval.diagnosis import diagnose
from app.eval.schemas import EvalItem, EvalReport, ItemScore, SystemOutput

SystemFn = Callable[[str], SystemOutput]

CONTEXT_HIT_RECALL = 0.8  # share of the reference answer's words that must appear in the context


def context_contains(contexts: list[str], reference: str) -> bool:
    return metrics.token_recall(" ".join(contexts), reference) >= CONTEXT_HIT_RECALL


def score_output(
    item: EvalItem,
    out: SystemOutput,
    price_per_1k_prompt: float = 0.0,
    price_per_1k_completion: float = 0.0,
) -> ItemScore:
    # Judge every setup against the same ground truth: the passage the question came from.
    abstained = metrics.is_abstention(out.answer)
    cost = (
        out.prompt_tokens / 1000 * price_per_1k_prompt
        + out.completion_tokens / 1000 * price_per_1k_completion
    )
    if not item.answerable:
        # Trap question: refusing is the correct answer, anything else is invented.
        right = 1.0 if abstained else 0.0
        return ItemScore(
            item_id=item.id, answer=out.answer, exact_match=right, f1=right, recall=right, quality=right,
            groundedness=right, hallucinated=not abstained, abstained=abstained, answerable=False,
            latency_s=out.latency_s, cost_usd=cost,
        )
    g = metrics.groundedness(out.answer, [item.source_passage])
    recall = 0.0 if abstained else metrics.token_recall(out.answer, item.reference_answer)
    return ItemScore(
        item_id=item.id,
        answer=out.answer,
        exact_match=metrics.exact_match(out.answer, item.reference_answer),
        f1=metrics.token_f1(out.answer, item.reference_answer),
        recall=recall,
        quality=recall,
        groundedness=g,
        hallucinated=not abstained and metrics.is_hallucinated(g),
        abstained=abstained,
        context_hit=context_contains(out.contexts, item.reference_answer) if out.contexts else None,
        latency_s=out.latency_s,
        cost_usd=cost,
    )


def bootstrap_ci(values: list[float], n_resamples: int = 1000, seed: int = 0, alpha: float = 0.05) -> list[float]:
    """Percentile bootstrap CI of the mean. Deterministic (seeded) so reports are reproducible."""
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [values[0], values[0]]
    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return [means[int(n_resamples * alpha / 2)], means[int(n_resamples * (1 - alpha / 2)) - 1]]


def _finalise(s: ItemScore) -> ItemScore:
    if not s.answerable:
        quality = 1.0 if s.abstained else 0.0
        hallucinated = not s.abstained
    else:
        # Quality: the judge's verdict when there is one, else reference recall.
        # Hallucination: once judged, "answered confidently and wrong" (the judge sees meaning,
        # so a correct paraphrase is never flagged); unjudged, the word-overlap groundedness proxy.
        quality = s.judge if s.judge is not None else s.recall
        hallucinated = (not s.abstained and s.judge == 0) if s.judge is not None else s.hallucinated
    return s.model_copy(update={
        "quality": quality,
        "hallucinated": hallucinated,
        "diagnosis": diagnose(s.answerable, quality, s.abstained, s.context_hit),
    })


def aggregate(system_name: str, scores: list[ItemScore]) -> EvalReport:
    n = len(scores)
    if n == 0:
        return EvalReport(
            system_name=system_name, n=0, exact_match=0, f1=0, groundedness=0,
            hallucination_rate=0, avg_latency_s=0, p95_latency_s=0,
            total_cost_usd=0, items=[],
        )
    scores = [_finalise(s) for s in scores]
    answerable = [s for s in scores if s.answerable]
    traps = [s for s in scores if not s.answerable]
    judged = [s.judge for s in answerable if s.judge is not None]
    latencies = sorted(s.latency_s for s in scores)
    p95 = latencies[min(n - 1, math.ceil(0.95 * n) - 1)]
    na = len(answerable) or 1
    return EvalReport(
        system_name=system_name,
        n=n,
        exact_match=sum(s.exact_match for s in scores) / n,
        f1=sum(s.f1 for s in scores) / n,
        recall=sum(s.recall for s in answerable) / na,
        judge_accuracy=sum(judged) / len(judged) if judged else None,
        quality=sum(s.quality for s in scores) / n,
        quality_source="judge" if answerable and len(judged) == len(answerable) else "recall",
        groundedness=sum(s.groundedness for s in scores) / n,
        hallucination_rate=sum(s.hallucinated for s in scores) / n,
        abstention_rate=sum(s.abstained for s in answerable) / na,
        answerable_quality=sum(s.quality for s in answerable) / na,
        unanswerable_n=len(traps),
        correct_refusal_rate=sum(s.abstained for s in traps) / len(traps) if traps else None,
        quality_ci=bootstrap_ci([s.quality for s in scores]),
        diagnosis=dict(Counter(s.diagnosis for s in scores)),
        avg_latency_s=sum(latencies) / n,
        p95_latency_s=p95,
        total_cost_usd=sum(s.cost_usd for s in scores),
        items=scores,
    )


def run_system(
    name: str,
    system: SystemFn,
    items: list[EvalItem],
    price_per_1k_prompt: float = 0.0,
    price_per_1k_completion: float = 0.0,
    concurrency: int = 1,
    on_item: Callable[[], None] | None = None,
) -> EvalReport:
    """Answer every item. concurrency > 1 overlaps network-bound LLM calls;
    each call's latency is still measured on its own."""

    def one(item: EvalItem) -> ItemScore:
        start = time.perf_counter()
        out = system(item.question)
        if not out.latency_s:
            out = out.model_copy(update={"latency_s": time.perf_counter() - start})
        score = score_output(item, out, price_per_1k_prompt, price_per_1k_completion)
        if on_item:
            on_item()
        return score

    if concurrency <= 1:
        scores = [one(i) for i in items]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            scores = list(pool.map(one, items))  # map keeps item order
    return aggregate(name, scores)
