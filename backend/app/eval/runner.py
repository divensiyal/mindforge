"""Run a candidate setup over an eval set and aggregate the results."""

import math
import time
from typing import Callable

from app.eval import metrics
from app.eval.schemas import EvalItem, EvalReport, ItemScore, SystemOutput

SystemFn = Callable[[str], SystemOutput]


def score_output(
    item: EvalItem,
    out: SystemOutput,
    price_per_1k_prompt: float = 0.0,
    price_per_1k_completion: float = 0.0,
) -> ItemScore:
    # Judge every setup against the same ground truth: the passage the question came from.
    abstained = metrics.is_abstention(out.answer)
    g = metrics.groundedness(out.answer, [item.source_passage])
    cost = (
        out.prompt_tokens / 1000 * price_per_1k_prompt
        + out.completion_tokens / 1000 * price_per_1k_completion
    )
    return ItemScore(
        item_id=item.id,
        answer=out.answer,
        exact_match=metrics.exact_match(out.answer, item.reference_answer),
        f1=metrics.token_f1(out.answer, item.reference_answer),
        groundedness=g,
        hallucinated=not abstained and metrics.is_hallucinated(g),
        abstained=abstained,
        latency_s=out.latency_s,
        cost_usd=cost,
    )


def aggregate(system_name: str, scores: list[ItemScore]) -> EvalReport:
    n = len(scores)
    if n == 0:
        return EvalReport(
            system_name=system_name, n=0, exact_match=0, f1=0, groundedness=0,
            hallucination_rate=0, avg_latency_s=0, p95_latency_s=0,
            total_cost_usd=0, items=[],
        )
    latencies = sorted(s.latency_s for s in scores)
    p95 = latencies[min(n - 1, math.ceil(0.95 * n) - 1)]
    return EvalReport(
        system_name=system_name,
        n=n,
        exact_match=sum(s.exact_match for s in scores) / n,
        f1=sum(s.f1 for s in scores) / n,
        groundedness=sum(s.groundedness for s in scores) / n,
        hallucination_rate=sum(s.hallucinated for s in scores) / n,
        abstention_rate=sum(s.abstained for s in scores) / n,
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
) -> EvalReport:
    scores = []
    for item in items:
        start = time.perf_counter()
        out = system(item.question)
        if not out.latency_s:
            out = out.model_copy(update={"latency_s": time.perf_counter() - start})
        scores.append(score_output(item, out, price_per_1k_prompt, price_per_1k_completion))
    return aggregate(name, scores)
