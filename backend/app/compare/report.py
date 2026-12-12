"""Markdown report for a comparison: used by the CLI, the GitHub Action (job summary)
and the dashboard's "Download report" button."""

from app.compare.engine import ComparisonResult
from app.compare.recommend import display
from app.eval.diagnosis import CATEGORIES

DIAGNOSIS_LABELS = {
    "correct": "Correct",
    "correct_refusal": "Correct refusal",
    "retrieval_miss": "Retrieval miss",
    "generation_error": "Generation error",
    "unneeded_refusal": "Unneeded refusal",
    "knowledge_gap": "Knowledge gap",
    "invented_answer": "Invented answer",
}


def _pct(x) -> str:
    return "-" if x is None else f"{x * 100:.0f}%"


def _ci(r) -> str:
    return f" ({r.quality_ci[0] * 100:.0f}–{r.quality_ci[1] * 100:.0f})" if len(r.quality_ci) == 2 else ""


def to_markdown(result: ComparisonResult, gate_lines: list[str] | None = None) -> str:
    rec = result.recommendation
    order = {s.system_name: i for i, s in enumerate(rec.ranking)}
    reports = sorted(result.reports, key=lambda r: order.get(r.system_name, 99))
    traps = sum(not i.answerable for i in result.items)
    lines = [
        "# MindForge report",
        "",
        f"**Recommendation: use {display(rec.winner)}**",
        "",
        *[f"- {r}" for r in rec.reasons],
        "",
        f"{len(result.items) - traps} answerable questions + {traps} trap questions the documents can't answer · "
        f"questions: {'LLM-written' if result.generation_method == 'llm' else 'fill-in-the-blank (demo)'} · "
        f"grading: {'LLM judge' if result.judged else 'word recall'} · embeddings: {result.embedder}",
        "",
        "## Results",
        "",
        "| Setup | Quality (95% CI) | Answerable correct | Trap refusals | Hallucination | Unneeded refusals | Avg latency | Cost |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in reports:
        lines.append(
            f"| {display(r.system_name)}{' ⭐' if r.system_name == rec.winner else ''} | {_pct(r.quality)}{_ci(r)} | "
            f"{_pct(r.answerable_quality)} | {_pct(r.correct_refusal_rate)} | {_pct(r.hallucination_rate)} | "
            f"{_pct(r.abstention_rate)} | {r.avg_latency_s * 1000:.0f} ms | ${r.total_cost_usd:.4f} |"
        )
    cats = [c for c in CATEGORIES if any(r.diagnosis.get(c) for r in reports)]
    lines += ["", "## Why answers failed", "", "| Setup | " + " | ".join(DIAGNOSIS_LABELS[c] for c in cats) + " |",
              "|---|" + "---|" * len(cats)]
    for r in reports:
        lines.append(f"| {display(r.system_name)} | " + " | ".join(str(r.diagnosis.get(c, 0)) for c in cats) + " |")
    if result.tuning:
        t = result.tuning
        lines += ["", "## Retrieval tuning", ""]
        if t.skipped_reason:
            lines.append(f"Skipped: {t.skipped_reason}.")
        else:
            lines += [f"Tuned on {t.dev_questions} held-out questions (never the test set); cheapest config within "
                      f"{t.tolerance * 100:.0f} points of the best hit rate.", "",
                      "| Retriever | Chunk size | k | Hit rate | MRR | Context words |", "|---|---|---|---|---|---|"]
            for kind, rt in t.retrievers.items():
                b = rt.best
                lines.append(f"| {kind} | {b.chunk_size} | {b.k} | {_pct(b.hit_rate)} | {b.mrr:.2f} | {b.context_words} |")
    if gate_lines:
        lines += ["", "## Quality gate", "", *gate_lines]
    return "\n".join(lines) + "\n"
