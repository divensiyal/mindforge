"""LLM-as-judge: is each answer correct, given the reference and the source passage?

String metrics can't tell that "Employees get twenty-four days off" is right and
"24 hours" is wrong. A judge model can. To keep it cheap, one call grades every
setup's answer to the same question at once, and identical answers are graded once."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from app.core.llm import LLMClient, LLMError
from app.eval import metrics
from app.eval.runner import aggregate
from app.eval.schemas import EvalItem, EvalReport

JUDGE_SYSTEM = (
    "You grade answers to a question about a document. An answer is CORRECT (1) if it states "
    "the same key fact as the reference answer; extra correct detail and different wording are "
    "fine. It is WRONG (0) if it contradicts the reference or the passage, misses the key fact, "
    "or declines to answer. Grade each answer independently."
)


def _prompt(item: EvalItem, answers: list[str]) -> str:
    numbered = "\n".join(f"{i + 1}. {a}" for i, a in enumerate(answers))
    return (
        f"Passage:\n{item.source_passage}\n\nQuestion: {item.question}\n"
        f"Reference answer: {item.reference_answer}\n\nAnswers to grade:\n{numbered}\n\n"
        f"Reply with ONLY a JSON list of {len(answers)} integers (1 or 0), in order."
    )


def parse_grades(text: str, n: int) -> list[float] | None:
    match = re.search(r"\[[\s\d,.]*\]", text)
    if not match:
        return None
    try:
        grades = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if len(grades) != n or any(g not in (0, 1) for g in grades):
        return None
    return [float(g) for g in grades]


def judge_item(llm: LLMClient, item: EvalItem, answers: list[str]) -> list[float | None]:
    """Grades for each answer (None if the judge reply was unusable)."""
    unique = []
    for a in answers:
        if not metrics.is_abstention(a) and a not in unique:
            unique.append(a)
    grade_of: dict[str, float | None] = {}
    if unique:
        try:
            grades = parse_grades(llm.chat(JUDGE_SYSTEM, _prompt(item, unique)).text, len(unique))
        except LLMError:
            grades = None
        grade_of = dict(zip(unique, grades or [None] * len(unique)))
    return [0.0 if metrics.is_abstention(a) else grade_of.get(a) for a in answers]


def judge_reports(
    llm: LLMClient,
    items: list[EvalItem],
    reports: list[EvalReport],
    concurrency: int = 1,
    on_item: Callable[[], None] | None = None,
) -> list[EvalReport]:
    by_report = [{s.item_id: s for s in r.items} for r in reports]
    # Trap questions (answerable=False) are graded by whether the setup refused; no judge call.
    items = [i for i in items if i.answerable]

    def grade(item: EvalItem) -> list[float | None]:
        answers = [m[item.id].answer if item.id in m else "" for m in by_report]
        out = judge_item(llm, item, answers)
        if on_item:
            on_item()
        return out

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        all_grades = list(pool.map(grade, items))

    judged = []
    for ri, r in enumerate(reports):
        grades = {item.id: g[ri] for item, g in zip(items, all_grades)}
        scores = [s.model_copy(update={"judge": grades.get(s.item_id)}) for s in r.items]
        judged.append(aggregate(r.system_name, scores))
    return judged
