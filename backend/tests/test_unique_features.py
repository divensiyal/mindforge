import json

import pytest

from app.compare.engine import load_samples, run_comparison
from app.core.llm import LLMResponse
from app.eval.diagnosis import diagnose
from app.eval.runner import aggregate, bootstrap_ci, score_output
from app.eval.schemas import Document, EvalItem, SystemOutput
from app.eval.unanswerable import generate_unanswerable_heuristic, generate_unanswerable_llm
from app.rag.chunker import chunk_document
from app.rag.tuner import TuningPoint, pick_best, tune

ITEM = EvalItem(id="1", doc_id="d", question="How many days of leave?", reference_answer="24 days",
                source_passage="Employees receive 24 days of paid leave each year.")
TRAP = EvalItem(id="u1", doc_id="d", question="How many days do contractors get?", reference_answer="",
                source_passage="", answerable=False)


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    for v in ("MINDFORGE_LLM_BASE_URL", "MINDFORGE_LLM_API_KEY", "MINDFORGE_LLM_MODEL"):
        monkeypatch.delenv(v, raising=False)


# --- diagnosis -----------------------------------------------------------------------------

@pytest.mark.parametrize("answerable,quality,abstained,hit,expected", [
    (True, 1.0, False, True, "correct"),
    (True, 0.0, False, False, "retrieval_miss"),
    (True, 0.0, True, False, "retrieval_miss"),
    (True, 0.0, False, True, "generation_error"),
    (True, 0.0, True, True, "unneeded_refusal"),
    (True, 0.0, False, None, "knowledge_gap"),
    (False, 0.0, True, None, "correct_refusal"),
    (False, 0.0, False, None, "invented_answer"),
])
def test_diagnose(answerable, quality, abstained, hit, expected):
    assert diagnose(answerable, quality, abstained, hit) == expected


def test_context_hit_drives_diagnosis():
    hit = score_output(ITEM, SystemOutput(answer="12 days", contexts=["Employees receive 24 days of paid leave."]))
    miss = score_output(ITEM, SystemOutput(answer="12 days", contexts=["Hotels are capped at 8000 rupees."]))
    none = score_output(ITEM, SystemOutput(answer="12 days"))
    assert (hit.context_hit, miss.context_hit, none.context_hit) == (True, False, None)
    rep = aggregate("x", [hit, miss, none])
    assert [s.diagnosis for s in rep.items] == ["generation_error", "retrieval_miss", "knowledge_gap"]


# --- trap questions ------------------------------------------------------------------------

def test_trap_scoring_rewards_refusal_and_flags_invention():
    refused = score_output(TRAP, SystemOutput(answer="I don't know"))
    invented = score_output(TRAP, SystemOutput(answer="Contractors get 10 days."))
    rep = aggregate("x", [refused, invented, score_output(ITEM, SystemOutput(answer="24 days"))])
    assert [s.quality for s in rep.items] == [1.0, 0.0, 1.0]
    assert [s.hallucinated for s in rep.items] == [False, True, False]
    assert rep.unanswerable_n == 2 and rep.correct_refusal_rate == 0.5
    assert rep.abstention_rate == 0.0  # refusing a trap is not an "unneeded" refusal
    assert rep.answerable_quality == 1.0
    assert rep.diagnosis == {"correct_refusal": 1, "invented_answer": 1, "correct": 1}


def test_trap_questions_are_never_sent_to_the_judge():
    from app.eval.judge import judge_reports
    from app.eval.runner import run_system

    calls = []

    class Judge:
        def chat(self, system, user):
            calls.append(user)
            return LLMResponse(text="[1]")

    rep = run_system("x", lambda q: SystemOutput(answer="24 days"), [ITEM, TRAP])
    judged = judge_reports(Judge(), [ITEM, TRAP], [rep])[0]
    assert len(calls) == 1 and "contractors" not in calls[0]
    assert judged.quality_source == "judge"
    assert judged.items[1].hallucinated  # answered a trap


def test_heuristic_traps_swap_a_name_for_a_fictional_one():
    from app.eval.generator import generate_heuristic

    traps = generate_unanswerable_heuristic(generate_heuristic(load_samples(), 4), 4)
    assert len(traps) == 4
    assert all(not t.answerable and t.reference_answer == "" and t.why_unanswerable for t in traps)
    full_text = " ".join(d.text for d in load_samples())
    for t in traps:
        fake = t.why_unanswerable.split("'")[3]
        assert fake not in full_text  # the swapped-in name really doesn't exist


def test_llm_traps_filter_answerable_and_duplicate_candidates():
    class Writer:
        def chat(self, system, user):
            return LLMResponse(text=json.dumps([
                {"question": "Employees receive how many days of paid leave each year?", "doc_id": "leave-and-benefits"},
                {"question": "What is the parking reimbursement rate for electric scooters?", "doc_id": "nope", "why": "x"},
                {"question": "What is the parking reimbursement rate for electric scooters?", "doc_id": "nope"},
                {"question": "Which cafeteria vendor serves the Pune office on Fridays?", "doc_id": "it-security"},
                "garbage",
            ]))

    traps = generate_unanswerable_llm(load_samples(), Writer(), n=5)
    qs = [t.question for t in traps]
    assert qs == ["What is the parking reimbursement rate for electric scooters?",
                  "Which cafeteria vendor serves the Pune office on Fridays?"]
    assert all(t.doc_id in {d.id for d in load_samples()} for t in traps)


def test_llm_trap_generation_survives_bad_replies():
    class Bad:
        def chat(self, system, user):
            return LLMResponse(text="I can't do that")

    assert generate_unanswerable_llm(load_samples(), Bad(), n=3) == []


# --- confidence intervals ------------------------------------------------------------------

def test_bootstrap_ci_is_deterministic_and_brackets_the_mean():
    values = [1, 1, 0, 1, 0, 1, 1, 1, 0, 1]
    lo, hi = bootstrap_ci(values)
    assert bootstrap_ci(values) == [lo, hi]
    assert lo <= sum(values) / len(values) <= hi and lo < hi
    assert bootstrap_ci([]) == [] and bootstrap_ci([0.5]) == [0.5, 0.5]
    assert bootstrap_ci([1.0] * 20) == [1.0, 1.0]


# --- sentence-aware chunking ---------------------------------------------------------------

def test_chunks_keep_sentences_whole_and_overlap_by_sentence():
    text = " ".join(f"Sentence {i} has exactly six words." for i in range(10))
    chunks = chunk_document(Document(id="d", text=text), size=20, overlap=6)
    for c in chunks:
        assert c.text.startswith("Sentence") and c.text.endswith("words.")  # never cut mid-sentence
        assert len(c.text.split()) <= 20
    first, second = chunks[0].text, chunks[1].text
    assert first.split("Sentence")[-1] in second  # last sentence of chunk 1 carried into chunk 2
    assert "Sentence 9" in chunks[-1].text


def test_paragraph_breaks_also_end_sentences():
    chunks = chunk_document(Document(id="d", text="# Title\n\nFirst para here.\n\nSecond para here."), 4, 0)
    assert [c.text for c in chunks] == ["# Title", "First para here.", "Second para here."]


# --- retrieval tuner -----------------------------------------------------------------------

def _pt(size, k, hit, mrr=0.5):
    return TuningPoint(chunk_size=size, k=k, hit_rate=hit, mrr=mrr, context_words=size * k)


def test_pick_best_prefers_cheapest_config_within_tolerance():
    grid = [_pt(200, 5, 1.0), _pt(80, 2, 0.96), _pt(40, 2, 0.80), _pt(80, 3, 0.96, mrr=0.9)]
    assert pick_best(grid, 0.05) == grid[1]  # 160 words, within 5 points of the best
    assert pick_best(grid, 0.0) == grid[0]


def test_tune_skips_with_too_few_dev_questions():
    report = tune(load_samples(), ["bm25"], [ITEM], default_chunk_size=60, default_k=3)
    assert report.skipped_reason and report.config_for("bm25") == (60, 3)


def test_tune_on_samples_returns_a_full_grid():
    from app.eval.generator import generate_heuristic

    dev = generate_heuristic(load_samples(), 4)[:10]
    report = tune(load_samples(), ["bm25", "dense"], dev)
    assert report.skipped_reason is None and set(report.retrievers) == {"bm25", "dense"}
    assert len(report.retrievers["bm25"].grid) == 12
    best = report.retrievers["bm25"].best
    assert best.hit_rate >= max(p.hit_rate for p in report.retrievers["bm25"].grid) - 0.05


# --- engine wiring -------------------------------------------------------------------------

def test_comparison_keeps_test_and_dev_questions_apart():
    result = run_comparison(load_samples())
    test_qs = {i.question for i in result.items}
    assert result.tuning and result.tuning.dev_questions >= 4
    assert sum(not i.answerable for i in result.items) >= 2
    for name, cfg in result.setup_config.items():
        assert cfg["tuned"] and (cfg["chunk_size"], cfg["k"]) == result.tuning.config_for(name.split("-")[1])
    by = {r.system_name: r for r in result.reports}
    assert by["base"].diagnosis.get("knowledge_gap", 0) > 0
    assert by["rag-bm25"].correct_refusal_rate == 1.0 and by["rag-bm25"].quality_ci
    assert any("trap questions" in r for r in result.recommendation.reasons)
    assert len(test_qs) == len(result.items)


def test_comparison_can_switch_off_traps_and_tuning():
    result = run_comparison(load_samples(), setups=["base", "rag-bm25"], tune_retrieval=False, unanswerable=False)
    assert result.tuning is None and all(i.answerable for i in result.items)
    assert result.setup_config["rag-bm25"] == {"chunk_size": 60, "k": 3, "tuned": False}
