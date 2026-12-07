import json

from fastapi.testclient import TestClient

from app.core.llm import LLMResponse
from app.eval import metrics
from app.eval.documents import split_passages
from app.eval.generator import generate_heuristic, generate_with_llm, parse_qa_json
from app.eval.runner import run_system
from app.eval.schemas import Document, EvalItem, SystemOutput
from app.main import app

DOC = Document(
    id="policy",
    text=(
        "Employees receive 24 days of paid leave each year. Unused leave can be "
        "carried over for up to 6 months.\n\n"
        "Remote work requests must be approved by the Department Head before the "
        "start of each quarter."
    ),
)


class FakeLLM:
    def chat(self, system: str, user: str) -> LLMResponse:
        reply = [
            {"question": "How many days of paid leave per year?", "answer": "24 days"},
            {"question": "Who is the CEO?", "answer": "Jane Smith"},  # not in passage
        ]
        return LLMResponse(text="Sure!\n```json\n" + json.dumps(reply) + "\n```")


def test_metrics_basic():
    assert metrics.exact_match("The 24 days.", "24 days") == 1.0
    assert metrics.token_f1("24 days of leave", "24 days") > 0.6
    assert metrics.token_f1("banana", "24 days") == 0.0


def test_groundedness_flags_invented_answers():
    ctx = ["Employees receive 24 days of paid leave."]
    assert metrics.groundedness("24 days of paid leave", ctx) == 1.0
    assert metrics.is_hallucinated(metrics.groundedness("unlimited sabbatical on Mars", ctx))


def test_split_passages_packs_paragraphs():
    assert len(split_passages(DOC, max_chars=1000)) == 1
    assert len(split_passages(DOC, max_chars=150)) == 2


def test_parse_qa_json_tolerates_noise_and_garbage():
    assert parse_qa_json("no json here") == []
    assert parse_qa_json('x [{"question":"q","answer":"a"},{"bad":1}] y') == [
        {"question": "q", "answer": "a"}
    ]


def test_llm_generation_filters_unsupported_answers():
    items = generate_with_llm([DOC], FakeLLM(), per_passage=2)
    assert [i.reference_answer for i in items] == ["24 days"]
    assert items[0].source_passage.startswith("Employees")


def test_heuristic_generation_is_deterministic():
    a = generate_heuristic([DOC])
    b = generate_heuristic([DOC])
    assert a and [i.id for i in a] == [i.id for i in b]


def test_run_system_reports_quality_and_cost():
    item = EvalItem(
        id="1", doc_id="policy", question="How many days of leave?",
        reference_answer="24 days", source_passage="Employees receive 24 days of paid leave.",
    )
    good = run_system(
        "good",
        lambda q: SystemOutput(answer="24 days", latency_s=0.2, prompt_tokens=1000, completion_tokens=100),
        [item], price_per_1k_prompt=0.001, price_per_1k_completion=0.002,
    )
    bad = run_system("bad", lambda q: SystemOutput(answer="unlimited sabbatical", latency_s=0.1), [item])
    assert good.exact_match == 1.0 and good.hallucination_rate == 0.0
    assert abs(good.total_cost_usd - 0.0012) < 1e-9
    assert bad.f1 == 0.0 and bad.hallucination_rate == 1.0


def test_api_generate_and_score():
    client = TestClient(app)
    r = client.post("/eval/generate", json={"documents": [DOC.model_dump()]})
    assert r.status_code == 200
    items = r.json()["items"]
    assert items
    outputs = {i["id"]: {"answer": i["reference_answer"], "latency_s": 0.1} for i in items}
    s = client.post("/eval/score", json={"system_name": "oracle", "items": items, "outputs": outputs})
    assert s.status_code == 200
    assert s.json()["exact_match"] == 1.0


def test_api_rejects_empty_documents():
    assert TestClient(app).post("/eval/generate", json={"documents": []}).status_code == 422
