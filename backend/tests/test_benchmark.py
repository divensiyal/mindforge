import json

from app.compare.engine import ComparisonResult, load_samples
from app.eval.generator import generate_heuristic
from app.eval.schemas import EvalItem, SystemOutput
from app.finetune import prepare
from app.finetune.benchmark import assemble, system_names
from app.finetune.dataset import augment_with_paraphrases, parse_string_list, read_jsonl
from app.finetune.hf_utils import CHATML_TEMPLATE, prepare_tokenizer
from app.rag.chunker import chunk_documents
from app.rag.factory import make_retriever
from app.core.llm import LLMResponse


class ParaphraseLLM:
    def chat(self, system, user):
        q = user.split("Question: ", 1)[1].split("\n", 1)[0]
        return LLMResponse(text=json.dumps([f"Reworded: {q}", f"Put differently, {q.lower()}", q]))


def test_parse_string_list():
    assert parse_string_list('ok ["a", " b ", 3, ""]') == ["a", "b"]
    assert parse_string_list("nothing") == []


def test_augment_adds_rewordings_and_skips_duplicates():
    items = [EvalItem(id="1", doc_id="d", question="How many days?", reference_answer="24",
                      source_passage="p")]
    out = augment_with_paraphrases(items, ParaphraseLLM(), n=3)
    assert len(out) == 3  # the third "rewording" is the original question, dropped
    assert all(o.reference_answer == "24" for o in out)
    assert len({o.id for o in out}) == 3
    assert augment_with_paraphrases(items, ParaphraseLLM(), n=0) == items


def test_prepare_augments_training_split_only(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "client_from_env", lambda: None)
    docs = tmp_path / "docs"
    docs.mkdir()
    for d in load_samples():
        (docs / f"{d.id}.md").write_text(d.text)
    out = tmp_path / "run"
    prepare.main(["--docs", str(docs), "--out", str(out), "--per-passage", "4", "--augment", "3"])
    meta = json.loads((out / "meta.json").read_text())
    assert meta["generation_method"] == "heuristic"
    assert meta["train_after_augment"] == meta["train_original"]  # no LLM -> no augmentation
    test_qs = {t["question"] for t in json.loads((out / "eval.json").read_text())}
    train_qs = {r["messages"][1]["content"] for r in read_jsonl(out / "train.jsonl")}
    assert test_qs and train_qs and not (test_qs & train_qs)


def test_assemble_benchmark_with_fake_systems():
    docs = load_samples()
    items = generate_heuristic(docs)[:8]
    answers = {i.question: i.reference_answer for i in items}
    retriever = make_retriever("bm25")
    retriever.index(chunk_documents(docs, 60, 15))
    names = system_names("bm25")
    systems = {
        names["base"]: lambda q: SystemOutput(answer="I don't know", latency_s=0.5),
        names["rag"]: lambda q: SystemOutput(answer=answers[q], latency_s=0.8),
        names["finetuned"]: lambda q: SystemOutput(answer="12", latency_s=0.4),
        names["finetuned+rag"]: lambda q: SystemOutput(answer=answers[q], latency_s=0.9),
    }
    result = assemble(items, systems, retriever, "bm25", None, {"title": "t", "base_model": "m"}, log=lambda m: None)
    assert result.mode == "benchmark" and result.meta["retriever"] == "bm25"
    assert [r.system_name for r in result.reports] == ["base", "rag-bm25", "finetuned", "finetuned+rag"]
    assert set(result.retrieval) == {"rag-bm25", "finetuned+rag"}
    assert result.recommendation.winner == "rag-bm25"  # same quality as ft+rag but faster
    ComparisonResult.model_validate_json(result.model_dump_json())  # round-trips for the dashboard


class StubTokenizer:
    chat_template = None
    pad_token = None
    eos_token = "<eos>"
    unk_token = "<unk>"


def test_prepare_tokenizer_fills_missing_template_and_pad():
    tok = prepare_tokenizer(StubTokenizer())
    assert tok.chat_template == CHATML_TEMPLATE and tok.pad_token == "<eos>"
