import json

from app.eval.schemas import EvalItem
from app.finetune import prepare, train_lora
from app.finetune.dataset import drop_leaks, read_jsonl, split_items, to_sft_records, write_jsonl
from app.finetune.train_lora import IGNORE, mask_prompt_labels


def _item(i: int, q: str, a: str = "ans") -> EvalItem:
    return EvalItem(id=str(i), doc_id="d", question=q, reference_answer=a, source_passage="p")


ITEMS = [_item(i, f"What is fact number {i} about topic {i * 7}?") for i in range(10)]


def test_split_is_deterministic_and_disjoint():
    tr1, te1 = split_items(ITEMS, 0.3, seed=1)
    tr2, te2 = split_items(ITEMS, 0.3, seed=1)
    assert [i.id for i in te1] == [i.id for i in te2]
    assert len(te1) == 3 and len(tr1) == 7
    assert not {i.id for i in tr1} & {i.id for i in te1}


def test_split_edge_cases():
    assert split_items([], 0.3) == ([], [])
    train, test = split_items([ITEMS[0]], 0.3)
    assert len(train) == 1 and test == []
    train, test = split_items(ITEMS[:2], 0.9)
    assert len(train) == 1 and len(test) == 1  # never empties the training side


def test_drop_leaks_removes_near_duplicate_questions():
    test = [_item(100, "What is the leave policy for employees?")]
    train = [
        _item(1, "What is the leave policy for employees"),  # same question, no '?'
        _item(2, "How often are passwords rotated?"),
    ]
    assert [i.id for i in drop_leaks(train, test)] == ["2"]


def test_sft_records_roundtrip(tmp_path):
    recs = to_sft_records(ITEMS[:2])
    assert recs[0]["messages"][-1] == {"role": "assistant", "content": "ans"}
    write_jsonl(recs, tmp_path / "x" / "train.jsonl")
    assert read_jsonl(tmp_path / "x" / "train.jsonl") == recs


def test_loss_masking_only_counts_answer_tokens():
    ex = mask_prompt_labels([1, 2, 3], [7, 8])
    assert ex["input_ids"] == [1, 2, 3, 7, 8]
    assert ex["labels"] == [IGNORE, IGNORE, IGNORE, 7, 8]
    assert ex["attention_mask"] == [1] * 5


def test_prepare_cli_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("MINDFORGE_LLM_BASE_URL", raising=False)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.md").write_text(
        "Employees receive 24 days of paid leave each year. Unused leave can be carried over "
        "for up to 6 months. Passwords must be rotated every 90 days and stored in the Vault. "
        "Lost devices must be reported to Security within 2 hours of discovery.",
        encoding="utf-8",
    )
    out = tmp_path / "run"
    prepare.main(["--docs", str(docs), "--out", str(out), "--per-passage", "4"])
    train = read_jsonl(out / "train.jsonl")
    test = json.loads((out / "eval.json").read_text())
    assert train and test
    train_qs = {r["messages"][1]["content"] for r in train}
    assert not train_qs & {t["question"] for t in test}


def test_train_dry_run_validates_without_gpu(tmp_path, capsys):
    write_jsonl(to_sft_records(ITEMS), tmp_path / "t.jsonl")
    train_lora.main(["--data", str(tmp_path / "t.jsonl"), "--out", str(tmp_path / "o"), "--dry-run"])
    assert "OK: 10 examples" in capsys.readouterr().out
