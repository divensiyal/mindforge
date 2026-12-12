import pytest
from fastapi.testclient import TestClient

from app import cli
from app.compare.engine import load_samples, run_comparison
from app.compare.report import to_markdown
from app.main import app


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    for v in ("MINDFORGE_LLM_BASE_URL", "MINDFORGE_LLM_API_KEY", "MINDFORGE_LLM_MODEL", "GITHUB_STEP_SUMMARY", "GITHUB_OUTPUT"):
        monkeypatch.delenv(v, raising=False)


def test_markdown_report_has_every_section():
    md = to_markdown(run_comparison(load_samples(), setups=["base", "rag-bm25"]), ["- ✅ gate line"])
    for heading in ("# MindForge report", "## Results", "## Why answers failed", "## Retrieval tuning", "## Quality gate"):
        assert heading in md
    assert "⭐" in md and "trap questions" in md and "Knowledge gap" in md


def test_cli_passes_and_writes_outputs(tmp_path, monkeypatch, capsys):
    out, summary = tmp_path / "out.txt", tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    code = cli.main(["run", "--docs", "../data/samples", "--setups", "base,rag-bm25", "--min-quality", "0.5",
                     "--out-md", str(tmp_path / "r.md"), "--out-json", str(tmp_path / "r.json")])
    assert code == 0
    outputs = dict(line.split("=", 1) for line in out.read_text().splitlines())
    assert outputs["winner"] == "rag-bm25" and outputs["passed"] == "true" and float(outputs["quality"]) > 0.5
    assert "Gate passed" in summary.read_text() and (tmp_path / "r.json").exists()


def test_cli_fails_the_gate_with_exit_code_1(tmp_path):
    code = cli.main(["run", "--docs", "../data/samples", "--setups", "base,rag-bm25", "--check", "base",
                     "--min-quality", "0.9", "--out-md", str(tmp_path / "r.md")])
    assert code == 1
    assert "❌" in (tmp_path / "r.md").read_text() and "Gate FAILED" in (tmp_path / "r.md").read_text()


def test_cli_rejects_unknown_check_and_empty_folder(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["run", "--docs", "../data/samples", "--setups", "base", "--check", "rag-dense"])
    assert cli.main(["run", "--docs", str(tmp_path)]) == 2


def test_markdown_endpoint_renders_any_result():
    result = run_comparison(load_samples(), setups=["base", "rag-bm25"])
    r = TestClient(app).post("/reports/markdown", json=result.model_dump(mode="json"))
    assert r.status_code == 200 and r.text.startswith("# MindForge report")
