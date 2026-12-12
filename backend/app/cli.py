"""MindForge on the command line, and in CI: a quality gate for RAG.

    python -m app.cli run --docs ./docs --min-quality 0.8 --max-hallucination 0.1 --out-md report.md

Exits with status 1 when the checked setup misses a threshold, so a pipeline can block a
change that makes answers worse. Set MINDFORGE_LLM_* for real-model results; without it the
run uses the offline demo reader."""

import argparse
import json
import os
import sys
from pathlib import Path

from app.compare.engine import SETUPS, run_comparison
from app.compare.recommend import display
from app.compare.report import to_markdown
from app.finetune.prepare import load_documents


def check_gate(result, setup: str, min_quality: float, max_hallucination: float, min_trap_refusal: float):
    by = {r.system_name: r for r in result.reports}
    name = result.recommendation.winner if setup == "winner" else setup
    if name not in by:
        raise SystemExit(f"--check {setup!r} is not one of the evaluated setups: {sorted(by)}")
    r = by[name]
    checks = [
        ("quality", r.quality, ">=", min_quality),
        ("hallucination rate", r.hallucination_rate, "<=", max_hallucination),
    ]
    if r.correct_refusal_rate is not None:
        checks.append(("trap refusal rate", r.correct_refusal_rate, ">=", min_trap_refusal))
    lines, passed = [], True
    for label, value, op, limit in checks:
        ok = value >= limit if op == ">=" else value <= limit
        passed &= ok
        lines.append(f"- {'✅' if ok else '❌'} {display(name)} {label} {value:.0%} (required {op} {limit:.0%})")
    return passed, name, r, lines


def _github_output(**values) -> None:
    path = os.getenv("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            for k, v in values.items():
                f.write(f"{k}={v}\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mindforge", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="evaluate setups on a folder of documents")
    run.add_argument("--docs", type=Path, required=True, help="folder of .md / .txt / .pdf files")
    run.add_argument("--setups", default="base,rag-bm25,rag-hybrid", help=f"comma-separated, from {SETUPS}")
    run.add_argument("--max-items", type=int, default=20)
    run.add_argument("--no-tune", action="store_true", help="skip the retrieval auto-tuner")
    run.add_argument("--no-traps", action="store_true", help="skip unanswerable trap questions")
    run.add_argument("--check", default="winner", help="setup the gate checks (default: the recommended one)")
    run.add_argument("--min-quality", type=float, default=0.0)
    run.add_argument("--max-hallucination", type=float, default=1.0)
    run.add_argument("--min-trap-refusal", type=float, default=0.0)
    run.add_argument("--out-json", type=Path)
    run.add_argument("--out-md", type=Path)
    args = ap.parse_args(argv)

    docs = load_documents(args.docs)
    if not docs:
        print(f"No .md, .txt or .pdf files found in {args.docs}", file=sys.stderr)
        return 2
    setups = [s.strip() for s in args.setups.split(",") if s.strip()]

    def progress(stage, done, total, step, steps):
        if done == total:
            print(f"[{step}/{steps}] {stage} ✓", file=sys.stderr)

    result = run_comparison(docs, setups=setups, max_items=args.max_items, tune_retrieval=not args.no_tune,
                            unanswerable=not args.no_traps, on_progress=progress)
    passed, name, report, gate = check_gate(result, args.check, args.min_quality, args.max_hallucination,
                                            args.min_trap_refusal)
    md = to_markdown(result, gate + ["", f"**Gate {'passed' if passed else 'FAILED'}**"])
    print(md)
    if args.out_md:
        args.out_md.write_text(md, encoding="utf-8")
    if args.out_json:
        args.out_json.write_text(result.model_dump_json(indent=1), encoding="utf-8")
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(md)
    _github_output(winner=result.recommendation.winner, checked=name, quality=f"{report.quality:.4f}",
                   hallucination_rate=f"{report.hallucination_rate:.4f}", passed=str(passed).lower())
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
