"""Fine-tuning benchmark: base vs RAG vs fine-tuned vs fine-tuned + RAG, same model,
same held-out questions. Writes a results file the dashboard can open.

    python -m app.finetune.benchmark --docs ../data/samples --eval ../data/run1/eval.json \\
        --adapter ../models/run1-adapter --out ../data/benchmarks/helix-qwen2.5-1.5b.json \\
        --title "Helix handbook - Qwen2.5-1.5B + LoRA"

If MINDFORGE_LLM_* is set, answers are also graded by the LLM judge.
"""

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Callable

from app.compare.engine import ComparisonResult
from app.compare.recommend import recommend
from app.core.llm import LLMClient, client_from_env
from app.eval.judge import judge_reports
from app.eval.runner import SystemFn, run_system
from app.eval.schemas import Document, EvalItem
from app.finetune.prepare import load_documents
from app.finetune.train_lora import CONFIG_FILE
from app.rag.chunker import chunk_documents
from app.rag.factory import make_retriever
from app.rag.retrieval_eval import evaluate_retriever
from app.rag.types import Retriever

BENCH_SETUPS = ["base", "rag", "finetuned", "finetuned+rag"]


def assemble(
    items: list[EvalItem],
    systems: dict[str, SystemFn],
    retriever: Retriever | None,
    retriever_kind: str,
    judge_llm: LLMClient | None,
    meta: dict,
    k: int = 4,
    log: Callable[[str], None] = print,
) -> ComparisonResult:
    """Torch-free core: run the given setups, judge, recommend."""
    reports = []
    for name, system in systems.items():
        log(f"running {name} on {len(items)} questions...")
        reports.append(run_system(name, system, items))
    retrieval = {}
    if retriever is not None:
        rr = evaluate_retriever(retriever, items, k)
        retrieval = {n: rr for n in systems if n.endswith("rag") or n.startswith("rag")}
    if judge_llm is not None:
        log("grading answers with the LLM judge...")
        reports = judge_reports(judge_llm, items, reports, concurrency=4)
    return ComparisonResult(
        mode="benchmark", generation_method=meta.get("generation_method", "llm"),
        judged=judge_llm is not None, embedder=meta.get("embedder", "hash"),
        items=items, reports=reports, retrieval=retrieval,
        recommendation=recommend(reports), meta={**meta, "retriever": retriever_kind},
    )


def system_names(retriever_kind: str) -> dict[str, str]:
    return {"base": "base", "rag": f"rag-{retriever_kind}", "finetuned": "finetuned", "finetuned+rag": "finetuned+rag"}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", type=Path, required=True)
    ap.add_argument("--eval", type=Path, required=True, help="eval.json written by app.finetune.prepare")
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--base-model", help="defaults to the model the adapter was trained on")
    ap.add_argument("--retriever", default="hybrid", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-items", type=int, default=0, help="0 = all")
    ap.add_argument("--setups", default=",".join(BENCH_SETUPS))
    ap.add_argument("--title", default="Fine-tuning benchmark")
    ap.add_argument("--description", default="")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    train_info = {}
    cfg_path = args.adapter / CONFIG_FILE
    if cfg_path.exists():
        train_info = json.loads(cfg_path.read_text())
    base_model = args.base_model or train_info.get("config", {}).get("base_model")
    if not base_model:
        raise SystemExit("--base-model is required (no mindforge_train.json in the adapter folder)")

    docs: list[Document] = load_documents(args.docs)
    items = [EvalItem.model_validate(x) for x in json.loads(args.eval.read_text())]
    if args.max_items:
        items = items[: args.max_items]
    if not docs or not items:
        raise SystemExit("need documents and at least one eval item")

    from app.finetune.adapter_system import LocalModelSystem, load_model  # torch only from here

    retriever = make_retriever(args.retriever)
    retriever.index(chunk_documents(docs, 60, 15))
    model, tokenizer = load_model(base_model, str(args.adapter))
    names = system_names(args.retriever)
    wanted = [s.strip() for s in args.setups.split(",") if s.strip()]
    factories = {
        "base": lambda: LocalModelSystem(model, tokenizer, None, use_adapter=False, k=args.k),
        "rag": lambda: LocalModelSystem(model, tokenizer, retriever, use_adapter=False, k=args.k),
        "finetuned": lambda: LocalModelSystem(model, tokenizer, None, use_adapter=True, k=args.k),
        "finetuned+rag": lambda: LocalModelSystem(model, tokenizer, retriever, use_adapter=True, k=args.k),
    }
    systems = {names[s]: factories[s]() for s in wanted}

    from app.rag.embeddings import embedder_info

    meta = {
        "title": args.title,
        "description": args.description,
        "base_model": base_model,
        "adapter": args.adapter.name,
        "train_examples": train_info.get("train_examples"),
        "train_loss": train_info.get("train_loss"),
        "lora_r": train_info.get("config", {}).get("lora_r"),
        "epochs": train_info.get("config", {}).get("epochs"),
        "gpu": train_info.get("gpu"),
        "embedder": embedder_info()["name"],
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    prep_meta = args.eval.parent / "meta.json"
    if prep_meta.exists():
        info = json.loads(prep_meta.read_text())
        meta["generation_method"] = info.get("generation_method", "llm")
        meta["train_before_augment"] = info.get("train_original")
    judge = None if args.no_judge else client_from_env()
    result = assemble(items, systems, retriever, args.retriever, judge, meta, args.k)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(result.model_dump_json(indent=1))
    print(f"\nwinner: {result.recommendation.winner}")
    for r in result.reports:
        print(f"  {r.system_name:15} quality={r.quality:.2f} ({r.quality_source}) "
              f"halluc={r.hallucination_rate:.2f} refusals={r.abstention_rate:.2f} latency={r.avg_latency_s:.2f}s")
    print(f"results written to {args.out}")


if __name__ == "__main__":
    main()
