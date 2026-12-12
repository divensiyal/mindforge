from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from app.compare.engine import SETUPS, ComparisonResult, load_benchmarks, load_samples, run_comparison
from app.compare.jobs import Job, store
from app.compare.recommend import Priorities, Recommendation, recommend
from app.compare.report import to_markdown
from app.core.ratelimit import rate_limited
from app.eval.schemas import Document, EvalReport

router = APIRouter(tags=["compare"])

MAX_TOTAL_CHARS = 200_000  # keep the public demo cheap and fast


@router.get("/samples", response_model=list[Document])
def samples() -> list[Document]:
    return load_samples()


class BenchmarkSummary(BaseModel):
    id: str
    title: str
    description: str
    winner: str
    systems: list[str]
    n_questions: int


@router.get("/benchmarks", response_model=list[BenchmarkSummary])
def benchmarks() -> list[BenchmarkSummary]:
    return [
        BenchmarkSummary(
            id=bid,
            title=r.meta.get("title", bid),
            description=r.meta.get("description", ""),
            winner=r.recommendation.winner,
            systems=[rep.system_name for rep in r.reports],
            n_questions=len(r.items),
        )
        for bid, r in load_benchmarks()
    ]


@router.get("/benchmarks/{benchmark_id}", response_model=ComparisonResult)
def benchmark(benchmark_id: str) -> ComparisonResult:
    for bid, r in load_benchmarks():
        if bid == benchmark_id:
            return r
    raise HTTPException(404, f"Unknown benchmark '{benchmark_id}'")


class CompareRequest(BaseModel):
    documents: list[Document] = Field(min_length=1)
    setups: list[str] = Field(default_factory=lambda: list(SETUPS))
    priorities: Priorities = Field(default_factory=Priorities)
    per_passage: int = Field(default=4, ge=1, le=8)
    max_items: int = Field(default=40, ge=2, le=100)
    k: int = Field(default=3, ge=1, le=10)
    judge: bool = True


def _validate(req: CompareRequest) -> None:
    if sum(len(d.text) for d in req.documents) > MAX_TOTAL_CHARS:
        raise HTTPException(413, f"Documents are too large for the demo (max {MAX_TOTAL_CHARS} characters).")
    unknown = set(req.setups) - set(SETUPS)
    if unknown or not req.setups:
        raise HTTPException(422, f"unknown setups: {sorted(unknown)}" if unknown else "choose at least one setup")


def _kwargs(req: CompareRequest) -> dict:
    return dict(
        documents=req.documents, setups=req.setups, priorities=req.priorities,
        per_passage=req.per_passage, max_items=req.max_items, k=req.k, judge=req.judge,
    )


@router.post("/compare/run", response_model=ComparisonResult, dependencies=[Depends(rate_limited)])
def compare_run(req: CompareRequest) -> ComparisonResult:
    """Synchronous run: simplest for scripts. The dashboard uses /compare/jobs."""
    _validate(req)
    try:
        return run_comparison(**_kwargs(req))
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@router.post("/compare/jobs", response_model=Job, status_code=202, dependencies=[Depends(rate_limited)])
def compare_job(req: CompareRequest) -> Job:
    _validate(req)
    return store.submit(run_comparison, **_kwargs(req))


@router.get("/compare/jobs/{job_id}", response_model=Job)
def compare_job_status(job_id: str) -> Job:
    job = store.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown or expired job.")
    return job


class RecommendRequest(BaseModel):
    reports: list[EvalReport] = Field(min_length=1)
    priorities: Priorities = Field(default_factory=Priorities)


@router.post("/compare/recommend", response_model=Recommendation)
def compare_recommend(req: RecommendRequest) -> Recommendation:
    """Re-rank any set of reports, e.g. adding a fine-tuned adapter scored on Colab."""
    return recommend(req.reports, req.priorities)


@router.post("/reports/markdown", response_class=PlainTextResponse)
def report_markdown(result: ComparisonResult) -> str:
    """Render any comparison (live run, benchmark or imported file) as a Markdown report."""
    return to_markdown(result)
