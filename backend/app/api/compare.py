from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.compare.engine import SETUPS, ComparisonResult, load_samples, run_comparison
from app.core.llm import LLMError
from app.core.ratelimit import rate_limited
from app.compare.recommend import Priorities, Recommendation, recommend
from app.eval.schemas import Document, EvalReport

router = APIRouter(tags=["compare"])

MAX_TOTAL_CHARS = 200_000  # keep the public demo cheap and fast


@router.get("/samples", response_model=list[Document])
def samples() -> list[Document]:
    return load_samples()


class CompareRequest(BaseModel):
    documents: list[Document] = Field(min_length=1)
    setups: list[str] = Field(default_factory=lambda: list(SETUPS))
    priorities: Priorities = Field(default_factory=Priorities)
    per_passage: int = Field(default=4, ge=1, le=8)
    max_items: int = Field(default=40, ge=2, le=100)
    k: int = Field(default=3, ge=1, le=10)


@router.post("/compare/run", response_model=ComparisonResult, dependencies=[Depends(rate_limited)])
def compare_run(req: CompareRequest) -> ComparisonResult:
    if sum(len(d.text) for d in req.documents) > MAX_TOTAL_CHARS:
        raise HTTPException(413, f"Documents are too large for the demo (max {MAX_TOTAL_CHARS} characters).")
    try:
        return run_comparison(
            req.documents, req.setups, req.priorities, req.per_passage, req.max_items, req.k
        )
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except LLMError as e:
        raise HTTPException(502, f"The LLM provider failed: {e}") from e


class RecommendRequest(BaseModel):
    reports: list[EvalReport] = Field(min_length=1)
    priorities: Priorities = Field(default_factory=Priorities)


@router.post("/compare/recommend", response_model=Recommendation)
def compare_recommend(req: RecommendRequest) -> Recommendation:
    """Re-rank any set of reports, e.g. adding a fine-tuned adapter scored on Colab."""
    return recommend(req.reports, req.priorities)
