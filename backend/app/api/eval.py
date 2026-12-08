from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.core.llm import client_from_env
from app.core.ratelimit import rate_limited
from app.eval.generator import generate_heuristic, generate_with_llm
from app.eval.runner import aggregate, score_output
from app.eval.schemas import Document, EvalItem, EvalReport, SystemOutput

router = APIRouter(prefix="/eval", tags=["eval"])


class GenerateRequest(BaseModel):
    documents: list[Document] = Field(min_length=1)
    per_passage: int = Field(default=2, ge=1, le=5)


class GenerateResponse(BaseModel):
    method: str
    items: list[EvalItem]


@router.post("/generate", response_model=GenerateResponse, dependencies=[Depends(rate_limited)])
def generate(req: GenerateRequest) -> GenerateResponse:
    llm = client_from_env()
    if llm is not None:
        items = generate_with_llm(req.documents, llm, req.per_passage)
        method = "llm"
    else:
        items = generate_heuristic(req.documents, req.per_passage)
        method = "heuristic"
    if not items:
        raise HTTPException(422, "Could not generate any questions from these documents.")
    return GenerateResponse(method=method, items=items)


class ScoreRequest(BaseModel):
    system_name: str
    items: list[EvalItem]
    outputs: dict[str, SystemOutput]  # keyed by item id
    price_per_1k_prompt: float = 0.0
    price_per_1k_completion: float = 0.0


@router.post("/score", response_model=EvalReport)
def score(req: ScoreRequest) -> EvalReport:
    scores = [
        score_output(i, req.outputs[i.id], req.price_per_1k_prompt, req.price_per_1k_completion)
        for i in req.items
        if i.id in req.outputs
    ]
    if not scores:
        raise HTTPException(422, "No outputs matched the given items.")
    return aggregate(req.system_name, scores)
