from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.core.ratelimit import ask_limited
from app.deploy.store import DEPLOYABLE, Answer, Deployment, store
from app.eval.schemas import Document

router = APIRouter(prefix="/deployments", tags=["deploy"])

MAX_TOTAL_CHARS = 200_000


class DeployRequest(BaseModel):
    documents: list[Document] = Field(min_length=1)
    setup: str
    chunk_size: int = Field(default=60, ge=20, le=400)
    k: int = Field(default=3, ge=1, le=10)
    title: str = Field(default="", max_length=120)


class DeployResponse(Deployment):
    ask_url: str
    curl: str


def _with_urls(dep: Deployment, request: Request) -> DeployResponse:
    base = str(request.base_url).rstrip("/")
    # Behind Render's proxy the scheme seen by the app is http; the public URL is https.
    if request.headers.get("x-forwarded-proto") == "https":
        base = base.replace("http://", "https://", 1)
    url = f"{base}/deployments/{dep.id}/ask"
    curl = f"curl -X POST {url} -H 'Content-Type: application/json' -d '{{\"question\": \"How many days of leave do I get?\"}}'"
    return DeployResponse(**dep.model_dump(), ask_url=url, curl=curl)


@router.post("", response_model=DeployResponse, status_code=201, dependencies=[Depends(ask_limited)])
def create(req: DeployRequest, request: Request) -> DeployResponse:
    if sum(len(d.text) for d in req.documents) > MAX_TOTAL_CHARS:
        raise HTTPException(413, f"Documents are too large for the demo (max {MAX_TOTAL_CHARS} characters).")
    if req.setup not in DEPLOYABLE:
        raise HTTPException(422, f"'{req.setup}' can't be deployed here; choose one of {DEPLOYABLE}. "
                                 "Fine-tuned adapters need a GPU server.")
    return _with_urls(store.create(req.documents, req.setup, req.chunk_size, req.k, req.title), request)


@router.get("/{dep_id}", response_model=DeployResponse)
def info(dep_id: str, request: Request) -> DeployResponse:
    found = store.get(dep_id)
    if found is None:
        raise HTTPException(404, "Unknown or expired deployment.")
    return _with_urls(found[0], request)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


@router.post("/{dep_id}/ask", response_model=Answer, dependencies=[Depends(ask_limited)])
def ask(dep_id: str, req: AskRequest) -> Answer:
    try:
        return store.ask(dep_id, req.question)
    except KeyError:
        raise HTTPException(404, "Unknown or expired deployment.") from None
