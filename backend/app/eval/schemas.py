from pydantic import BaseModel, Field


class Document(BaseModel):
    id: str
    text: str


class Passage(BaseModel):
    doc_id: str
    index: int
    text: str


class EvalItem(BaseModel):
    id: str
    doc_id: str
    question: str
    reference_answer: str
    source_passage: str


class SystemOutput(BaseModel):
    """What one candidate setup (base / RAG / fine-tuned / hybrid) returned."""

    answer: str
    contexts: list[str] = Field(default_factory=list)
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ItemScore(BaseModel):
    item_id: str
    answer: str = ""
    exact_match: float
    f1: float
    groundedness: float
    hallucinated: bool
    abstained: bool = False
    latency_s: float
    cost_usd: float


class EvalReport(BaseModel):
    system_name: str
    n: int
    exact_match: float
    f1: float
    groundedness: float
    hallucination_rate: float
    abstention_rate: float = 0.0
    avg_latency_s: float
    p95_latency_s: float
    total_cost_usd: float
    items: list[ItemScore]
