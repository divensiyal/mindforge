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
    # False for "trap" questions the documents do NOT answer: the right behaviour is to refuse.
    answerable: bool = True
    why_unanswerable: str = ""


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
    recall: float = 0.0  # share of reference-answer words present in the answer
    judge: float | None = None  # 1/0 from the LLM judge, None when not judged
    quality: float = 0.0  # judge if available, else recall
    groundedness: float
    hallucinated: bool
    abstained: bool = False
    answerable: bool = True
    # Did the retrieved context contain the reference answer? None when nothing was retrieved.
    context_hit: bool | None = None
    # Root cause, see app.eval.diagnosis: correct, retrieval_miss, generation_error, ...
    diagnosis: str = ""
    latency_s: float
    cost_usd: float


class EvalReport(BaseModel):
    system_name: str
    n: int
    exact_match: float
    f1: float
    recall: float = 0.0
    judge_accuracy: float | None = None
    quality: float = 0.0  # the headline correctness number the recommender uses
    quality_source: str = "recall"  # "judge" when every item was LLM-judged
    groundedness: float
    hallucination_rate: float
    abstention_rate: float = 0.0  # refusals on questions the documents DO answer (unneeded)
    answerable_quality: float = 0.0  # quality on answerable questions only
    unanswerable_n: int = 0
    correct_refusal_rate: float | None = None  # refusals on trap questions (higher is better)
    quality_ci: list[float] = Field(default_factory=list)  # 95% bootstrap CI [low, high]
    diagnosis: dict[str, int] = Field(default_factory=dict)
    avg_latency_s: float
    p95_latency_s: float
    total_cost_usd: float
    items: list[ItemScore]
