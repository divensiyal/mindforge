"""Background comparison jobs. A live run makes dozens of LLM calls and can take
minutes, so the API returns a job id at once and the dashboard polls for progress.

In-memory and per-process, which suits a single free-tier instance. With several
workers, move this to Redis + a task queue (RQ / Celery)."""

import os
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Literal

from pydantic import BaseModel

from app.compare.engine import ComparisonResult


class JobProgress(BaseModel):
    stage: str = "Queued"
    done: int = 0
    total: int = 0
    step: int = 0
    steps: int = 0


class Job(BaseModel):
    id: str
    status: Literal["queued", "running", "done", "error"] = "queued"
    progress: JobProgress = JobProgress()
    result: ComparisonResult | None = None
    error: str | None = None
    created_at: float
    finished_at: float | None = None


class JobStore:
    def __init__(self, workers: int = 2, max_jobs: int = 100):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="mindforge-job")
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = threading.Lock()
        self.max_jobs = max_jobs

    def submit(self, fn: Callable[..., ComparisonResult], **kwargs: Any) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], created_at=time.time())
        with self._lock:
            self._jobs[job.id] = job
            while len(self._jobs) > self.max_jobs:  # forget the oldest finished results
                self._jobs.popitem(last=False)
        self._pool.submit(self._run, job.id, fn, kwargs)
        return job

    def _update(self, job_id: str, **changes: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id] = self._jobs[job_id].model_copy(update=changes)

    def _run(self, job_id: str, fn: Callable[..., ComparisonResult], kwargs: dict) -> None:
        def on_progress(stage: str, done: int, total: int, step: int, steps: int) -> None:
            self._update(job_id, progress=JobProgress(stage=stage, done=done, total=total, step=step, steps=steps))

        self._update(job_id, status="running")
        try:
            result = fn(**kwargs, on_progress=on_progress)
            self._update(job_id, status="done", result=result, finished_at=time.time())
        except Exception as e:  # surfaced to the user through the job, not lost in a thread
            self._update(job_id, status="error", error=str(e) or type(e).__name__, finished_at=time.time())

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)


store = JobStore(workers=int(os.getenv("MINDFORGE_JOB_WORKERS", "2")))
