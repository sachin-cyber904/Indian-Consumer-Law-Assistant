"""FastAPI service exposing the RAG pipeline.

Usage:
    uvicorn api:app --port 8000          # docs at http://127.0.0.1:8000/docs

    curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
         -d '{"question": "What is the limitation period for a complaint?"}'
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator, Literal

from fastapi import FastAPI, HTTPException
from openai import OpenAIError
from pydantic import BaseModel, Field

from config import settings
from rag import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("api")

_state: dict[str, RAGPipeline] = {}


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Load models once at start-up, not per request (loading takes seconds; a query, ms)."""
    _state["pipeline"] = RAGPipeline()
    yield
    _state.clear()


app = FastAPI(
    title="Bilingual Consumer Law RAG API",
    version="1.0.0",
    description="Grounded, cited answers over Indian consumer law documents (English + Hindi).",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, examples=["Who is a consumer?"])
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    use_reranker: bool = True


class SourceOut(BaseModel):
    citation: int = Field(description="The number used in the answer, e.g. 1 for [1]")
    source: str
    page: int | None
    score: float
    cited: bool
    text: str


class AskResponse(BaseModel):
    answer: str
    language: Literal["en", "hi"]
    sources: list[SourceOut]
    latency_ms: float
    timings_ms: dict[str, float]


def _pipeline() -> RAGPipeline:
    if "pipeline" not in _state:
        raise HTTPException(status_code=503, detail="Pipeline is still loading")
    return _state["pipeline"]


@app.get("/health")
def health() -> dict[str, object]:
    """Liveness/readiness probe with basic index and model info."""
    pipeline = _state.get("pipeline")
    return {
        "status": "ok" if pipeline else "loading",
        "num_chunks": len(pipeline.chunks) if pipeline else 0,
        "embed_model": settings.embed_model,
        "rerank_model": settings.rerank_model,
        "llm_model": settings.llm_model,
    }


# A plain ``def`` (not ``async def``): the pipeline is blocking (PyTorch + HTTP), so FastAPI
# runs it in a worker thread instead of freezing the event loop for other requests.
@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    """Answer a question with citations and per-stage latency."""
    start = time.perf_counter()
    try:
        resp = _pipeline().answer(req.question, mode=req.mode, use_reranker=req.use_reranker)
    except OpenAIError as exc:
        logger.exception("LLM call failed")
        raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}") from exc

    return AskResponse(
        answer=resp.answer,
        language=resp.language,
        sources=[
            SourceOut(
                citation=i,
                source=s.source,
                page=s.page,
                score=s.score,
                cited=i in resp.cited,
                text=s.text,
            )
            for i, s in enumerate(resp.sources, start=1)
        ],
        latency_ms=round((time.perf_counter() - start) * 1000, 1),
        timings_ms={k: round(v, 1) for k, v in resp.timings_ms.items()},
    )
