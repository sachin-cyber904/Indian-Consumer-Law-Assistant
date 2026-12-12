"""Centralised configuration, read from environment variables (and an optional .env file).

Design choice: one immutable ``Settings`` object built once at import time. Every module
sees the same values, secrets never live in code, and switching Groq -> Ollama (or CPU ->
GPU) is an .env change, not a code change.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")


def _env(name: str, default: str = "") -> str:
    """Return an environment variable as a stripped string."""
    return os.getenv(name, default).strip()


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).lower() in {"1", "true", "yes", "on"}


def _env_path(name: str, default: str) -> Path:
    """Resolve a path from the environment; relative paths are relative to the project root."""
    path = Path(_env(name, default))
    return path if path.is_absolute() else ROOT_DIR / path


@dataclass(frozen=True)
class Settings:
    """All tunable settings for ingestion, retrieval, generation and evaluation."""

    # LLM (any OpenAI-compatible endpoint: Groq, Ollama, OpenAI, vLLM, ...)
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    judge_model: str
    llm_temperature: float
    llm_max_tokens: int
    llm_timeout: float

    # Models
    embed_model: str
    rerank_model: str
    device: str | None  # None = let sentence-transformers pick (cuda if available)

    # Paths
    data_dir: Path
    index_dir: Path

    # Chunking
    chunk_size: int
    chunk_overlap: int
    embed_batch_size: int

    # Retrieval
    retrieve_k: int  # candidates sent to the reranker
    final_k: int  # passages sent to the LLM
    rrf_k: int  # RRF smoothing constant
    use_reranker: bool
    rerank_min_score: float  # abstain if best reranker score is below this (0 = off)

    @property
    def faiss_path(self) -> Path:
        return self.index_dir / "index.faiss"

    @property
    def chunks_path(self) -> Path:
        return self.index_dir / "chunks.json"

    @property
    def meta_path(self) -> Path:
        return self.index_dir / "index_meta.json"


def load_settings() -> Settings:
    """Build ``Settings`` from the current environment."""
    llm_model = _env("LLM_MODEL", "qwen/qwen3.8-27b")
    return Settings(
        llm_base_url=_env("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
        llm_api_key=_env("LLM_API_KEY"),
        llm_model=llm_model,
        judge_model=_env("JUDGE_MODEL") or llm_model,
        llm_temperature=_env_float("LLM_TEMPERATURE", 0.0),
        llm_max_tokens=_env_int("LLM_MAX_TOKENS", 700),
        llm_timeout=_env_float("LLM_TIMEOUT", 60.0),
        embed_model=_env("EMBED_MODEL", "intfloat/multilingual-e5-base"),
        rerank_model=_env("RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
        device=_env("DEVICE") or None,
        data_dir=_env_path("DATA_DIR", "data"),
        index_dir=_env_path("INDEX_DIR", "index"),
        chunk_size=_env_int("CHUNK_SIZE", 800),
        chunk_overlap=_env_int("CHUNK_OVERLAP", 150),
        embed_batch_size=_env_int("EMBED_BATCH_SIZE", 32),
        retrieve_k=_env_int("RETRIEVE_K", 20),
        final_k=_env_int("FINAL_K", 5),
        rrf_k=_env_int("RRF_K", 60),
        use_reranker=_env_bool("USE_RERANKER", True),
        rerank_min_score=_env_float("RERANK_MIN_SCORE", 0.0),
    )


settings = load_settings()
