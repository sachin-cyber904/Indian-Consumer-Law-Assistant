"""Hybrid RAG pipeline.

    query ─┬─> dense (e5 + FAISS) ─┐
           └─> BM25 ───────────────┴─> RRF fusion (top 20) ─> cross-encoder rerank ─> top 5 ─> LLM

Usage:
    python rag.py "What is the time limit to file a consumer complaint?"
    python rag.py "उपभोक्ता शिकायत कहाँ दर्ज करें?" --mode dense --no-reranker
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

from config import Settings, settings as default_settings
from ingest import tokenize
from prompts import NOT_FOUND_EN, NOT_FOUND_HI, SYSTEM_PROMPT, build_user_prompt

logger = logging.getLogger(__name__)

RetrievalMode = Literal["bm25", "dense", "hybrid"]
Language = Literal["en", "hi"]
_CITATION_RE = re.compile(r"\[(\d+(?:\s*[,،]\s*\d+)*)\]")


@dataclass
class RetrievedChunk:
    """A chunk returned by retrieval, with the score from the last stage that ranked it."""

    id: int
    text: str
    source: str
    page: int | None
    score: float
    stage_scores: dict[str, float] = field(default_factory=dict)


@dataclass
class RAGResponse:
    """Answer plus everything needed to show, audit and evaluate it."""

    answer: str
    sources: list[RetrievedChunk]  # passages given to the LLM, numbered [1]..[n] in this order
    cited: list[int]  # citation numbers that actually appear in the answer
    language: Language
    timings_ms: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- pure helpers


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], k: int = 60
) -> list[tuple[int, float]]:
    """Fuse ranked id lists with RRF: score(d) = sum over lists of 1 / (k + rank(d)).

    RRF uses only ranks, so it needs no calibration between BM25 scores (unbounded) and cosine
    similarities (-1..1). k=60 (from the original paper) damps the dominance of rank 1.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def detect_language(text: str) -> Language:
    """Return "hi" if Devanagari letters make up more than 30% of the letters, else "en".

    A script check is instant and dependency-free; it is enough for English vs Hindi
    (romanised "Hinglish" is treated as English, a known limitation).
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "en"
    devanagari = sum("ऀ" <= c <= "ॿ" for c in letters)
    return "hi" if devanagari / len(letters) > 0.3 else "en"


def extract_citations(answer: str, num_sources: int) -> list[int]:
    """Return the sorted, valid citation numbers found in an answer (handles [1] and [1, 2])."""
    found: set[int] = set()
    for group in _CITATION_RE.findall(answer):
        for num in re.split(r"\s*[,،]\s*", group):
            if num.isdigit() and 1 <= int(num) <= num_sources:
                found.add(int(num))
    return sorted(found)


# --------------------------------------------------------------------------- pipeline


class RAGPipeline:
    """Loads the index and models once and answers questions with grounded citations."""

    def __init__(self, cfg: Settings = default_settings, load_reranker: bool | None = None) -> None:
        # Heavy imports are deferred so lightweight modules (tests, CLI --help) start instantly.
        import faiss
        from openai import OpenAI
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer

        if not cfg.faiss_path.exists() or not cfg.chunks_path.exists():
            raise FileNotFoundError(f"No index in {cfg.index_dir}. Run `python ingest.py` first.")

        self.cfg = cfg
        self.chunks: list[dict[str, Any]] = json.loads(cfg.chunks_path.read_text(encoding="utf-8"))
        self.index = faiss.read_index(str(cfg.faiss_path))
        if self.index.ntotal != len(self.chunks):
            raise ValueError("index.faiss and chunks.json are out of sync; re-run ingest.py")
        self._check_index_meta()

        logger.info("Loading embedder %s", cfg.embed_model)
        self.embedder = SentenceTransformer(cfg.embed_model, device=cfg.device)
        # BM25 is rebuilt from chunks at start-up (well under a second for a few thousand
        # chunks), so there is no second index file to keep in sync.
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

        self._reranker: Any = None
        if cfg.use_reranker if load_reranker is None else load_reranker:
            _ = self.reranker

        # max_retries gives exponential backoff on 429s, which matters on Groq's free tier.
        self.llm = OpenAI(
            base_url=cfg.llm_base_url,
            api_key=cfg.llm_api_key or "not-needed",  # Ollama ignores the key
            timeout=cfg.llm_timeout,
            max_retries=5,
        )

    def _check_index_meta(self) -> None:
        if self.cfg.meta_path.exists():
            meta = json.loads(self.cfg.meta_path.read_text(encoding="utf-8"))
            if meta.get("embed_model") != self.cfg.embed_model:
                raise ValueError(
                    f"Index built with {meta.get('embed_model')} but EMBED_MODEL is "
                    f"{self.cfg.embed_model}; query and passage vectors would be incompatible."
                )

    @property
    def reranker(self) -> Any:
        """Cross-encoder, loaded on first use so it costs nothing when reranking is off."""
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading reranker %s", self.cfg.rerank_model)
            self._reranker = CrossEncoder(
                self.cfg.rerank_model, device=self.cfg.device, max_length=512
            )
        return self._reranker

    # ----------------------------------------------------------------- retrieval stages

    def dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Semantic search; works across languages because e5 is multilingual."""
        vector = self.embedder.encode(
            [f"query: {query}"], normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")
        scores, ids = self.index.search(vector, min(k, self.index.ntotal))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def bm25_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Keyword search; catches exact terms embeddings blur, e.g. "Section 35" or "₹1 crore"."""
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]

    def _make_chunk(self, chunk_id: int, score: float, **stage_scores: float) -> RetrievedChunk:
        c = self.chunks[chunk_id]
        return RetrievedChunk(
            id=chunk_id,
            text=c["text"],
            source=c["source"],
            page=c["page"],
            score=score,
            stage_scores=stage_scores,
        )

    def retrieve(self, query: str, mode: RetrievalMode = "hybrid", k: int | None = None) -> list[RetrievedChunk]:
        """First-stage retrieval: return the top ``k`` candidates for ``mode``."""
        k = k or self.cfg.retrieve_k
        if mode == "dense":
            return [self._make_chunk(i, s, dense=s) for i, s in self.dense_search(query, k)]
        if mode == "bm25":
            return [self._make_chunk(i, s, bm25=s) for i, s in self.bm25_search(query, k)]
        if mode != "hybrid":
            raise ValueError(f"Unknown mode {mode!r}")

        dense = self.dense_search(query, k)
        sparse = self.bm25_search(query, k)
        dense_scores, sparse_scores = dict(dense), dict(sparse)
        fused = reciprocal_rank_fusion([[i for i, _ in dense], [i for i, _ in sparse]], self.cfg.rrf_k)
        return [
            self._make_chunk(
                i,
                s,
                rrf=s,
                **({"dense": dense_scores[i]} if i in dense_scores else {}),
                **({"bm25": sparse_scores[i]} if i in sparse_scores else {}),
            )
            for i, s in fused[:k]
        ]

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        """Re-score (query, passage) pairs jointly with a cross-encoder and keep the best ``top_n``.

        Bi-encoders embed query and passage separately (fast, approximate); a cross-encoder
        reads both together (slow, precise), so it is used only on the 20 shortlisted chunks.
        """
        if not candidates:
            return []
        scores = self.reranker.predict(
            [(query, c.text) for c in candidates], batch_size=16, show_progress_bar=False
        )
        for chunk, score in zip(candidates, scores):
            chunk.score = float(score)
            chunk.stage_scores["rerank"] = float(score)
        return sorted(candidates, key=lambda c: c.score, reverse=True)[:top_n]

    def search(
        self, query: str, mode: RetrievalMode = "hybrid", use_reranker: bool | None = None
    ) -> tuple[list[RetrievedChunk], dict[str, float]]:
        """Retrieve then (optionally) rerank. Returns the final passages and stage timings."""
        use_reranker = self.cfg.use_reranker if use_reranker is None else use_reranker
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        candidates = self.retrieve(query, mode, self.cfg.retrieve_k)
        timings["retrieve_ms"] = (time.perf_counter() - t0) * 1000

        if use_reranker:
            t0 = time.perf_counter()
            final = self.rerank(query, candidates, self.cfg.final_k)
            timings["rerank_ms"] = (time.perf_counter() - t0) * 1000
        else:
            final = candidates[: self.cfg.final_k]
        return final, timings

    # ----------------------------------------------------------------- generation

    def chat(self, messages: list[dict[str, str]], model: str | None = None, max_tokens: int | None = None) -> str:
        """Single chat-completion call against the configured OpenAI-compatible endpoint."""
        response = self.llm.chat.completions.create(
            model=model or self.cfg.llm_model,
            messages=messages,  # type: ignore[arg-type]
            temperature=self.cfg.llm_temperature,
            max_tokens=max_tokens or self.cfg.llm_max_tokens,
        )
        return (response.choices[0].message.content or "").strip()

    def answer(
        self, question: str, mode: RetrievalMode = "hybrid", use_reranker: bool | None = None
    ) -> RAGResponse:
        """Answer ``question`` from the documents, with [n] citations into ``sources``."""
        start = time.perf_counter()
        question = question.strip()
        language = detect_language(question)
        not_found = NOT_FOUND_HI if language == "hi" else NOT_FOUND_EN

        passages, timings = self.search(question, mode, use_reranker)

        # Abstain without calling the LLM when nothing relevant was retrieved: cheaper, and the
        # model cannot hallucinate from an empty or irrelevant context.
        reranked = "rerank" in (passages[0].stage_scores if passages else {})
        too_weak = reranked and passages[0].score < self.cfg.rerank_min_score
        if not passages or too_weak:
            timings["total_ms"] = (time.perf_counter() - start) * 1000
            return RAGResponse(not_found, passages if too_weak else [], [], language, timings)

        t0 = time.perf_counter()
        answer = self.chat(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, passages, language)},
            ]
        )
        timings["llm_ms"] = (time.perf_counter() - t0) * 1000
        timings["total_ms"] = (time.perf_counter() - start) * 1000

        return RAGResponse(
            answer=answer or not_found,
            sources=passages,
            cited=extract_citations(answer, len(passages)),
            language=language,
            timings_ms=timings,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask one question from the command line.")
    parser.add_argument("question")
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    parser.add_argument("--no-reranker", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    pipeline = RAGPipeline(load_reranker=not args.no_reranker)
    resp = pipeline.answer(args.question, mode=args.mode, use_reranker=not args.no_reranker)

    print(f"\n{resp.answer}\n")
    for i, s in enumerate(resp.sources, start=1):
        mark = "*" if i in resp.cited else " "
        print(f"{mark}[{i}] {s.source} p.{s.page}  score={s.score:.3f}")
    print("\n" + "  ".join(f"{k}={v:.0f}" for k, v in resp.timings_ms.items()))


if __name__ == "__main__":
    main()
