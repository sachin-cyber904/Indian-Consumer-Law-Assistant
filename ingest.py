"""Ingestion: PDFs/text -> cleaned pages -> sentence-aware chunks -> e5 embeddings -> FAISS.

Usage:
    python ingest.py               # index every PDF/TXT/MD file in DATA_DIR
    python ingest.py --dry-run     # chunk only and print stats/samples (no model download)

Outputs (in INDEX_DIR): index.faiss, chunks.json (text, source, page) and index_meta.json.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from config import Settings, settings

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

# Sentence ends: Latin terminators plus Hindi danda (।, U+0964) and double danda (॥, U+0965),
# or a paragraph break. Lookbehind keeps the terminator attached to its sentence.
_SENTENCE_END = re.compile(r"(?<=[.!?।॥])\s+|\n{2,}")

# \w alone misses Devanagari vowel signs (matras are Unicode category Mn/Mc), which would cut
# "उपभोक्ता" into fragments. Add the Devanagari block, minus the danda punctuation (U+0964/5).
_TOKEN_RE = re.compile(r"[\wऀ-ॣ०-ॿ]+")


@dataclass
class Chunk:
    """A retrievable unit of text with its provenance, used for citations."""

    id: int
    text: str
    source: str
    page: int | None


# --------------------------------------------------------------------------- text utilities


def clean_text(text: str) -> str:
    """Normalise PDF-extracted text: NFC Unicode, re-join hyphenated breaks, unwrap soft lines.

    NFC matters for Hindi: the same syllable can be encoded in several code-point orders, and
    without normalisation identical words would not match in BM25.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r", "\n").replace(" ", " ")
    text = re.sub("[​﻿]", "", text)  # keep ZWJ/ZWNJ: they change Devanagari rendering
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)  # single newline = line wrap, not a break
    return text.strip()


def split_sentences(text: str) -> list[str]:
    """Split text into sentences on ., !, ?, । and ॥ (and on paragraph breaks)."""
    return [s.strip() for s in _SENTENCE_END.split(text) if s and s.strip()]


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens for BM25 that keep Devanagari words (with matras) intact."""
    return _TOKEN_RE.findall(text.lower())


def _joined_len(parts: list[str]) -> int:
    """Length of ``" ".join(parts)`` without building the string."""
    return sum(map(len, parts)) + max(len(parts) - 1, 0)


def _hard_split(text: str, size: int, overlap: int) -> list[str]:
    """Split one over-long sentence into windows of at most ``size`` chars, preferring spaces."""
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + size // 2, end)
            if space != -1:
                end = space
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if p]


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Pack whole sentences into chunks of at most ``chunk_size`` characters.

    Consecutive chunks share trailing sentences worth up to ``overlap`` characters, so a fact
    that straddles a boundary is still retrievable in one piece. Sentences are never cut unless
    a single sentence is longer than ``chunk_size`` (common in statutes), which is window-split.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    sentences: list[str] = []
    for sentence in split_sentences(text):
        if len(sentence) <= chunk_size:
            sentences.append(sentence)
        else:
            sentences.extend(_hard_split(sentence, chunk_size, overlap))

    chunks: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        if current and _joined_len(current + [sentence]) > chunk_size:
            chunks.append(" ".join(current))
            tail: list[str] = []
            for prev in reversed(current):
                if _joined_len([prev] + tail) > overlap:
                    break
                tail.insert(0, prev)
            current = tail if _joined_len(tail + [sentence]) <= chunk_size else []
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


# --------------------------------------------------------------------------- loading


def iter_pages(path: Path) -> Iterator[tuple[int | None, str]]:
    """Yield ``(page_number, raw_text)``; text files are a single page with number ``None``."""
    if path.suffix.lower() == ".pdf":
        import pymupdf  # PyMuPDF extracts Devanagari more reliably than pure-Python parsers

        with pymupdf.open(path) as doc:
            for i, page in enumerate(doc, start=1):
                yield i, page.get_text("text")
    else:
        yield None, path.read_text(encoding="utf-8", errors="ignore")


def load_chunks(data_dir: Path, chunk_size: int, overlap: int) -> list[Chunk]:
    """Load and chunk every supported file under ``data_dir``.

    Chunks never cross page boundaries, so every citation points to one exact page.
    """
    files = sorted(
        p
        for p in data_dir.rglob("*")
        if p.suffix.lower() in SUPPORTED_EXTENSIONS and p.stem.lower() != "readme"
    )
    if not files:
        raise FileNotFoundError(f"No PDF/TXT/MD files found in {data_dir}")

    chunks: list[Chunk] = []
    for path in files:
        source = path.relative_to(data_dir).as_posix()
        before = len(chunks)
        for page, raw in iter_pages(path):
            for text in chunk_text(clean_text(raw), chunk_size, overlap):
                if len(text) >= 30:  # drop headers, page numbers and other fragments
                    chunks.append(Chunk(id=len(chunks), text=text, source=source, page=page))
        logger.info("%-50s -> %d chunks", source, len(chunks) - before)
        if len(chunks) == before:
            logger.warning("No text extracted from %s (scanned PDF? needs OCR)", source)
    return chunks


# --------------------------------------------------------------------------- embedding + index


def embed_passages(texts: list[str], cfg: Settings) -> np.ndarray:
    """Embed passages with e5. e5 was trained with "passage: " / "query: " prefixes; omitting
    them measurably hurts retrieval. Vectors are L2-normalised so inner product = cosine."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(cfg.embed_model, device=cfg.device)
    vectors = model.encode(
        [f"passage: {t}" for t in texts],
        batch_size=cfg.embed_batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    return np.asarray(vectors, dtype="float32")


def build_index(cfg: Settings = settings, dry_run: bool = False) -> list[Chunk]:
    """Run the full ingestion pipeline and write the index files to ``cfg.index_dir``."""
    start = time.perf_counter()
    chunks = load_chunks(cfg.data_dir, cfg.chunk_size, cfg.chunk_overlap)
    lengths = [len(c.text) for c in chunks]
    logger.info(
        "%d chunks | avg %.0f chars | max %d chars", len(chunks), np.mean(lengths), max(lengths)
    )

    if dry_run:
        for c in chunks[:3]:
            print(f"\n--- chunk {c.id} | {c.source} p.{c.page} | {len(c.text)} chars ---\n{c.text}")
        return chunks

    import faiss

    vectors = embed_passages([c.text for c in chunks], cfg)
    # Exact search is fast enough for <~1M vectors and needs no training; switch to
    # IndexHNSWFlat / IVF only when the corpus grows.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    cfg.index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(cfg.faiss_path))
    cfg.chunks_path.write_text(
        json.dumps([asdict(c) for c in chunks], ensure_ascii=False, indent=1), encoding="utf-8"
    )
    cfg.meta_path.write_text(
        json.dumps(
            {
                "embed_model": cfg.embed_model,
                "chunk_size": cfg.chunk_size,
                "chunk_overlap": cfg.chunk_overlap,
                "num_chunks": len(chunks),
                "dim": int(vectors.shape[1]),
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Saved index to %s in %.1fs", cfg.index_dir, time.perf_counter() - start)
    return chunks


def main() -> None:
    from dataclasses import replace

    parser = argparse.ArgumentParser(description="Build the FAISS index from documents.")
    parser.add_argument("--data-dir", type=Path, help="override DATA_DIR")
    parser.add_argument("--index-dir", type=Path, help="override INDEX_DIR")
    parser.add_argument("--dry-run", action="store_true", help="chunk only, no embedding")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = settings
    if args.data_dir:
        cfg = replace(cfg, data_dir=args.data_dir.resolve())
    if args.index_dir:
        cfg = replace(cfg, index_dir=args.index_dir.resolve())
    build_index(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
