"""Fast unit tests for the pure-Python parts (no models, no network).

Run: pytest -q
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate import is_relevant, parse_score, retrieval_metrics  # noqa: E402
from ingest import chunk_text, clean_text, split_sentences, tokenize  # noqa: E402
from rag import RetrievedChunk, detect_language, extract_citations, reciprocal_rank_fusion  # noqa: E402


def _chunk(source: str, page: int | None) -> RetrievedChunk:
    return RetrievedChunk(id=0, text="", source=source, page=page, score=0.0)


# ------------------------------------------------------------------ ingestion


def test_split_sentences_handles_hindi_danda() -> None:
    text = "उपभोक्ता के अधिकार हैं। शिकायत दो वर्ष में करें। Section 69 applies."
    assert split_sentences(text) == [
        "उपभोक्ता के अधिकार हैं।",
        "शिकायत दो वर्ष में करें।",
        "Section 69 applies.",
    ]


def test_clean_text_unwraps_lines_and_keeps_paragraphs() -> None:
    raw = "The con-\nsumer may file\na complaint.\n\nNext para."
    assert clean_text(raw) == "The consumer may file a complaint.\n\nNext para."


def test_chunks_respect_size_and_overlap() -> None:
    sentences = [f"Sentence number {i} talks about consumer rights in India." for i in range(60)]
    chunks = chunk_text(" ".join(sentences), chunk_size=800, overlap=150)
    assert len(chunks) > 1
    assert all(len(c) <= 800 for c in chunks)
    for prev, nxt in zip(chunks, chunks[1:]):
        last_sentence = prev.split(". ")[-1]
        assert last_sentence.rstrip(".") in nxt  # trailing sentence carried over


def test_overlong_sentence_is_window_split() -> None:
    chunks = chunk_text("word " * 500, chunk_size=800, overlap=150)
    assert all(len(c) <= 800 for c in chunks)


def test_tokenize_keeps_devanagari_words_whole() -> None:
    assert tokenize("उपभोक्ता शिकायत। Section 35") == ["उपभोक्ता", "शिकायत", "section", "35"]


# ------------------------------------------------------------------ retrieval / generation helpers


def test_rrf_rewards_documents_ranked_high_in_both_lists() -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60)
    ids = [doc_id for doc_id, _ in fused]
    assert ids[0] == 1  # ranks 1 and 2
    assert ids[1] == 3  # ranks 3 and 1
    assert set(ids) == {1, 2, 3, 4}


def test_detect_language() -> None:
    assert detect_language("उपभोक्ता कौन है?") == "hi"
    assert detect_language("Who is a consumer?") == "en"
    assert detect_language("1234") == "en"


def test_extract_citations() -> None:
    assert extract_citations("A [1]. B [2][3]. C [1, 4]. D [9].", num_sources=5) == [1, 2, 3, 4]


# ------------------------------------------------------------------ evaluation helpers


def test_retrieval_metrics() -> None:
    chunks = [_chunk("a.pdf", 1), _chunk("b.pdf", 3), _chunk("b.pdf", 4)]
    assert retrieval_metrics(chunks, "b.pdf", None) == (1, 0.5)
    assert retrieval_metrics(chunks, "b.pdf", 4) == (1, 1 / 3)
    assert retrieval_metrics(chunks, "c.pdf", None) == (0, 0.0)


def test_is_relevant_matches_file_name_case_insensitively() -> None:
    assert is_relevant(_chunk("laws/CPA_2019.pdf", 2), "cpa_2019.pdf", None)


def test_parse_score() -> None:
    assert parse_score('Sure! {"score": 4, "reason": "minor gap"}') == (4, "minor gap")
    assert parse_score("Score: 3")[0] == 3
    assert parse_score("no idea")[0] is None
