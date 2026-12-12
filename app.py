"""Gradio chat UI: the conversation on the left, the passages behind the answer on the right.

Usage:
    python app.py        # http://127.0.0.1:7860

Also the entry point on Hugging Face Spaces. If no index exists it is built at start-up from
DATA_DIR, so the Space only needs the PDFs committed, not the binary index.
"""
from __future__ import annotations

import html
import logging
import os
from typing import Any

import gradio as gr
from openai import APIConnectionError, AuthenticationError, RateLimitError

from config import settings
from rag import RAGPipeline, RAGResponse, RetrievedChunk

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

if not settings.faiss_path.exists():
    from ingest import build_index

    logging.info("No index found; building it from %s", settings.data_dir)
    build_index(settings)

pipeline = RAGPipeline()  # loaded once per process, shared by all users

EXAMPLES = [
    "What is the time limit for filing a consumer complaint?",
    "Who can file a complaint under the Consumer Protection Act, 2019?",
    "उपभोक्ता कौन है?",
    "उपभोक्ता शिकायत किस आयोग में दर्ज की जा सकती है?",
]

MODES = [
    ("Meaning + keywords (hybrid)", "hybrid"),
    ("Meaning (dense)", "dense"),
    ("Keywords (bm25)", "bm25"),
]
# Hybrid relies on the reranker to sort out its mixed candidate list; without it, dense is the
# safer default.
DEFAULT_MODE = "hybrid" if settings.use_reranker else "dense"

EMPTY_SOURCES = (
    '<div class="src-empty">Ask a question and the passages behind the answer will appear here, '
    "with their page numbers.</div>"
)
LOADING_SOURCES = '<div class="src-empty" role="status">Searching the documents…</div>'

# System fonts only: no web-font download, and Nirmala UI / Noto render Devanagari properly.
THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_md,
    font=["Segoe UI", "Nirmala UI", "Noto Sans Devanagari", "system-ui", "sans-serif"],
    font_mono=["Consolas", "ui-monospace", "monospace"],
).set(
    body_text_color_subdued="*neutral_600",
    body_text_color_subdued_dark="*neutral_400",
    button_primary_background_fill="*primary_700",
    button_primary_background_fill_hover="*primary_800",
    button_primary_background_fill_dark="*primary_700",
    button_primary_background_fill_hover_dark="*primary_600",
    button_primary_text_color="white",
    button_primary_text_color_dark="white",
)

CSS = """
.gradio-container { max-width: 1240px !important; width: 100% !important; margin: 0 auto !important; }
.gradio-container main { width: 100%; }
.dark { color-scheme: dark; }
#chat .placeholder { text-align: center; }
#ask-row textarea { scrollbar-width: none; }
#header h1 { font-size: 1.7rem; line-height: 1.5; margin: 0; font-weight: 650; }
#header p { margin: .15rem 0 0; color: var(--body-text-color-subdued); line-height: 1.6; }
#ask-row { align-items: stretch; }
#sources-title h2 { font-size: 1.05rem; margin: 0; line-height: 1.5; }
#sources { max-height: 560px; overflow-y: auto; }
#timings { color: var(--body-text-color-subdued); font-size: .85rem; }
.src-empty { padding: 1.25rem; border: 1px dashed var(--border-color-primary);
  border-radius: 8px; color: var(--body-text-color-subdued); line-height: 1.6; }
.src { border: 1px solid var(--border-color-primary); border-radius: 8px;
  background: var(--background-fill-secondary); margin-bottom: .6rem; }
.src summary, .src-more > summary { cursor: pointer; padding: .65rem .85rem; line-height: 1.5; }
.src summary:focus-visible, .src-more > summary:focus-visible {
  outline: 2px solid var(--primary-500); outline-offset: 2px; border-radius: 6px; }
.src .num { font-weight: 700; margin-right: .35rem; }
.src.cited .num { color: var(--primary-700); }
.dark .src.cited .num { color: var(--primary-300); }
.src .page { color: var(--body-text-color-subdued); }
.src .body { padding: 0 .85rem .8rem; line-height: 1.65; font-size: .93rem;
  overflow-wrap: anywhere; }
.src-more > summary { color: var(--body-text-color-subdued); padding-left: .2rem; }
"""


def _source_card(number: int, chunk: RetrievedChunk, cited: bool, is_open: bool) -> str:
    page = f' <span class="page">page {chunk.page}</span>' if chunk.page is not None else ""
    return (
        f'<details class="src{" cited" if cited else ""}"{" open" if is_open else ""}>'
        f'<summary><span class="num">[{number}]</span>{html.escape(chunk.source)}{page}</summary>'
        f'<div class="body">{html.escape(chunk.text)}</div></details>'
    )


def format_sources(resp: RAGResponse) -> str:
    """Cited passages first; everything else the LLM was shown goes in one collapsed group."""
    if not resp.sources:
        return '<div class="src-empty">No relevant passages were found.</div>'
    numbered = list(enumerate(resp.sources, start=1))
    cited = [(i, s) for i, s in numbered if i in resp.cited]
    others = [(i, s) for i, s in numbered if i not in resp.cited]

    parts = [_source_card(i, s, cited=True, is_open=n < 2) for n, (i, s) in enumerate(cited)]
    if not cited:
        parts.append('<div class="src-empty">The answer does not cite any passage.</div>')
    if others:
        cards = "".join(_source_card(i, s, cited=False, is_open=False) for i, s in others)
        label = "passage" if len(others) == 1 else "passages"
        parts.append(
            f'<details class="src-more"><summary>{len(others)} other {label} checked, not cited'
            f"</summary>{cards}</details>"
        )
    return "".join(parts)


def format_timings(resp: RAGResponse) -> str:
    total = resp.timings_ms.get("total_ms", 0) / 1000
    steps = " · ".join(
        f"{name} {resp.timings_ms[key] / 1000:.1f}s"
        for key, name in (("retrieve_ms", "search"), ("rerank_ms", "rerank"), ("llm_ms", "writing"))
        if key in resp.timings_ms
    )
    return f"Answered in {total:.1f}s ({steps})"


def friendly_error(exc: Exception) -> str:
    """Say what went wrong and what to do; the full traceback goes to the terminal log."""
    if isinstance(exc, AuthenticationError):
        return "The LLM provider rejected the API key. Check `LLM_API_KEY` in `.env`, then restart the app."
    if isinstance(exc, RateLimitError):
        return "The LLM provider's rate limit was reached. Wait a minute, then ask again."
    if isinstance(exc, APIConnectionError):
        return "Could not reach the LLM provider. Check your internet connection and `LLM_BASE_URL`."
    return "Something went wrong while answering. The details are in the terminal running the app."


def start_turn(message: str, history: list[dict[str, Any]]) -> tuple[Any, ...]:
    """Show the question immediately and lock the input while the answer is prepared."""
    message = (message or "").strip()
    if not message:
        return "", gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    return (
        message,
        history + [{"role": "user", "content": message}],
        gr.update(value="", interactive=False),
        gr.update(value="Answering…", interactive=False),
        LOADING_SOURCES,
        "",
    )


def finish_turn(
    message: str, history: list[dict[str, Any]], mode: str, use_reranker: bool
) -> tuple[Any, ...]:
    """Answer the pending question. Retrieval uses only this message (see README: limitations)."""
    if not message:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    try:
        resp = pipeline.answer(message, mode=mode, use_reranker=use_reranker)  # type: ignore[arg-type]
        reply, sources, timings = resp.answer, format_sources(resp), format_timings(resp)
    except Exception as exc:  # show a readable message in the UI instead of crashing
        logging.exception("answer failed")
        reply, sources, timings = f"⚠️ {friendly_error(exc)}", EMPTY_SOURCES, ""
    return (
        history + [{"role": "assistant", "content": reply}],
        gr.update(interactive=True),
        gr.update(value="Ask", interactive=True),
        sources,
        timings,
    )


def reset() -> tuple[Any, ...]:
    """Start a new conversation with the input unlocked."""
    return (
        "",
        [],
        gr.update(value="", interactive=True),
        gr.update(value="Ask", interactive=True),
        EMPTY_SOURCES,
        "",
    )


def pick_example(event: gr.SelectData) -> str:
    return event.value["text"]


num_docs = len({c["source"] for c in pipeline.chunks})
doc_label = "1 document" if num_docs == 1 else f"{num_docs} documents"

with gr.Blocks(title="Indian Consumer Law Assistant", theme=THEME, css=CSS) as demo:
    gr.HTML(
        "<h1>Indian Consumer Law Assistant · उपभोक्ता कानून सहायक</h1>"
        f"<p>Ask in English or Hindi. Answers come only from {doc_label} and cite the page. "
        "This is legal information, not legal advice.</p>",
        elem_id="header",
        padding=False,
    )
    pending = gr.State("")

    with gr.Row():
        with gr.Column(scale=3, min_width=340):
            chatbot = gr.Chatbot(
                type="messages",
                elem_id="chat",
                height=520,
                show_label=False,
                placeholder="### What would you like to know?\nअपना प्रश्न हिंदी या अंग्रेज़ी में पूछें",
                examples=[{"text": e} for e in EXAMPLES],
            )
            with gr.Row(elem_id="ask-row"):
                question = gr.Textbox(
                    placeholder="Type your question",
                    label="Your question",
                    show_label=False,
                    container=False,
                    max_lines=4,
                    autofocus=True,
                    scale=6,
                )
                send = gr.Button("Ask", variant="primary", scale=1, min_width=110)
            clear = gr.Button("New conversation", size="sm", variant="secondary")
        with gr.Column(scale=2, min_width=320):
            gr.Markdown("## Sources", elem_id="sources-title")
            sources = gr.HTML(EMPTY_SOURCES, elem_id="sources", padding=False)
            timings = gr.Markdown(elem_id="timings")
            with gr.Accordion("Search settings", open=False):
                mode = gr.Radio(MODES, value=DEFAULT_MODE, label="Search by")
                use_reranker = gr.Checkbox(
                    value=settings.use_reranker,
                    label="Rerank results",
                    info="More precise but slower. The first use downloads a 2.3 GB model.",
                )

    start_io = {
        "fn": start_turn,
        "inputs": [question, chatbot],
        "outputs": [pending, chatbot, question, send, sources, timings],
        "show_progress": "hidden",
    }
    finish_io = {
        "fn": finish_turn,
        "inputs": [pending, chatbot, mode, use_reranker],
        "outputs": [chatbot, question, send, sources, timings],
        "show_progress": "minimal",
        "show_progress_on": chatbot,
    }
    answering = [
        send.click(**start_io, api_name=False).then(**finish_io, api_name=False),
        question.submit(**start_io, api_name=False).then(**finish_io, api_name=False),
        chatbot.example_select(pick_example, None, question, show_progress="hidden", api_name=False)
        .then(**start_io, api_name=False)
        .then(**finish_io, api_name=False),
    ]
    # Both the button and the chat's own bin icon reset everything, and drop an answer that is
    # still being written so it cannot reappear in the new conversation.
    gr.on(
        [clear.click, chatbot.clear],
        reset,
        None,
        [pending, chatbot, question, send, sources, timings],
        cancels=answering,
        show_progress="hidden",
        api_name=False,
    )


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
    )
