# Indian Consumer Law Assistant (English + हिन्दी)

Ask a question about Indian consumer law in English or Hindi and get an answer that cites the exact page it came
from. The assistant uses only the documents you give it, and says so when they don't contain the answer.

![The assistant answering a question about the complaint time limit, with the cited passages alongside](docs/screenshot.png)

- **Bilingual:** a Hindi question can be answered from an English document, and the reply is in Hindi.
- **Checkable:** every answer shows the passages it cites, with file name and page number.
- **Honest about gaps:** off-topic questions get "I couldn't find this in the provided documents."
- **Three ways to use it:** web app, command line and REST API.

_This tool gives legal information, not legal advice._

## Quick start

You need Python 3.11, a free [Groq API key](https://console.groq.com/keys) and about 1 GB of disk space for the
embedding model, plus room for the Python packages. The optional reranker needs another 2.3 GB.

**1. Install** (Windows PowerShell, from the project folder)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```

On macOS or Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`, and `cp` in place of `copy`.

**2. Configure.** Open `.env` and set `LLM_API_KEY`. To skip the 2.3 GB reranker, also change these two lines:

```ini
USE_RERANKER=false
FINAL_K=15
```

Without the reranker the right passage often ranks below the top 5, so `FINAL_K=15` sends the LLM more passages.

**3. Add documents.** Put PDF, TXT or MD files in `data/`. [data/README.md](data/README.md) lists official sources.

**4. Build the index.** Run this again whenever the documents change.

```powershell
.\.venv\Scripts\python.exe ingest.py
```

**5. Start the app**, then open http://127.0.0.1:7860. Press `Ctrl+C` to stop it.

```powershell
.\.venv\Scripts\python.exe app.py
```

## Other ways to use it

### Command line

```powershell
.\.venv\Scripts\python.exe rag.py "Who is a consumer?" --mode dense --no-reranker
```

Leave out both options to use hybrid search with the reranker.

### REST API

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --port 8000
```

Interactive docs are at http://127.0.0.1:8000/docs. `GET /health` reports status, and `POST /ask` answers a question:

```json
{"question": "Who can file a complaint?", "mode": "dense", "use_reranker": false}
```

`use_reranker` defaults to `true` in the API, whatever `.env` says, so send `false` if you skipped the reranker.

## How it works

```mermaid
flowchart LR
    subgraph Index["Build the index (ingest.py)"]
        A[PDF / TXT / MD] --> B[Clean text] --> C[Split into chunks] --> D[(FAISS + chunks.json)]
    end
    subgraph Ask["Answer a question (rag.py)"]
        Q[Question] --> S1[Meaning search]
        Q --> S2[Keyword search]
        S1 --> F[Merge rankings]
        S2 --> F
        F --> R[Rerank, optional]
        R --> L[LLM answers from<br/>numbered passages]
        L --> O[Answer + cited pages]
    end
    D --> S1
    D --> S2
```

| Part | Choice | Why |
|---|---|---|
| Embeddings | multilingual-e5-base | Puts Hindi and English in one vector space and runs on a CPU. |
| Chunks | Up to 800 characters, 150 overlap, never across pages | Keeps sentences whole where possible, and ties each citation to one page. |
| Hindi text | NFC normalisation, Devanagari-aware tokeniser, splits on `।` | Python's `\w` breaks words such as `उपभोक्ता` at vowel signs. |
| Search | FAISS (meaning) + BM25 (keywords) | Meaning search handles paraphrases; BM25 catches exact terms such as "Section 35". |
| Merging | Reciprocal Rank Fusion, k=60 | Uses ranks only, so the two score scales need no calibration. |
| Reranker | bge-reranker-v2-m3 over the top 20 | Reads question and passage together: more precise, but too slow for every chunk. |
| LLM | Any OpenAI-compatible endpoint | Switching between Groq and Ollama is an `.env` change. |

## Settings

All settings live in `.env`; [.env.example](.env.example) lists every one.

| Setting | Default | What it does |
|---|---|---|
| `LLM_API_KEY` | none | Key for the LLM provider |
| `LLM_BASE_URL`, `LLM_MODEL` | Groq, `qwen/qwen3.8-27b` | Provider and model |
| `USE_RERANKER` | `true` | Reranking in the web app. When off, the app defaults to meaning (dense) search. |
| `RETRIEVE_K` | `20` | Candidates found by search |
| `FINAL_K` | `5` | Passages sent to the LLM |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `800`, `150` | Chunking in characters; rebuild the index after a change |

**To run the LLM locally,** install [Ollama](https://ollama.com), run `ollama pull qwen2.5:7b`, and set
`LLM_BASE_URL=http://localhost:11434/v1`, `LLM_API_KEY=ollama` and `LLM_MODEL=qwen2.5:7b`.

## Tests and evaluation

The unit tests need no models or API key:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

`evaluate.py` scores the system on the questions in `eval/questions.jsonl`. The four included questions only show the
format, so replace them with your own, checked against your documents.

```powershell
# Retrieval only, no LLM calls
.\.venv\Scripts\python.exe evaluate.py --retrieval-only --mode dense --no-reranker

# Full run: answers graded by a judge model
.\.venv\Scripts\python.exe evaluate.py --mode dense --no-reranker --sleep 2
```

It reports Hit@5 and MRR@5 for retrieval, and faithfulness and correctness (1–5) for answers. Results go to `results/`.
**No benchmark results have been published yet.**

## Project files

| File | Purpose |
|---|---|
| `app.py` | Web app (Gradio) |
| `api.py` | REST API (FastAPI) |
| `rag.py` | Search, reranking and answering; also the command line tool |
| `ingest.py` | Reads documents and builds the index |
| `prompts.py` | Instructions for the LLM and the judge |
| `evaluate.py` | Evaluation |
| `config.py` | Loads settings from `.env` |
| `tests/`, `eval/`, `data/` | Unit tests, evaluation questions, your documents |

## Troubleshooting

| Problem | Fix |
|---|---|
| `No PDF/TXT/MD files found` | Add at least one document to `data/`. |
| `No index in ...` | Run `ingest.py`. |
| Port 7860 is in use | Stop the other copy, or run `$env:GRADIO_SERVER_PORT="7861"` before starting. |
| "Couldn't find this" for something that is in the documents | Choose **Meaning (dense)** under Search settings, raise `FINAL_K`, or turn on the reranker. |
| Garbled Hindi from a PDF | The PDF uses a legacy font. Use a Unicode version. Check with `ingest.py --dry-run`. |
| No text from a PDF | It is probably a scan and needs OCR first. |

## Deploy to Hugging Face Spaces

1. Create a Space with the **Gradio** SDK.
2. Under **Settings → Variables and secrets**, add `LLM_API_KEY` as a secret. Add `USE_RERANKER=false` and
   `FINAL_K=15` as variables for a lighter start-up.
3. Add this to the very top of the README you upload:
   ```yaml
   ---
   title: Indian Consumer Law Assistant
   sdk: gradio
   sdk_version: "5.50.0"
   app_file: app.py
   ---
   ```
4. Upload the project **without `.env`**, which contains your key:
   ```powershell
   hf auth login
   hf upload <username>/<space-name> . --repo-type=space --exclude ".env" ".venv/*" "index/*" "results/*" "__pycache__/*"
   ```

The Space builds the index on first start, so the first boot takes a few minutes.

## Limitations

- Each question is searched on its own, so follow-ups such as "and the penalty?" need the full question again.
- Hindi written in Roman letters is treated as English.
- Citations come from the LLM and are not verified automatically. Check the passage before relying on an answer.
- Answers are only as current as the documents in `data/`. Later amendments are not included unless you add them.
