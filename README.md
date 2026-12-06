# On-Premise RAG Chatbot

> Ask questions about your PDF documents — fully local, no API keys, no cloud, no data leaving your machine.
> Evaluated on a held-out test set over two EU regulations.

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=flat&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C?style=flat)
![Ollama](https://img.shields.io/badge/Ollama-local-black?style=flat)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

---

<img width="1912" height="909" alt="image" src="https://github.com/user-attachments/assets/67be64c5-c323-4486-b785-203d54b9c80d" />


---

## Why this project?

Most RAG chatbots require sending your documents to external APIs. This one doesn't.
It was built for **organisations handling sensitive documents** that cannot or will not use cloud AI services.
Everything runs on your hardware: a 3B generator and an embedding model via Ollama, ChromaDB on disk.

The knowledge base is the English text of two EU regulations: the European Health Data Space
(Regulation (EU) 2025/327, EHDS) and the GDPR (Regulation (EU) 2016/679). Any text-based PDFs work.

The project is as much about **measuring** a small local RAG system honestly as about building it: a code review
([REVIEW.md](REVIEW.md)), a decision log ([DECISIONS.md](DECISIONS.md)), an experiment log
([EXPERIMENTS.md](EXPERIMENTS.md)) and a frozen held-out test set.

---

## Evaluation

### What the evaluation shows

1. **Unanswerable questions are refused instead of answered with an invented fact:** 6 / 7 on the held-out set,
   14 / 15 on the dev set. Most of them are near misses, where the topic is in the documents but the asked fact is not.
2. **Ranking is the retrieval bottleneck.** The right page is often retrieved but ranked low: on the holdout,
   Recall@10 is 11 / 18 while Recall@1 is 3 / 18 (MRR 0.341, n = 18). Questions that need two passages are rarely
   covered in full (Recall@10 2 / 5 on the holdout, 1 / 10 on dev).
3. **The similarity threshold does not separate near misses.** Scores of answerable and unanswerable questions
   overlap: on the holdout, the threshold alone refuses 1 / 7 unanswerable questions at 0.65, and still 1 / 7 at 0.75,
   where it already refuses 12 / 18 answerable ones.
4. **The refusals come from the `NO_ANSWER` instruction in the prompt:** end to end 6 / 7 unanswerable questions
   are refused, against 1 / 7 by the threshold. The same instruction makes the 3B generator over-cautious: it also
   refuses 7 / 18 answerable holdout questions, the largest loss in the results.

### Final result: held-out test set

25 questions never used during development (18 answerable, 7 unanswerable), run once with the frozen
configuration (qwen2.5:3b at temperature 0, nomic-embed-text, cosine threshold 0.65, top 10).
Source: [`eval/runs/holdout/RESULTS.md`](eval/runs/holdout/RESULTS.md). Shares with a base below 30 are given as
fractions only.

| Metric | Holdout (25) | Dev, for context (50) |
|---|---|---|
| **Unanswerable questions refused** | **6 / 7** | 14 / 15 |
| **Answerable questions refused (false refusals)** | **7 / 18** | 6 / 35 (17%) |
| Answerable questions answered | 11 / 18 | 29 / 35 (83%) |
| **Answers judged correct** (of answered) | **5 / 11** | 14 / 29 |
| Answers judged faithful to retrieved passages (judge-only) | 7 / 11 | 16 / 29 |
| Retrieval Recall@5 (answerable; n = 18 / 35) | 8 / 18 | 19 / 35 (54%) |
| Retrieval Recall@10 (answerable; n = 18 / 35) | 11 / 18 | 22 / 35 (63%) |
| Retrieval MRR (answerable; n = 18 / 35) | 0.341 | 0.482 |
| Recall@10, multi-passage questions (n = 5 / 10) | 2 / 5 | 1 / 10 |
| Errors | 0 / 25 | 0 / 50 |
| Latency per question (median / p95) | 2.9 s / 8.2 s | 3.8 s / 8.8 s |

Dev numbers come from [`eval/runs/baseline/RESULTS.md`](eval/runs/baseline/RESULTS.md). The dev set was used to
choose the configuration; the holdout was read once, after the configuration was frozen
([DECISIONS.md D-024](DECISIONS.md)). With 18 answerable and 7 unanswerable holdout items, one item is 6 or 14
percentage points, so small differences between the columns are noise.

### Judge validation

Answer correctness is scored by an LLM judge (Claude via the Claude Code CLI, blind, no tools, binary rubric).
Requested as `sonnet`, the CLI reported the model **`claude-opus-5-5`** for every verdict. On 10 dev answers labelled
by hand, the judge's `correct` verdict agreed **9 / 10, Cohen's kappa 0.80**. The one disagreement shows the judge is
slightly **more lenient**: it accepted an answer that gave the GDPR's 72-hour breach rule but left out its
exception. The `faithful` verdict was not human-labelled and is **judge-only**.

### Method

- **Test sets:** questions, reference answers and evidence were **generated with Claude**; the holdout set was
  generated in a separate session that never saw the experiments. Both sets were **verified automatically** against
  the PDFs by `eval/verify_testset.py` (every evidence quote verbatim on its stated page, no 4+ word overlap between
  question and passage) and **reviewed** for duplicates and label quality; the review found 3 holdout questions
  that duplicated dev questions, which were replaced. Three types: single-passage, multi-passage (including
  questions that need both regulations) and unanswerable — mostly *near misses* where the topic is in the
  documents but the specific fact is not.
- **Retrieval** is scored at page level on the unfiltered top 10 (Recall@k, MRR; a multi-passage question counts
  only when all its pages are retrieved). **Refusals** are measured end to end at the configured threshold, and as
  a threshold curve from retrieval scores alone.
- Runs are never overwritten and record config, git commit and test-set hash
  ([`eval/run_eval.py`](eval/run_eval.py), [`eval/report.py`](eval/report.py)).
- Design decisions: [DECISIONS.md](DECISIONS.md) (D-021, D-022, D-024). All runs and their interpretation:
  [EXPERIMENTS.md](EXPERIMENTS.md). Code review that preceded the evaluation: [REVIEW.md](REVIEW.md).

---

## Key findings

The threshold, ranking and refusal results are summarized under [What the evaluation shows](#what-the-evaluation-shows).
Two further findings:

- **Answer completeness is the next lever.** The judge accepted 5 / 11 answered holdout questions and 14 / 29 on
  dev. Typical failures are missing facts in multi-passage answers, which follows from retrieval missing one of the
  two passages, and wrong article numbers ([EXPERIMENTS.md](EXPERIMENTS.md) E-000).
- **nomic-embed-text task prefixes were measured and rejected.** With `search_document:` / `search_query:` prefixes,
  dev Recall@5 fell from 19 / 35 to 17 / 35 and MRR from 0.482 to 0.414
  ([`eval/runs/prefixes/RESULTS.md`](eval/runs/prefixes/RESULTS.md), EXPERIMENTS.md E-001). The option remains,
  off by default.

---

## Limitations

- **Small, synthetic test sets.** The questions were generated with Claude and verified against the PDFs, not
  collected from real users, so they are accurate but not representative. 50 dev and 25 holdout questions.
  Next step: a new, larger test set (the holdout set has been used).
- **3B generator.** A 3B model keeps memory low on local hardware (qwen2.5:3b: about 3.1 GB at an 8192-token
  context, [D-017](DECISIONS.md)), but it is over-cautious and often incomplete on multi-part questions: it refuses
  7 / 18 answerable holdout questions. Next step: a 7B–8B generator.
- **Prompt injection.** Mitigated by a system prompt that marks passages as untrusted data, delimited passages with
  tag-like text stripped, and links and images rendered inert in the UI; like in any LLM system, not fully
  preventable. In a red-team test with a strong instruction planted in a PDF, the 3B model followed it in 5 / 5
  tries; the mitigations reduce the impact (no clickable links or images in the UI), but a 3B model does not
  reliably separate instructions from data ([DECISIONS.md D-015](DECISIONS.md), [D-018](DECISIONS.md)).
  Only ingest trusted PDFs.
- **Coverage of the test sets.** Questions were generated mostly from articles; 12 / 50 dev items cite a recital, and
  annexes appear only as EHDS Annex I.
- **German questions.** The corpus is English, so a German question is cross-lingual retrieval (German query
  against English chunks, [DECISIONS.md D-002](DECISIONS.md)). On a small synthetic test PDF, relevant German
  questions scored a cosine similarity of 0.46–0.49, below the 0.65 threshold and below off-topic questions
  ([D-014](DECISIONS.md)); the test sets are English only, so this is not measured on the regulations. Next step:
  German test questions before any change.
- **Follow-up questions and scanned PDFs.** Retrieval uses only the current question's wording (no query rewriting),
  so a follow-up such as "and paragraph 2?" is retrieved without its context; this is not measured yet. PDFs are
  read with pypdf without OCR, so scanned PDFs need OCR first. Next step: query rewriting with multi-turn test cases.

---

## Next steps

1. **Hybrid retrieval (BM25 + embeddings) and a cross-encoder reranker**, to fix ranking: legal text is full of exact
   terms and article numbers that keyword search finds well. Confirmed on a new test set, because the current
   holdout set has been used.
2. **MCP server** over the stateless `answer()` function ([DECISIONS.md D-025](DECISIONS.md)).
3. **Larger generator model** (7B–8B) to reduce false refusals and incomplete answers.
4. **Query rewriting** for follow-up questions and multi-passage questions.

Each change should be tried on the dev set first and confirmed on a new, unseen test set.

---

## Architecture

```
┌──────────────────────────────────────────────────┐
│                INGESTION  (once)                 │
│                                                  │
│   PDF files (documents/)                         │
│       │  pypdf, one document per page            │
│       ▼                                          │
│   RecursiveCharacterTextSplitter                 │
│   (500 chars, 100 overlap, per page)             │
│   chunk id = <file>:p<page>:c<index>             │
│       │                                          │
│       ▼                                          │
│   nomic-embed-text  →  ChromaDB (cosine space)   │
└──────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────┐
│             INFERENCE  (per question)            │
│                                                  │
│   Question (+ history owned by the caller)       │
│       │                                          │
│       ▼                                          │
│   nomic-embed-text → ChromaDB top-10             │
│   keep chunks with cosine similarity ≥ 0.65      │
│       │            └─ none → refuse (no LLM call)│
│       ▼                                          │
│   Token budget (num_ctx 8192): passages first,   │
│   then the most recent history turns             │
│       │                                          │
│       ▼                                          │
│   qwen2.5:3b: system rules + <passages> +        │
│   question last  →  answer or NO_ANSWER          │
│       │                                          │
│       ▼                                          │
│   Result(answer, refused, sources, chunks, error)│
└──────────────────────────────────────────────────┘
```

| Layer          | Technology                           |
|----------------|--------------------------------------|
| Language model | qwen2.5:3b via Ollama                |
| Embeddings     | nomic-embed-text via Ollama          |
| Vector store   | ChromaDB (cosine distance)           |
| Orchestration  | LangChain 1.x (core, chroma, ollama) |
| PDF parsing    | pypdf                                |
| UI             | Streamlit                            |
| Evaluation     | own harness, Claude Code CLI judge   |
| Tests / lint   | pytest, ruff, GitHub Actions         |
| Deployment     | Docker Compose (Ollama on the host)  |
| Tracing        | Langfuse, opt-in, content masked     |

Design highlights: a **stateless core** (`RAGPipeline.answer(question, history=None)` returns
`Result(answer, refused, sources, chunks, error)`), **explicit refusals** (`NO_ANSWER` → `refused=True`, no
sources), **chunk-level citations** with file, physical page, printed page label and score, and an **explicit
context window** with a token budget. Every decision with alternatives and trade-offs is in
[DECISIONS.md](DECISIONS.md).

---

## Project Structure

```
rag-chatbot/
├── app.py               # Streamlit UI; keeps chat history in session state
├── rag_pipeline.py      # Stateless retrieval + generation, Result types, prompt, token budget
├── ingest.py            # PDF loading, chunking with stable ids, embedding, ChromaDB storage
├── models.py            # Ollama model and vector-store factories, startup model check
├── config.py            # All settings, overridable with RAG_* environment variables
├── safe_markdown.py     # Neutralizes links/images before rendering model output
├── observability.py     # Opt-in Langfuse tracing with masked content (off without keys)
├── eval/                # Test sets, verifier, run/report/judge scripts, runs/ with all results
├── tests/               # Offline test suite (no Ollama needed)
├── Dockerfile           # App image (Ollama stays on the host)
├── docker-compose.yml   # App + ChromaDB volume, Ollama via host.docker.internal
├── REVIEW.md            # Code review findings
├── DECISIONS.md         # Decision log
├── EXPERIMENTS.md       # Evaluation runs and results
└── documents/           # Place your PDF files here (not committed)
```

> `vector_store/` is generated by `ingest.py` and not committed to git.

---

## Setup

Two ways to run it: with Docker (below), or locally with Python (steps 1–5). Both use Ollama on your machine.

### Quick start with Docker

Ollama runs on the host, the app in a container; the ChromaDB data lives in a Docker volume.

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
git clone https://github.com/SuleimanAlbalkhi/rag-chatbot.git
cd rag-chatbot
# put your PDFs into documents/
docker compose build
docker compose run --rm app python ingest.py     # add --reset to rebuild
docker compose up -d                             # http://localhost:8501
```

The container reaches Ollama at `host.docker.internal:11434`. On Linux, start Ollama with `OLLAMA_HOST=0.0.0.0`
so the container can reach it. The port is bound to `127.0.0.1` only. Design: [DECISIONS.md D-028](DECISIONS.md).

Streamlit sends usage statistics from the browser by default; this project turns them off in both setups
(`.streamlit/config.toml` locally, an environment variable in the image).

### Local setup with Python

#### Prerequisites

- Python 3.12+ (tested on 3.13 and 3.14)
- [Ollama](https://ollama.com/download) installed and running locally

#### 1. Pull required models

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

#### 2. Clone and install

```bash
git clone https://github.com/SuleimanAlbalkhi/rag-chatbot.git
cd rag-chatbot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

#### 3. Add your documents

Place one or more text-based `.pdf` files into the `documents/` folder. Scanned PDFs need OCR first.

#### 4. Build the vector store

```bash
python ingest.py
```

To rebuild from scratch (after adding PDFs, or after upgrading from an older version of this project):

```bash
python ingest.py --reset
```

Ingestion stops with a report if any PDF cannot be read. To ingest the readable ones anyway:

```bash
python ingest.py --reset --skip-failed
```

Stop the Streamlit app before `--reset`; on Windows the open store cannot be deleted.

#### 5. Start the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Reproducing the evaluation

```bash
pip install -r requirements-dev.txt
python eval/verify_testset.py eval/dev.jsonl                          # check the test set against the PDFs
python eval/run_eval.py --testset eval/dev.jsonl --run-name my-run    # add --retrieval-only to skip the LLM
python eval/report.py --run my-run                                    # writes eval/runs/my-run/RESULTS.md
python eval/judge.py --run my-run                                     # needs a Claude Code CLI login
```

Run names must be new; existing runs are never overwritten. The holdout set is reserved for a final run
(`--final`) and must not be used for tuning.

---

## Configuration

Every setting lives in `config.py` and can be overridden with an environment variable:

| Variable | Default | Meaning |
|---|---|---|
| `RAG_LLM_MODEL` | `qwen2.5:3b` | Ollama generation model |
| `RAG_EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model (changing it requires `--reset`) |
| `RAG_EMBED_PREFIXES` | off | nomic task prefixes (measured and rejected, E-001; requires its own store) |
| `RAG_OLLAMA_BASE_URL` | unset | Ollama URL; when unset, `OLLAMA_HOST` or `localhost:11434` |
| `RAG_LLM_TEMPERATURE` | `0.1` | Sampling temperature (evaluation runs use 0) |
| `RAG_NUM_CTX` | `8192` | Context window requested from Ollama |
| `RAG_NUM_PREDICT` | `1024` | Maximum answer length in tokens |
| `RAG_TOP_K` | `10` | Chunks retrieved per question |
| `RAG_SCORE_THRESHOLD` | `0.65` | Minimum cosine similarity of a chunk |
| `RAG_MAX_HISTORY_TURNS` | `10` | History turns considered (before the token budget) |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `500` / `100` | Chunking, in characters (changing requires `--reset`) |
| `RAG_DOCUMENTS_DIR` | `documents/` | PDF input folder |
| `RAG_VECTOR_STORE_DIR` | `vector_store/` | ChromaDB folder |
| `RAG_COLLECTION_NAME` | `rag_documents` | ChromaDB collection |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | unset | Tracing is on only when both are set (see [Observability](#observability)) |
| `LANGFUSE_BASE_URL` | `https://cloud.langfuse.com` | Langfuse instance; set it to a self-hosted one to keep traces in-house |
| `LANGFUSE_TRACING_ENVIRONMENT` | `local` | Environment label in Langfuse |
| `RAG_TRACING_CAPTURE_CONTENT` | off | Send questions, passages and answers unmasked (synthetic data only) |
| `RAG_TRACING_HMAC_KEY` | unset | Key for the HMAC session reference; unset: traces carry no session reference |

---

## Observability

Tracing is **off by default**. Without Langfuse keys the SDK is not even imported and the pipeline opens no
connection, so nothing about your questions leaves the machine; a test enforces this (`tests/test_observability.py`).

Setting `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` turns on one [Langfuse](https://langfuse.com) trace per
question: retrieval statistics (chunks retrieved and sent, top score, refused, error kind), model name, token counts
and timings. **Content is masked** before export: questions, passages, history and answers are replaced by
`[redacted]`, every attribute not on an allowlist is dropped, and the session id is sent only as a keyed HMAC.
Point `LANGFUSE_BASE_URL` at a self-hosted Langfuse instance and the traces stay on your own infrastructure too.
Design and trade-offs: [DECISIONS.md D-027](DECISIONS.md).

---

## Development

```bash
pip install -r requirements-dev.txt
pytest              # offline: fake embeddings and LLM, no Ollama needed
ruff check .
ruff format .
```

CI (GitHub Actions) runs lint, format check and tests on Python 3.12 and 3.13, and builds the Docker image.

---

## License

MIT

---

**Suleiman Albalkhi** · AI Engineering & Process Automation
