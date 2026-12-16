<p align="center">
  <img src="docs/banner.svg" alt="GraphCite — GraphRAG Question Answering with Citations and Reasoning Paths" width="100%" />
</p>

<p align="center">
  <a href="https://graphcite.streamlit.app/"><img src="https://img.shields.io/badge/Live_Demo-graphcite.streamlit.app-2DD4BF?style=for-the-badge&logo=streamlit&logoColor=white" alt="Open the live demo" /></a>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" /></a>
  <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" /></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" /></a>
  <a href="https://www.trychroma.com/"><img src="https://img.shields.io/badge/ChromaDB-6E56CF?style=for-the-badge" alt="ChromaDB" /></a>
  <a href="https://networkx.org/"><img src="https://img.shields.io/badge/NetworkX-2E8B57?style=for-the-badge" alt="NetworkX" /></a>
  <a href="https://www.deepseek.com/"><img src="https://img.shields.io/badge/DeepSeek-4D6BFE?style=for-the-badge" alt="DeepSeek" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge" alt="MIT License" /></a>
</p>

<p align="center">
  <strong>GraphRAG Question Answering with Citations and Reasoning Paths</strong><br/>
  Upload documents → build a knowledge graph + vector index → ask questions → get cited answers with reasoning paths — <a href="https://graphcite.streamlit.app/"><strong>try the live demo</strong></a>.<br/>
  Compared against a plain Vector RAG baseline on a real 30-question benchmark.
</p>

<p align="center">
  <strong>Live demo:</strong> <a href="https://graphcite.streamlit.app/">graphcite.streamlit.app</a><br/>
  Live demo runs the Streamlit UI (demo mode, sample documents); full version with FastAPI + optional Neo4j runs locally via Docker.
</p>

<p align="center">
  <a href="#project-overview">Overview</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="https://graphcite.streamlit.app/">Live Demo</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#evaluation-real-numbers-only">Evaluation</a> ·
  <a href="https://github.com/miltonbabu">GitHub</a> ·
  <a href="https://www.linkedin.com/in/milton-babu/">LinkedIn</a>
</p>

<p align="center">
  <img src="docs/demo.gif" alt="GraphCite demo — Chat, Knowledge Graph, and Evaluation" width="880" />
</p>

<p align="center"><sub>Built by <strong>Milton Babu</strong> — <a href="https://github.com/miltonbabu">GitHub</a> · <a href="https://www.linkedin.com/in/milton-babu/">LinkedIn</a></sub></p>

---

## At a Glance

| | |
| :--- | :--- |
| **Problem** | Plain RAG misses multi-hop and global questions and can hallucinate without traceable evidence. |
| **Approach** | GraphRAG: knowledge graph + vector index + BM25 + community summaries + cross-encoder reranker. |
| **Answer style** | Evidence-only answers with `[doc p.N]` citations, graph reasoning paths, and explicit refusal. |
| **Interfaces** | Streamlit app (Chat, Show Graph, Compare, Evaluate) + FastAPI REST API + CLI. |
| **Benchmark** | 30 questions · 20 answerable · 5 multi-hop · 5 unanswerable · measured accuracy, citations, latency. |
| **Storage** | Local files, SQLite metadata, ChromaDB vectors, NetworkX graph (optional Neo4j export). |

---

## Table of Contents

- [Project Overview](#project-overview)
- [What I Built](#what-i-built)
- [Why / Problem](#why--problem)
- [Features](#features)
- [How It Works](#how-it-works)
- [App Walkthrough](#app-walkthrough)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Quick Start](#quick-start)
- [Evaluation (Real Numbers Only)](#evaluation-real-numbers-only)
- [Example Answer](#example-answer)
- [Limitations & Future Work](#limitations--future-work)
- [What I Learned](#what-i-learned)
- [License / Contact](#license--contact)

---

## Project Overview

Normal RAG (retrieval-augmented generation) finds a few similar text chunks and asks an LLM to answer. That works for simple factual questions, but it struggles when the answer needs facts linked across different places (multi-hop questions) or an overview of many documents (global questions).

This project implements a **GraphRAG question-answering system** from scratch:

1. Documents are parsed, chunked, embedded locally, and stored in ChromaDB.
2. An LLM extracts **entities and relations** from every chunk to build a **knowledge graph**.
3. **Louvain community detection** groups related entities and the LLM writes a short summary for each community.
4. Questions are answered by **hybrid retrieval** (vector search + BM25 + graph traversal + community summaries + reranker) with **citations**, **reasoning paths**, and **explicit refusal** when evidence is insufficient.
5. A **Streamlit app** and a **FastAPI REST API** expose the system, and an evaluation dashboard compares it against a plain vector-only RAG baseline on a 30-question benchmark.

> [!NOTE]
> The project also works **offline without an API key**: embeddings and retrieval run locally, and heuristic extraction/summaries replace the LLM so the demo remains runnable.

## What I Built

I designed and implemented the whole system end to end:

- **Document ingestion:** PDF / TXT / MD parsing with page numbers, overlapping chunking (800 chars / 150 overlap), local embeddings (`BAAI/bge-small-en-v1.5`), and persistent storage in ChromaDB.
- **Storage layer:** original files on disk, SQLite (`data/metadata.db`) for document metadata, ChromaDB for chunk vectors and community summaries, NetworkX JSON for the graph, plus optional Neo4j export via Docker.
- **Knowledge graph:** strict-JSON LLM entity/relation extraction with confidence, evidence, and chunk provenance; normalized entity deduplication; deterministic heuristic fallback when no API key is configured.
- **Community layer:** Louvain community detection, grounded fact sheets, and LLM-written community summaries stored as retrievable documents for global questions.
- **Hybrid retrieval:** query router (`local` / `multi-hop` / `global`), vector search, BM25 keyword search, 1–2 hop graph traversal, merge + deduplication, and cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`, toggleable).
- **Grounded answering:** evidence-only prompt with `[document p.page]` citations, graph reasoning paths, explicit refusal, and offline extractive fallback.
- **Interfaces:** Streamlit UI with **Chat** (per-chat delete, clear chat, suggested questions), **Show Graph** (interactive pyvis graph with entity search and reasoning-path highlight), **Compare** (Vector RAG vs GraphRAG), and **Evaluate** tabs; FastAPI endpoints for the same features; CLI for indexing, queries, visualization, and evaluation.
- **Evaluation harness:** 30-question benchmark (20 answerable, 5 multi-hop, 5 unanswerable) measuring accuracy, citation correctness, retrieval hit rate, refusal accuracy, and latency, exported to JSON/CSV with matplotlib charts.
- **Deliverables:** README, demo GIF, screenshots, Docker Compose for optional Neo4j, and Streamlit deployment support with secrets.

## Why / Problem

Plain vector RAG:

- fails **multi-hop questions** where evidence spans several facts or chunks;
- has no structured way to answer **global questions** like "summarize the main themes";
- can hallucinate when the retrieved chunks are weak.

GraphRAG addresses this by storing structured relations between entities, following those relations during retrieval, summarizing graph communities, and forcing every answer to stay tied to cited evidence — or refuse.

## Features

- PDF / TXT / MD upload, page-aware parsing, overlapping chunking with page citations
- Hybrid retrieval: vector search + BM25 keyword search + graph traversal + community summaries + cross-encoder reranker
- Query routing: `local`, `multi-hop`, and `global`
- LLM entity / relation extraction with deterministic offline fallback
- Louvain community detection + LLM-written community summaries for global questions
- Grounded answers with `[doc p.page]` citations, graph reasoning paths (`A --relation--> B`), and explicit refusal when evidence is insufficient
- Streamlit UI: Chat (per-chat delete, clear chat, suggested questions), Show Graph (interactive graph, entity search, path highlight), Compare (Vector RAG vs GraphRAG side by side), Evaluate (benchmark table + charts)
- FastAPI REST API (`/ask`, `/compare`, `/documents`, `/documents/upload`, `/rebuild`, `/evaluate`, `/graph`, `/communities`)
- Storage: files on disk, SQLite metadata, ChromaDB vectors, NetworkX graph (optional Neo4j export via Docker)
- Optional Neo4j 5 via Docker with automatic fallback to NetworkX

## How It Works

1. **Ingest:** PDF / TXT / MD files are parsed page by page with PyMuPDF. Each page is split into overlapping chunks (800 characters, 150-character overlap). Chunks are embedded locally with `BAAI/bge-small-en-v1.5` and stored in ChromaDB along with `doc`, `page`, and `chunk_id` metadata. SQLite tracks document metadata (filename, path, source, size, chunk count).
2. **Graph build:** for every chunk, the LLM is asked for strict JSON containing entities (`name`, `type`, `description`) and relations (`source`, `relation`, `target`, `evidence`). Without an API key, a heuristic extractor builds `co_occurs_with` relations so the pipeline still works. The graph is stored as a NetworkX `DiGraph` in `data/graph.json`, with relation type, confidence, evidence, and source chunk ids on each edge.
3. **Communities:** Louvain community detection groups closely connected entities. For each community a grounded fact sheet is built and the LLM writes a short summary. Summaries are embedded and stored in a Chroma `communities` collection as retrievable documents for global questions.
4. **Query routing:** a small rule-based router classifies the question as `local`, `multi-hop`, or `global` based on cue phrases and graph entity matches.
5. **Hybrid retrieval:** evidence is collected from vector similarity, BM25 keyword search, graph traversal (1–2 hops from entities in the question), and community summaries for global queries. Results are merged, deduplicated while recording which methods found each chunk, and reranked with a cross-encoder.
6. **Grounded answer:** the final prompt contains only the retrieved passages, their citations, and graph reasoning paths. The LLM must answer from that evidence, cite every claim as `[doc p.N]`, and reply `I don't know based on the provided documents.` when evidence is insufficient. Offline mode returns the best passage with a citation and uses similarity + lexical-overlap guards for refusal.

## App Walkthrough

### Chat

Ask questions in the chat box or click a suggested question. Each answer card shows the answer, query route, retrieval counts, an expandable reasoning path, and expandable citations with the original source chunk. Each chat can be deleted individually, or all chats can be cleared.

<p align="center">
  <img src="docs/screenshots/chat.jpg" alt="GraphCite Chat tab: answer card with citations expanded" width="860" />
</p>
<p align="center"><sub>Chat tab — grounded answer with route, retrieval counts, reasoning path, and expanded citations.</sub></p>

### Show Graph

The **Show Graph** tab renders the knowledge graph interactively: nodes are entities colored by community, edges are typed relations. Drag to pan, scroll to zoom, hover for descriptions/evidence, search an entity to highlight matches and inspect its relations, and see the latest chat answer's reasoning path highlighted in red.

<p align="center">
  <img src="docs/screenshots/graph.jpg" alt="GraphCite Show Graph tab: interactive knowledge graph" width="860" />
</p>
<p align="center"><sub>Show Graph tab — entities colored by community, typed relations, and entity search.</sub></p>

### Compare

Ask one question to both systems side by side:

- **Vector RAG:** vector similarity retrieval only, with the same answer/refusal rules.
- **GraphRAG:** routing + vector + BM25 + graph neighbors + community summaries + reranker.

Each side shows the answer, citations, retrieval details, and latency.

### Evaluate

Runs both systems on the 30-question benchmark and displays the metrics table and chart, with CSV/JSON downloads.

<p align="center">
  <img src="docs/screenshots/evaluate.jpg" alt="GraphCite Evaluate tab: Vector RAG vs GraphRAG metrics table and chart" width="860" />
</p>
<p align="center"><sub>Evaluate tab — measured Vector RAG vs GraphRAG metrics and latency chart.</sub></p>

## Architecture

```mermaid
flowchart TD
    A[Upload PDF / TXT / MD] --> B[Parse pages with PyMuPDF]
    B --> C[Chunk 800 chars / 150 overlap]
    C --> D[Embed with BAAI/bge-small-en-v1.5]
    D --> E[(ChromaDB vectors)]
    C --> F[Entity / relation extraction<br/>DeepSeek JSON or heuristic fallback]
    F --> G[(NetworkX graph<br/>optional Neo4j export)]
    G --> H[Louvain communities]
    H --> I[Community summaries<br/>Chroma + JSON]
    Q[User question] --> R{Query router}
    R -->|local / multi-hop| S[Vector + BM25 + graph neighbours]
    R -->|global| T[Community summaries]
    S --> U[Merge + dedupe + cross-encoder rerank]
    T --> U
    E --> S
    G --> S
    I --> T
    U --> V[Grounded answer<br/>citations + reasoning path or refusal]
    V --> W[Streamlit UI / FastAPI API]
```

## Tech Stack

| Area | Tools |
|---|---|
| Language / UI | Python, Streamlit |
| API | FastAPI, Uvicorn, Pydantic |
| Vectors / Embeddings | ChromaDB, sentence-transformers (`BAAI/bge-small-en-v1.5`) |
| Graph | NetworkX, optional Neo4j 5 (Docker) |
| Keyword / Rerank | rank_bm25 (BM25Plus), cross-encoder `ms-marco-MiniLM-L-6-v2` |
| LLM API | DeepSeek (`deepseek-chat`, OpenAI-compatible; OpenAI / Qwen / Ollama also work) |
| Storage / Parsing | SQLite (metadata), PyMuPDF, pyvis, matplotlib |

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # add LLM_API_KEY (DeepSeek); empty key = offline mode
streamlit run app.py            # open http://localhost:8501
```

Common commands:

```bash
python main.py --rebuild "Where does Milton study?"   # CLI: rebuild + ask
python main.py --evaluate                            # 30-question benchmark + charts
python main.py --visualize                           # export data/graph.html
uvicorn backend.main:app --reload --port 8000        # FastAPI (docs at /docs)
```

Optional Neo4j export:

```bash
docker compose up -d
# set NEO4J_URI=bolt://localhost:7687 and NEO4J_PASSWORD in .env, then:
python main.py --rebuild
```

### Deploy on Streamlit Community Cloud (Recommended)

**Live demo:** https://graphcite.streamlit.app/

The Streamlit app imports the backend Python modules directly, so **no FastAPI server is required** for the demo. FastAPI stays in the repo for local/API use.

1. Push this repository to GitHub (`miltonbabu/graphcite`, branch `main`).
2. Go to https://share.streamlit.io → **New app** → select the repository and branch.
3. Set **Main file path** to `app.py`.
4. In **Advanced settings → Secrets**, add (template in `.streamlit/secrets.toml.example`):
   ```toml
   LLM_BASE_URL = "https://api.deepseek.com/v1"
   LLM_API_KEY = "sk-your-deepseek-key"
   LLM_MODEL = "deepseek-chat"
   USE_RERANKER = "1"
   DEMO_MODE = "1"
   ```
5. Click **Deploy**. On first start the app downloads the embedding model and builds the index, knowledge graph, and community summaries from `data/sample_docs/` (cold start may take a few minutes).

Notes:
- `DEMO_MODE = "1"` keeps the bundled sample documents read-only (no delete/rebuild/evaluation runs) while still allowing visitors to upload their own PDF / TXT / MD files, limits visitors to 10 questions per session across Chat and Compare, and caps answer length. Local runs default to `DEMO_MODE=0` (full controls).
- Streamlit Cloud storage is ephemeral; uploads and generated `data/` files reset on restart and the sample index rebuilds automatically.
- If the free tier is slow or runs out of memory, set `USE_RERANKER = "0"` in Secrets or deploy on a host with more RAM (Railway / Render / Hugging Face Spaces).
- For the full version locally, run `uvicorn backend.main:app --reload --port 8000` and `docker compose up -d` for Neo4j.

## Evaluation (Real Numbers Only)

> [!IMPORTANT]
> All numbers below are measured by `backend/evaluate.py` on the 30-question benchmark and saved to `data/evaluation/` — none are hardcoded.

| Method | Accuracy | Citation | Latency (per question) |
|---|---|---|---|
| Vector RAG | 100.0% | 100% | 0.684 s |
| GraphRAG | 100.0% | 100% | 0.834 s |

**Run details (all measured from `data/evaluation/results.json`):**

- **Dataset:** 30 questions in `data/eval_questions.json` — 20 answerable, 5 multi-hop, 5 unanswerable.
- **Documents used:** 2 sample documents (`graphrag_intro.txt`, `milton_profile.md`, 3 chunks total).
- **How judged:**
  - Answer accuracy = all expected answer keywords appear in the generated answer.
  - Citation correctness = expected source document is cited.
  - Retrieval hit rate = retrieved evidence contains expected evidence keywords.
  - Refusal accuracy = unanswerable questions receive an explicit refusal.
  - Latency = average response time per question across all 30 questions.
- **Setup:** DeepSeek (`deepseek-chat`) mode, `top_k=4`, graph hops 2, cross-encoder reranker ON, keyword scoring (`LLM_JUDGE=0`), 0 errors, total run 45.56 seconds.
- **Other measured metrics:** retrieval hit rate 100% and refusal accuracy 100% for both systems on this run.
- **Observation:** on this small two-document benchmark both systems reach 100% accuracy; GraphRAG's extra layers (BM25, graph traversal, community summaries, reranking) cost ~0.15 s more average latency. In an earlier offline extractive run, Vector RAG scored 92.0% and GraphRAG 100.0%. This is why the next step is a larger, harder benchmark (see Limitations).

Reproduce with `python main.py --evaluate` or **Run benchmark** in the Evaluate tab; outputs are written to `data/evaluation/` (`results.json`, `results.csv`, `metrics.png`).

## Example Answer

**Question:** Which database stores the knowledge graph and which one stores vector embeddings?

**Answer:** `Neo4j stores the knowledge graph [graphrag_intro.txt p.1], and ChromaDB stores vector embeddings [graphrag_intro.txt p.1].`

**Citations:** `graphrag_intro.txt p.1` (expandable citation shows the original chunk and scores)

**Reasoning path:**
```text
Neo4j --stores--> knowledge graph
ChromaDB --stores--> vector embeddings
```

## Limitations & Future Work

- **Extraction errors:** LLM entity/relation extraction can miss or mislabel relations; the offline heuristic fallback only produces coarse `co_occurs_with` edges.
- **Cost per chunk:** entity extraction and community summaries call the LLM per chunk/community; there is no caching or batching yet, so cost grows with corpus size.
- **Small benchmark:** 30 questions over 2 short documents; both systems saturate at 100% accuracy in the latest DeepSeek run. A larger multi-document benchmark with harder multi-hop and unanswerable questions is needed for stronger evidence.
- **Formats & scope:** PDF, TXT, MD only (no DOCX, HTML, Excel, or web URLs yet); single-user local app without authentication.
- **Deployment:** Streamlit Cloud storage is ephemeral; optional Neo4j export is unit-tested but Docker was not available locally to run a live Neo4j container.
- **Future work:** DOCX/web ingestion, extraction caching, larger evaluation set with LLM-judge scoring, agent tools (web search, calculator), authentication, and separate FastAPI deployment.

## What I Learned

- Grounded answering takes more than good retrieval: explicit citations, visible reasoning paths, an evidence-only prompt, and refusal on weak evidence are what make the output auditable.
- Small evaluation sets can saturate quickly — with a strong LLM, even the vector-only baseline reached 100% on two short documents. Designing harder multi-hop questions and tracking latency/cost is necessary to show real differences.
- Engineering the supporting details matters: deleting a document has to remove Chroma chunks, SQLite metadata, uploaded files, and graph/community entries consistently, and keeping NetworkX + heuristic fallbacks made the project usable without Docker or an API key.

## License / Contact

<p align="center">
  <strong>GraphCite</strong> — built by Milton Babu
</p>

<p align="center">
  <a href="https://github.com/miltonbabu">GitHub</a> ·
  <a href="https://www.linkedin.com/in/milton-babu/">LinkedIn</a> ·
  <a href="LICENSE">MIT License</a>
</p>
