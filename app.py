"""Streamlit UI for GraphCite — GraphRAG QA with citations and reasoning paths.

Run with:
    streamlit run app.py

Tabs: Chat (question cards with citations, reasoning paths, delete/clear),
Show Graph (interactive pyvis graph and entity search), Compare (Vector RAG
vs GraphRAG), and Evaluate (30-question benchmark and charts). Sidebar controls
models, retrieval settings, uploads, document listing, and index rebuilds."""

import json
import os
import time
from dataclasses import replace
from pathlib import Path

import streamlit as st

# On Streamlit Community Cloud, secrets are set in the app dashboard.
# Copy them into environment variables before backend.config is imported.
try:
    for secret_key, secret_value in st.secrets.items():
        os.environ[str(secret_key)] = str(secret_value)
except Exception:
    pass

from backend.answer import answer_question, format_paths
from backend.communities import load_communities
from backend.config import settings
from backend.embeddings import Embedder
from backend.evaluate import answer_vector_only, format_evaluation_report, run_evaluation
from backend.graph_store import GraphStore
from backend.pipeline import (
    ensure_metadata_db,
    rebuild_graph_and_communities,
    rebuild_pipeline,
)
from backend.vector_store import VectorStore
from backend.visualize import save_graph_html

st.set_page_config(page_title="GraphCite", layout="wide")

st.markdown(
    """
    <style>
    section[data-testid="stSidebar"] {
        height: 100vh !important;
        overflow: hidden !important;
    }
    section[data-testid="stSidebar"] > div:first-child,
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        height: 100vh !important;
        overflow-y: auto !important;
        padding-bottom: 2.5rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        padding-bottom: 2rem !important;
    }
    section[data-testid="stSidebar"] ::-webkit-scrollbar {
        width: 8px;
    }
    section[data-testid="stSidebar"] ::-webkit-scrollbar-thumb {
        background: rgba(100, 116, 139, 0.45);
        border-radius: 999px;
    }
    div[data-testid="stChatInput"] {
        border: 2px solid #38bdf8 !important;
        border-radius: 18px !important;
        background: #ffffff !important;
        padding: 4px 6px !important;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12) !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stChatInput"]:focus-within {
        border-color: #0284c7 !important;
        box-shadow: 0 0 0 4px rgba(56, 189, 248, 0.22),
                    0 10px 28px rgba(15, 23, 42, 0.14) !important;
    }
    div[data-testid="stChatInput"] textarea {
        color: #0f172a !important;
        font-size: 1rem !important;
    }
    div[data-testid="stChatInput"] textarea::placeholder {
        color: #64748b !important;
        opacity: 1 !important;
    }
    div[data-testid="stChatInput"] button {
        border-radius: 12px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


DEMO_MAX_QUESTIONS = 10
DEMO_MAX_ANSWER_CHARS = 500
DEMO_LIMIT_MESSAGE = (
    f"Demo limit reached: you have used all {DEMO_MAX_QUESTIONS} questions in this session. "
    "Refresh the page to start a new session."
)


def demo_remaining_questions() -> int:
    used = int(st.session_state.get("demo_questions_used", 0))
    return max(0, DEMO_MAX_QUESTIONS - used)


def demo_try_consume_question() -> bool:
    """Return False when the demo session limit is reached; otherwise count one question."""
    if not settings.demo_mode:
        return True
    if demo_remaining_questions() <= 0:
        return False
    st.session_state.demo_questions_used = int(st.session_state.get("demo_questions_used", 0)) + 1
    return True


def demo_cap_answer(text: str) -> str:
    if not settings.demo_mode or len(text) <= DEMO_MAX_ANSWER_CHARS:
        return text
    trimmed = text[:DEMO_MAX_ANSWER_CHARS].rsplit(" ", 1)[0].rstrip(" .,;:")
    return trimmed + "…"


def render_answer(result):
    answer = result["answer"]
    st.markdown(demo_cap_answer(answer))
    if settings.demo_mode and len(answer) > DEMO_MAX_ANSWER_CHARS:
        st.caption("Answer shortened for demo mode.")


@st.cache_resource
def load_resources():
    embedder = Embedder(settings.embedding_model)
    store = VectorStore(settings.chroma_dir)
    summary_store = VectorStore(settings.chroma_dir, collection_name="communities")
    graph_store = GraphStore(settings.graph_path)
    return embedder, store, summary_store, graph_store


def render_citations(citations):
    if not citations:
        return
    with st.expander(f"Citations ({len(citations)})"):
        for citation in citations:
            meta = []
            if citation.get("similarity") is not None:
                meta.append(f"similarity {citation['similarity']}")
            if citation.get("rerank_score") is not None:
                meta.append(f"rerank {citation['rerank_score']}")
            if citation.get("sources"):
                meta.append("via " + ", ".join(citation["sources"]))
            suffix = f" ({'; '.join(meta)})" if meta else ""
            st.markdown(f"**{citation['doc']} p.{citation['page']}**{suffix}")
            st.write(citation["text"])
            st.divider()


def render_result_details(result):
    retrieval = result.get("retrieval")
    bits = [f"mode: {result.get('mode', '')}"]
    if result.get("route"):
        bits.append(f"route: {result['route']}")
    if retrieval:
        bits.append(
            f"vector={retrieval['vector']} bm25={retrieval['bm25']} "
            f"graph={retrieval['graph']} community={retrieval.get('community', 0)} "
            f"final={retrieval['final']}"
        )
    st.caption(" | ".join(bits))

    paths = result.get("paths") or []
    if paths:
        with st.expander(f"Reasoning path ({len(paths)})"):
            st.text(format_paths(paths))

    render_citations(result.get("citations") or [])


def main():
    embedder, store, summary_store, graph_store = load_resources()
    # Demo mode only indexes the bundled sample documents; uploads are ignored.
    startup_extra_dirs = None
    if not settings.demo_mode and settings.uploads_dir.exists():
        startup_extra_dirs = [settings.uploads_dir]

    if store.count() == 0 or graph_store.stats()["entities"] == 0 or summary_store.count() == 0:
        with st.spinner("Building index, knowledge graph, and community summaries..."):
            rebuild_pipeline(
                embedder,
                store,
                summary_store,
                graph_store,
                settings,
                extra_dirs=startup_extra_dirs,
            )

    document_db = ensure_metadata_db(settings, store, extra_dirs=startup_extra_dirs)

    st.title("GraphCite")
    st.caption(
        "Knowledge-graph enhanced RAG: hybrid retrieval (vector + BM25 + graph + "
        "community summaries), reranking, citations, and refusal on weak evidence."
    )
    if settings.demo_mode:
        remaining = demo_remaining_questions()
        if remaining > 0:
            st.info(
                f"Demo mode: sample documents only — {remaining} of {DEMO_MAX_QUESTIONS} "
                "questions remaining this session."
            )
        else:
            st.warning(DEMO_LIMIT_MESSAGE)

    # ---------- sidebar ----------
    with st.sidebar:
        st.header("Settings")
        model_name = st.text_input("LLM model", value=settings.llm_model)
        top_k = st.slider("Top-k evidence", min_value=1, max_value=10, value=settings.top_k)
        graph_hops = st.slider("Graph hops", min_value=1, max_value=3, value=settings.graph_hops)
        use_reranker = st.checkbox("Use cross-encoder reranker", value=settings.use_reranker)
        temperature = st.slider(
            "Temperature", min_value=0.0, max_value=1.0, value=float(settings.temperature), step=0.05
        )
        cfg = replace(
            settings,
            llm_model=model_name,
            top_k=top_k,
            graph_hops=graph_hops,
            use_reranker=use_reranker,
            temperature=temperature,
        )
        st.caption(
            f"LLM mode: {'llm' if cfg.llm_api_key else 'offline (no LLM_API_KEY)'} | "
            f"endpoint: {cfg.llm_base_url}"
        )

        st.divider()
        st.header("Documents")
        if settings.demo_mode:
            st.info("Demo mode — sample documents are pre-loaded and read-only.")
        else:
            uploaded = st.file_uploader(
                "Upload PDF / TXT / MD",
                type=["pdf", "txt", "md"],
                accept_multiple_files=True,
            )
            if uploaded and st.button("Add uploaded documents"):
                settings.uploads_dir.mkdir(parents=True, exist_ok=True)
                for uploaded_file in uploaded:
                    filename = Path(uploaded_file.name).name
                    (settings.uploads_dir / filename).write_bytes(uploaded_file.getvalue())
                with st.spinner("Rebuilding index, graph, and communities..."):
                    stats = rebuild_pipeline(
                        embedder,
                        store,
                        summary_store,
                        graph_store,
                        cfg,
                        extra_dirs=[settings.uploads_dir],
                    )
                st.success(
                    f"Indexed {stats['chunks']} chunks, {stats['entities']} entities, "
                    f"{stats['communities']} communities."
                )
                st.rerun()

        document_records = document_db.list_documents()
        st.caption(f"{len(document_records)} documents in library (SQLite metadata)")
        for index, record in enumerate(document_records):
            doc_name = record["filename"]
            if settings.demo_mode:
                st.write(doc_name)
                st.caption(
                    f"{record['source']} | {record['size_bytes'] / 1024:.1f} KB | "
                    f"{record['chunks']} chunks"
                )
            else:
                col1, col2 = st.columns([4, 1])
                col1.write(doc_name)
                col1.caption(
                    f"{record['source']} | {record['size_bytes'] / 1024:.1f} KB | "
                    f"{record['chunks']} chunks"
                )
                if col2.button("Delete", key=f"delete_{index}_{doc_name}"):
                    store.delete_document(doc_name)
                    document_db.delete_document(doc_name)
                    upload_path = settings.uploads_dir / doc_name
                    if upload_path.exists():
                        upload_path.unlink()
                    with st.spinner("Rebuilding graph and communities..."):
                        rebuild_graph_and_communities(
                            embedder, store, summary_store, graph_store, cfg
                        )
                    st.rerun()

        if not settings.demo_mode:
            if st.button("Rebuild index"):
                extra = [settings.uploads_dir] if settings.uploads_dir.exists() else None
                with st.spinner("Rebuilding index, graph, and communities..."):
                    stats = rebuild_pipeline(
                        embedder, store, summary_store, graph_store, cfg, extra_dirs=extra
                    )
                st.success(
                    f"Rebuilt: {stats['chunks']} chunks, {stats['entities']} entities, "
                    f"{stats['relations']} relations, {stats['communities']} communities."
                )
                st.rerun()

    # ---------- tabs ----------
    tab_chat, tab_graph, tab_compare, tab_evaluate = st.tabs(
        ["Chat", "Show Graph", "Compare", "Evaluate"]
    )

    with tab_chat:
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []
        if "chat_counter" not in st.session_state:
            st.session_state.chat_counter = 0

        def ask_and_store(question: str) -> None:
            if not demo_try_consume_question():
                st.warning(DEMO_LIMIT_MESSAGE)
                return
            with st.spinner("Searching vector index, knowledge graph, and community summaries..."):
                result = answer_question(
                    question,
                    embedder,
                    store,
                    cfg,
                    cfg.top_k,
                    graph_store=graph_store,
                    summary_store=summary_store,
                )
            st.session_state.chat_counter += 1
            st.session_state.chat_history.append(
                {
                    "id": st.session_state.chat_counter,
                    "question": question,
                    "result": result,
                }
            )
            st.session_state.last_result = result

        header_left, header_right = st.columns([5, 1])
        header_left.subheader("Ask the documents")
        header_left.caption(
            "Cited answers from your uploaded PDF / TXT / MD files, with graph reasoning "
            "paths and explicit refusal when evidence is missing."
        )
        if st.session_state.chat_history:
            if header_right.button("Clear chat", key="clear_chat"):
                st.session_state.chat_history = []
                st.session_state.last_result = {}
                st.rerun()

        examples = [
            "Where does Milton study?",
            "What does GraphRAG combine?",
            "Summarize the main themes across the documents",
            "Which database stores the knowledge graph and which one stores vector embeddings?",
        ]

        if not st.session_state.chat_history:
            with st.container(border=True):
                st.markdown("#### Start a conversation")
                st.caption("Pick an example question or type your own in the chat box below.")
                cols = st.columns(2)
                suggestions_disabled = settings.demo_mode and demo_remaining_questions() <= 0
                for index, example in enumerate(examples):
                    if cols[index % 2].button(
                        example, key=f"suggest_{index}", disabled=suggestions_disabled
                    ):
                        ask_and_store(example)
                        st.rerun()

        for item in list(st.session_state.chat_history):
            with st.container(border=True):
                top_left, top_right = st.columns([8, 1])
                top_left.caption(f"Chat #{item['id']}")
                if top_right.button("Delete", key=f"delete_chat_{item['id']}"):
                    remaining = [
                        entry
                        for entry in st.session_state.chat_history
                        if entry["id"] != item["id"]
                    ]
                    st.session_state.chat_history = remaining
                    st.session_state.last_result = (
                        remaining[-1]["result"] if remaining else {}
                    )
                    st.rerun()
                with st.chat_message("user"):
                    st.markdown(item["question"])
                with st.chat_message("assistant"):
                    result = item["result"]
                    render_answer(result)
                    render_result_details(result)

        chat_disabled = settings.demo_mode and demo_remaining_questions() <= 0
        if settings.demo_mode and not chat_disabled:
            st.caption(
                f"Demo mode: {demo_remaining_questions()} of {DEMO_MAX_QUESTIONS} questions remaining. "
                "Type your question in the box below and press Enter."
            )
        elif not settings.demo_mode:
            st.caption("Type your question in the box below and press Enter to ask GraphCite.")
        question = st.chat_input(
            "Ask a question about your documents...", disabled=chat_disabled
        )
        if question:
            ask_and_store(question)
            st.rerun()

    with tab_graph:
        graph_stats = graph_store.stats()
        st.subheader("Knowledge graph")
        st.caption(
            f"{graph_stats['entities']} entities and {graph_stats['relations']} relations. "
            "Drag to pan, scroll to zoom, hover a node or edge for details. "
            "Search an entity to highlight matches; the latest chat answer's reasoning path is highlighted in red."
        )
        entity_query = st.text_input("Search entity", key="graph_search")
        highlight_entities = []
        if entity_query:
            matches = graph_store.search_entity(entity_query)
            if matches:
                highlight_entities = [match["name"] for match in matches]
                st.write(f"Found {len(matches)} matching entities:")
                for match in matches[:10]:
                    description = f": {match['description']}" if match.get("description") else ""
                    st.markdown(
                        f"- **{match['name']}** ({match['type']}, {match['mentions']} mentions)"
                        f"{description}"
                    )
                edges = graph_store.neighbors(matches[0]["key"], hops=cfg.graph_hops)
                if edges:
                    st.caption(f"Relations around {matches[0]['name']} (up to {cfg.graph_hops} hops):")
                    for edge in edges[:10]:
                        st.text(
                            f"{edge['source']} --{edge['relation']}--> {edge['target']}"
                        )
            else:
                st.info("No matching entity in the graph.")

        last_result = st.session_state.get("last_result") or {}
        last_paths = last_result.get("paths") or []
        if last_paths:
            st.caption("Red highlights show the reasoning path from the latest chat answer.")
            highlight_entities += [path["source"] for path in last_paths]
            highlight_entities += [path["target"] for path in last_paths]

        html_path = save_graph_html(
            graph_store,
            settings.visualization_path,
            highlight_entities=highlight_entities,
            highlight_paths=last_paths,
            communities=load_communities(settings.communities_path),
        )
        html = html_path.read_text(encoding="utf-8")
        st.iframe(html, height=700)
        st.download_button(
            "Download graph HTML",
            data=html,
            file_name="graph.html",
            mime="text/html",
        )

    with tab_compare:
        st.subheader("Vector RAG vs GraphRAG")
        st.caption("Ask the same question to both systems and compare answers and latency.")
        compare_question = st.text_input("Question to compare", key="compare_question")
        compare_disabled = settings.demo_mode and demo_remaining_questions() <= 0
        if settings.demo_mode:
            if compare_disabled:
                st.caption("Demo limit reached — compare is disabled for this session.")
            else:
                st.caption(
                    f"Demo mode: {demo_remaining_questions()} of {DEMO_MAX_QUESTIONS} "
                    "questions remaining (each comparison counts as one question)."
                )
        if st.button("Compare answers", disabled=compare_disabled) and compare_question.strip():
            if not demo_try_consume_question():
                st.warning(DEMO_LIMIT_MESSAGE)
            else:
                with st.spinner("Running both systems..."):
                    started = time.perf_counter()
                    vector_result = answer_vector_only(
                        compare_question, embedder, store, cfg, cfg.top_k
                    )
                    vector_ms = (time.perf_counter() - started) * 1000

                    started = time.perf_counter()
                    graph_result = answer_question(
                        compare_question,
                        embedder,
                        store,
                        cfg,
                        cfg.top_k,
                        graph_store=graph_store,
                        summary_store=summary_store,
                    )
                    graph_ms = (time.perf_counter() - started) * 1000

                st.session_state.compare_result = {
                    "question": compare_question,
                    "vector": vector_result,
                    "vector_ms": vector_ms,
                    "graphrag": graph_result,
                    "graphrag_ms": graph_ms,
                }
                st.rerun()

        stored = st.session_state.get("compare_result")
        if stored:
            st.caption(f"Question: {stored['question']}")
            left, right = st.columns(2)
            with left:
                st.markdown(f"### Vector RAG ({stored['vector_ms']:.0f} ms)")
                render_answer(stored["vector"])
                render_result_details(stored["vector"])
            with right:
                st.markdown(f"### GraphRAG ({stored['graphrag_ms']:.0f} ms)")
                render_answer(stored["graphrag"])
                render_result_details(stored["graphrag"])

    with tab_evaluate:
        st.subheader("Evaluation benchmark")
        st.caption(
            "30 questions over the sample documents: 20 answerable, 5 multi-hop, "
            "5 unanswerable. Metrics are measured from the live run."
        )
        if settings.demo_mode:
            st.caption("Demo mode — showing saved evaluation results only; live benchmark runs are disabled.")
        elif st.button("Run benchmark"):
            with st.spinner("Running Vector RAG and GraphRAG on 30 questions..."):
                st.session_state.eval_report = run_evaluation(
                    embedder,
                    store,
                    graph_store,
                    summary_store,
                    cfg,
                    top_k=cfg.top_k,
                )

        report = st.session_state.get("eval_report")
        results_json = settings.eval_output_dir / "results.json"
        if report is None and results_json.exists():
            report = json.loads(results_json.read_text(encoding="utf-8"))

        if report:
            st.text(format_evaluation_report(report))
            rows = []
            for system in ("vector", "graphrag"):
                stats = report["summary"][system]
                rows.append(
                    {
                        "system": system,
                        "accuracy": stats["accuracy"],
                        "citation": stats["citation_correctness"],
                        "hit_rate": stats["retrieval_hit_rate"],
                        "refusal": stats["refusal_accuracy"],
                        "avg_latency_ms": stats["avg_latency_ms"],
                    }
                )
            st.dataframe(rows, width="stretch")

            chart_path = settings.eval_output_dir / "metrics.png"
            if chart_path.exists():
                st.image(str(chart_path))

            csv_path = settings.eval_output_dir / "results.csv"
            col1, col2 = st.columns(2)
            if csv_path.exists():
                col1.download_button(
                    "Download CSV",
                    data=csv_path.read_bytes(),
                    file_name="results.csv",
                    mime="text/csv",
                )
            if results_json.exists():
                col2.download_button(
                    "Download JSON",
                    data=results_json.read_bytes(),
                    file_name="results.json",
                    mime="application/json",
                )
        else:
            if settings.demo_mode:
                st.info("No saved evaluation results are available in demo mode.")
            else:
                st.info("No evaluation results yet. Click 'Run benchmark' to generate them.")


if __name__ == "__main__":
    main()
