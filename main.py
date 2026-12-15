"""GraphCite CLI: hybrid GraphRAG QA + interactive graph visualization.

Usage:
    python main.py                     # interactive questions
    python main.py "your question"     # answer one question
    python main.py --rebuild           # rebuild index, graph, communities (+ Neo4j)
    python main.py --graph             # print graph edges
    python main.py --communities       # print community summaries
    python main.py --visualize         # export data/graph.html
    python main.py --visualize "Where does Milton study?"  # highlight its path
    python main.py --evaluate          # Vector RAG vs GraphRAG benchmark + charts
"""

import argparse
import logging

from backend.answer import answer_question, format_paths
from backend.communities import build_communities, load_communities
from backend.config import SAMPLE_DOCS_DIR, settings
from backend.embeddings import Embedder
from backend.evaluate import format_evaluation_report, run_evaluation
from backend.extraction import build_graph
from backend.graph_store import GraphStore
from backend.ingest import build_index
from backend.neo4j_store import sync_to_neo4j
from backend.vector_store import VectorStore
from backend.visualize import save_graph_html

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logging.getLogger("backend").setLevel(logging.INFO)
for noisy in ("huggingface_hub", "sentence_transformers", "transformers"):
    logging.getLogger(noisy).setLevel(logging.ERROR)


def print_result(result: dict) -> None:
    print(f"\nAnswer ({result['mode']}):\n{result['answer']}")

    retrieval = result.get("retrieval")
    if retrieval:
        route = result.get("route", "local")
        print(
            f"\nRetrieval (route={route}): vector={retrieval['vector']} bm25={retrieval['bm25']} "
            f"graph={retrieval['graph']} community={retrieval.get('community', 0)} "
            f"merged={retrieval['merged']} final={retrieval['final']}"
        )

    paths = result.get("paths") or []
    if paths:
        print("\nReasoning path:")
        print(format_paths(paths[:5]))

    if result["citations"]:
        print("\nCitations:")
        for c in result["citations"]:
            if c["similarity"] is not None:
                score = f"similarity {c['similarity']}"
            else:
                score = f"from {c['source']}"
            if c.get("rerank_score") is not None:
                score += f", rerank {c['rerank_score']}"
            sources = ",".join(c.get("sources", [c["source"]]))
            print(f"  - {c['doc']} p.{c['page']} ({score}; via {sources})")
            print(f"    {c['text'][:160].replace(chr(10), ' ')}...")


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphCite — GraphRAG QA with citations")
    parser.add_argument("question", nargs="?", help="Question to ask; omit for interactive mode")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild index, graph, communities")
    parser.add_argument("--graph", action="store_true", help="Print graph edges and exit")
    parser.add_argument("--communities", action="store_true", help="Print community summaries")
    parser.add_argument("--visualize", action="store_true", help="Export interactive graph HTML")
    parser.add_argument("--evaluate", action="store_true", help="Run Vector RAG vs GraphRAG benchmark")
    parser.add_argument("--top-k", type=int, default=settings.top_k, help="Chunks to retrieve")
    args = parser.parse_args()

    embedder = Embedder(settings.embedding_model)
    store = VectorStore(settings.chroma_dir)
    summary_store = VectorStore(settings.chroma_dir, collection_name="communities")
    graph_store = GraphStore(settings.graph_path)

    if store.count() == 0 or args.rebuild:
        print("Indexing sample documents...")
        build_index(SAMPLE_DOCS_DIR, embedder, store, rebuild=True)

    graph_built = False
    if args.rebuild or graph_store.stats()["entities"] == 0:
        print("Building knowledge graph...")
        build_graph(store.all_chunks(), graph_store, settings, rebuild=True)
        graph_store.save()
        graph_built = True

    if args.rebuild or summary_store.count() == 0:
        print("Building community summaries...")
        communities = build_communities(
            graph_store, embedder, summary_store, settings, rebuild=True
        )
    else:
        communities = load_communities(settings.communities_path)

    if settings.neo4j_uri and (args.rebuild or graph_built):
        neo4j_status = sync_to_neo4j(graph_store, settings)
        print(f"Neo4j: {neo4j_status['message']}")

    stats = graph_store.stats()
    print(
        f"Index ready: {store.count()} chunks | embeddings: {settings.embedding_model} | "
        f"graph: {stats['entities']} entities, {stats['relations']} relations | "
        f"communities: {len(communities)}"
    )
    print(f"LLM: {settings.llm_model} (mode: {'llm' if settings.llm_api_key else 'offline'})")
    print(
        f"Retrieval: routing + vector + BM25 + graph (hops={settings.graph_hops}) + summaries | "
        f"reranker: {'on' if settings.use_reranker else 'off'}"
    )

    def ask(question: str) -> dict:
        return answer_question(
            question,
            embedder,
            store,
            settings,
            args.top_k,
            graph_store=graph_store,
            summary_store=summary_store,
        )

    if args.graph:
        print("\nGraph edges:")
        for edge in graph_store.all_edges():
            print(f"  {edge['source']} --{edge['relation']}--> {edge['target']}")
        return

    if args.communities:
        print(f"\nCommunities ({len(communities)}):")
        for record in communities:
            print(
                f"\n[{record['title']}] entities={record['entity_count']} "
                f"relations={record['relation_count']} method={record['method']}"
            )
            print(record["summary"])
        return

    if args.evaluate:
        print("\nRunning evaluation: Vector RAG vs GraphRAG (30 questions)...")
        report = run_evaluation(
            embedder,
            store,
            graph_store,
            summary_store,
            settings,
            top_k=args.top_k,
        )
        print("\n" + format_evaluation_report(report))
        return

    if args.visualize:
        paths = []
        highlight_entities = []
        if args.question:
            print(f"\nQ: {args.question}")
            result = ask(args.question)
            print_result(result)
            paths = result.get("paths") or []
            highlight_entities = [p["source"] for p in paths] + [p["target"] for p in paths]
            highlight_entities += [
                graph_store.graph.nodes[key]["name"]
                for key in graph_store.find_entities(args.question)
            ]
        output = save_graph_html(
            graph_store,
            settings.visualization_path,
            highlight_entities=highlight_entities,
            highlight_paths=paths,
            communities=communities,
        )
        print(f"\nGraph visualization saved: {output}")
        return

    if args.question:
        print(f"\nQ: {args.question}")
        print_result(ask(args.question))
        return

    print("\nType a question (or 'exit' to quit).")
    while True:
        question = input("\nQ: ").strip()
        if question.lower() in {"exit", "quit", ""}:
            break
        print_result(ask(question))


if __name__ == "__main__":
    main()
