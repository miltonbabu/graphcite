"""Interactive graph visualization with pyvis.

Exports the NetworkX graph to a self-contained HTML page. Nodes can be colored
by community, hover shows details, and a reasoning path plus its entities can
be highlighted for a question. Used by the CLI and the Streamlit Show Graph tab."""

from pathlib import Path
from typing import Dict, List, Optional

from pyvis.network import Network

from .extraction import normalize_name

PALETTE = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#72B7B2",
    "#B279A2",
    "#9D755D",
    "#E45756",
    "#7F7F7F",
]
HIGHLIGHT_COLOR = "#E45756"
EDGE_COLOR = "#9AA5B1"


def build_community_map(communities: Optional[List[Dict]] = None) -> Dict[str, int]:
    """Map normalized entity names to their community index for coloring."""
    mapping: Dict[str, int] = {}
    for record in communities or []:
        index = int(record.get("index", 0))
        for name in record.get("entities", []):
            mapping[normalize_name(name)] = index
    return mapping


def save_graph_html(
    graph_store,
    output_path: Path,
    highlight_entities: Optional[List[str]] = None,
    highlight_paths: Optional[List[Dict]] = None,
    communities: Optional[List[Dict]] = None,
) -> Path:
    """Write an interactive HTML graph and return the output path."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    highlighted_nodes = {normalize_name(name) for name in (highlight_entities or [])}
    highlighted_edges = {
        (normalize_name(path["source"]), normalize_name(path["target"]))
        for path in (highlight_paths or [])
    }
    community_map = build_community_map(communities)

    # vis.js is loaded from a CDN so the generated HTML stays small and clean.
    net = Network(
        height="650px",
        width="100%",
        directed=True,
        notebook=False,
        cdn_resources="remote",
    )
    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=140)

    for key, attrs in graph_store.graph.nodes(data=True):
        name = attrs["name"]
        title = f"{name} ({attrs.get('type', 'ENTITY')})"
        if attrs.get("description"):
            title += f"\n{attrs['description']}"
        community_index = community_map.get(key, 0)
        color = HIGHLIGHT_COLOR if key in highlighted_nodes else PALETTE[community_index % len(PALETTE)]
        size = 28 if key in highlighted_nodes else 18
        net.add_node(key, label=name, title=title, color=color, size=size)

    for source, target, attrs in graph_store.graph.edges(data=True):
        relation = ", ".join(attrs.get("relations", []))
        evidence = (attrs.get("evidence", "") or "")[:200]
        title = relation + (f"\n{evidence}" if evidence else "")
        is_highlighted = (source, target) in highlighted_edges
        net.add_edge(
            source,
            target,
            label=relation,
            title=title,
            color=HIGHLIGHT_COLOR if is_highlighted else EDGE_COLOR,
            width=3 if is_highlighted else 1,
        )

    net.write_html(str(output), open_browser=False)
    return output
