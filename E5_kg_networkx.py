from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx

BASE_DIR = Path(__file__).resolve().parent
TRIPLES_PATH = BASE_DIR / "data" / "processed" / "scheme_triples.json"
GRAPH_DIR = BASE_DIR / "data" / "graph"
JSON_EXPORT_PATH = GRAPH_DIR / "tn_schemes_kg.json"
GRAPHML_EXPORT_PATH = GRAPH_DIR / "tn_schemes_kg.graphml"


def build_networkx_graph(triples: list[dict[str, Any]]) -> nx.DiGraph:
    graph = nx.DiGraph()
    for t in triples:
        src = t["source"]
        dst = t["target"]
        rel = t["relation"]

        graph.add_node(src, node_type=t.get("source_type", "Entity"))
        graph.add_node(dst, node_type=t.get("target_type", "Entity"))

        edge_key = (src, dst, rel)
        if graph.has_edge(src, dst) and graph[src][dst].get("relation") == rel:
            existing_docs = set(str(graph[src][dst].get("doc_ids", "")).split("|"))
            existing_docs.discard("")
            if t.get("doc_id"):
                existing_docs.add(t["doc_id"])
            graph[src][dst]["doc_ids"] = "|".join(sorted(existing_docs))
        else:
            graph.add_edge(
                src,
                dst,
                relation=rel,
                doc_ids=t.get("doc_id", ""),
                source_url=t.get("source_url", ""),
                edge_id=f"{edge_key[2]}",
            )
    return graph


def export_graph(graph: nx.DiGraph) -> tuple[Path, Path]:
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, GRAPHML_EXPORT_PATH)

    payload = {
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "nodes": [{"id": n, **attrs} for n, attrs in graph.nodes(data=True)],
        "edges": [
            {"source": u, "target": v, **attrs}
            for u, v, attrs in graph.edges(data=True)
        ],
    }
    JSON_EXPORT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return JSON_EXPORT_PATH, GRAPHML_EXPORT_PATH


def query_graph(graph: nx.DiGraph, term: str, limit: int = 20) -> list[dict[str, Any]]:
    needle = term.strip().lower()
    matches: list[dict[str, Any]] = []
    for u, v, attrs in graph.edges(data=True):
        rel = str(attrs.get("relation", ""))
        if (
            needle in str(u).lower()
            or needle in str(v).lower()
            or needle in rel.lower()
        ):
            matches.append(
                {
                    "source": u,
                    "source_type": graph.nodes[u].get("node_type", "Entity"),
                    "relation": rel,
                    "target": v,
                    "target_type": graph.nodes[v].get("node_type", "Entity"),
                    "doc_ids": attrs.get("doc_ids", ""),
                    "source_url": attrs.get("source_url", ""),
                }
            )
            if len(matches) >= limit:
                break
    return matches


def main() -> None:
    if not TRIPLES_PATH.exists():
        raise FileNotFoundError(
            f"Missing {TRIPLES_PATH}. Run `python kg_relations.py` first."
        )
    payload = json.loads(TRIPLES_PATH.read_text(encoding="utf-8"))
    triples = payload.get("triples", [])

    graph = build_networkx_graph(triples)
    json_path, graphml_path = export_graph(graph)

    print(
        f"[OK] NetworkX KG built: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges"
    )
    print(f"[OK] JSON export:    {json_path}")
    print(f"[OK] GraphML export: {graphml_path}")

    sample_query = query_graph(graph, "beneficiary", limit=5)
    print(f"[OK] Sample query ('beneficiary'): {len(sample_query)} matches")
    for row in sample_query:
        print(row)


if __name__ == "__main__":
    main()
