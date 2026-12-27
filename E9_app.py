from __future__ import annotations

import os
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="TN Schemes KG Assistant",
    page_icon="🌿",
    layout="wide",
)

# Catchy light-green Tamil Nadu Scheme palette
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F0F9F4;
        color: #1F2937;
    }
    .tn-header {
        background: linear-gradient(135deg, #065F46 0%, #059669 60%, #10B981 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(6, 95, 70, 0.16);
    }
    .tn-header h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .tn-header p {
        margin: 0.35rem 0 0 0;
        font-size: 0.96rem;
        color: #D1FAE5;
    }
    div[data-testid="stChatMessage"] {
        background-color: #FFFFFF;
        border: 1px solid #A7F3D0;
        border-radius: 12px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 1px 4px rgba(6, 78, 59, 0.06);
    }
    .stExpander {
        background-color: #ECFDF5;
        border: 1px solid #6EE7B7 !important;
        border-radius: 10px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="tn-header">
        <h1>🌿 Tamil Nadu Schemes Knowledge Graph Assistant</h1>
        <p>Ask about Tamil Nadu welfare schemes, eligibility, benefits, and departments — grounded with Knowledge Graph triples &amp; NeMo Guardrails.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("⚙️ Graph Settings")
    backend = st.radio(
        "Knowledge Graph Backend",
        options=["networkx", "neo4j"],
        format_func=lambda x: (
            "NetworkX (Local / Offline)" if x == "networkx" else "Neo4j AuraDB"
        ),
    )
    limit = st.slider("Max KG triples per answer", min_value=4, max_value=24, value=10)
    st.caption(f"API Endpoint: `{API_URL}`")

    if st.button("Check API Health"):
        try:
            r = requests.get(f"{API_URL}/health", timeout=5)
            st.success(r.json())
        except Exception as exc:
            st.error(f"Backend unreachable: {exc}")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()


def render_subgraph(triples: list[dict[str, Any]]) -> None:
    if not triples:
        st.info("No Knowledge Graph nodes/edges were retrieved for this response.")
        return

    g = nx.DiGraph()
    node_colors_map = {
        "Scheme": "#059669",
        "Department": "#047857",
        "BeneficiaryGroup": "#34D399",
        "Benefit": "#10B981",
        "Amount": "#F59E0B",
        "Eligibility": "#065F46",
        "DocumentLink": "#6EE7B7",
    }

    for t in triples:
        src, dst, rel = t["source"], t["target"], t["relation"]
        g.add_node(src, node_type=t.get("source_type", "Entity"))
        g.add_node(dst, node_type=t.get("target_type", "Entity"))
        g.add_edge(src, dst, relation=rel)

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    fig.patch.set_facecolor("#ECFDF5")
    ax.set_facecolor("#ECFDF5")

    pos = nx.spring_layout(g, seed=42, k=1.2)
    colors = [
        node_colors_map.get(g.nodes[n].get("node_type", ""), "#10B981")
        for n in g.nodes()
    ]
    nx.draw_networkx_nodes(
        g,
        pos,
        node_color=colors,
        node_size=900,
        edgecolors="#064E3B",
        linewidths=1.5,
        ax=ax,
    )
    nx.draw_networkx_edges(
        g, pos, edge_color="#047857", arrows=True, arrowsize=14, width=1.4, ax=ax
    )
    nx.draw_networkx_labels(
        g,
        pos,
        labels={n: (n[:22] + "…" if len(n) > 22 else n) for n in g.nodes()},
        font_size=7.5,
        font_color="#064E3B",
        font_weight="bold",
        ax=ax,
    )
    edge_labels = {(u, v): d.get("relation", "") for u, v, d in g.edges(data=True)}
    nx.draw_networkx_edge_labels(
        g, pos, edge_labels=edge_labels, font_size=6.5, font_color="#065F46", ax=ax
    )
    ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_source_expander(meta: dict[str, Any]) -> None:
    triples = meta.get("triples", [])
    with st.expander("Source", expanded=False):
        st.caption(
            f"Backend: `{meta.get('backend_used', 'unknown')}` | "
            f"Guardrails: `{meta.get('guardrails_engine', 'unknown')}` "
            f"({meta.get('stage', '')}: `{meta.get('reason', '')}`)"
        )
        if triples:
            st.markdown("**Extracted Knowledge Graph Triples**")
            df = pd.DataFrame(
                [
                    {
                        "Source": t.get("source", ""),
                        "Type": t.get("source_type", ""),
                        "Relation": t.get("relation", ""),
                        "Target": t.get("target", ""),
                        "Target Type": t.get("target_type", ""),
                        "Source URL": t.get("source_url", ""),
                    }
                    for t in triples
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)

            st.markdown("**Subgraph Connections (Nodes & Edges)**")
            render_subgraph(triples)
        else:
            st.info("No Knowledge Graph triples were used for this response.")


if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_source_expander(msg.get("meta", {}))

if prompt := st.chat_input(
    "Ask about Tamil Nadu schemes (e.g., What subsidy schemes help farmers?)"
):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Querying Knowledge Graph & checking guardrails..."):
            try:
                resp = requests.post(
                    f"{API_URL}/chat",
                    json={"query": prompt, "backend": backend, "limit": limit},
                    timeout=30,
                )
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                data = {
                    "answer": f"Could not reach the FastAPI backend (`{API_URL}`): {exc}",
                    "allowed": False,
                    "stage": "connection_error",
                    "reason": "backend_unreachable",
                    "backend_used": "none",
                    "guardrails_engine": "none",
                    "triples": [],
                }

        st.markdown(data["answer"])
        render_source_expander(data)

    st.session_state.messages.append(
        {"role": "assistant", "content": data["answer"], "meta": data}
    )
