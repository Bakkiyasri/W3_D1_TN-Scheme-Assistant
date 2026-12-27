from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field

from E7_guardrails_service import SchemeGuardrails
from E6_kg_neo4j_aura import query_aura
from E5_kg_networkx import build_networkx_graph, query_graph

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
TRIPLES_PATH = BASE_DIR / "data" / "processed" / "scheme_triples.json"

app = FastAPI(title="TN Schemes Knowledge Graph Chatbot API", version="1.0.0")
guardrails = SchemeGuardrails()

_nx_graph = None


def get_nx_graph():
    global _nx_graph
    if _nx_graph is None:
        if TRIPLES_PATH.exists():
            payload = json.loads(TRIPLES_PATH.read_text(encoding="utf-8"))
            triples = payload.get("triples", [])
        else:
            triples = []
        _nx_graph = build_networkx_graph(triples)
    return _nx_graph


def extract_search_terms(query: str) -> list[str]:
    stop = {
        "what",
        "which",
        "who",
        "where",
        "when",
        "how",
        "are",
        "the",
        "for",
        "and",
        "with",
        "about",
        "tell",
        "me",
        "give",
        "list",
        "show",
        "tn",
        "tamil",
        "nadu",
        "government",
        "scheme",
        "schemes",
        "is",
        "in",
        "of",
        "to",
    }
    words = [w.strip("?.!,;:\"'()").lower() for w in query.split()]
    keywords = [w for w in words if len(w) >= 3 and w not in stop]
    return keywords or ([words[0]] if words else ["scheme"])


def retrieve_triples(
    query: str,
    backend: Literal["networkx", "neo4j"],
    limit: int = 12,
) -> tuple[list[dict[str, Any]], str]:
    terms = extract_search_terms(query)
    collected: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    used_backend = backend

    for term in terms:
        try:
            rows = (
                query_aura(term, limit=limit)
                if backend == "neo4j"
                else query_graph(get_nx_graph(), term, limit=limit)
            )
        except Exception:
            used_backend = "networkx_fallback"
            rows = query_graph(get_nx_graph(), term, limit=limit)

        for r in rows:
            key = (
                str(r.get("source", "")),
                str(r.get("relation", "")),
                str(r.get("target", "")),
            )
            if key not in seen:
                seen.add(key)
                collected.append(r)
            if len(collected) >= limit:
                return collected, used_backend

    return collected, used_backend


def generate_grounded_answer(query: str, triples: list[dict[str, Any]]) -> str:
    if not triples:
        return ""

    context_lines = [
        f"- {t['source']} ({t.get('source_type', 'Entity')}) "
        f"--[{t['relation']}]--> "
        f"{t['target']} ({t.get('target_type', 'Entity')})"
        for t in triples
    ]
    context_text = "\n".join(context_lines)

    api_key = os.getenv("OPENAI_API_KEY", "")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    if api_key and "your_" not in api_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model=model,
                temperature=0.1,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a Tamil Nadu Government Schemes assistant. "
                            "Answer ONLY using the Knowledge Graph triples provided. "
                            "Be concise, structured, and never invent schemes or amounts."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Question: {query}\n\nKnowledge Graph Context:\n{context_text}",
                    },
                ],
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception:
            pass

    # Deterministic offline summary from KG triples
    schemes = sorted({t["source"] for t in triples if t.get("source_type") == "Scheme"})
    if schemes:
        bullet_lines = [f"- **{s}**" for s in schemes[:6]]
        return (
            f"Here are the matching Tamil Nadu scheme details from the Knowledge Graph:\n\n"
            + "\n".join(bullet_lines)
            + "\n\nExpand **Source** below to inspect the exact triples and graph connections."
        )
    return (
        f"Found **{len(triples)}** related Knowledge Graph relationships. "
        "Expand **Source** below to view the exact values and graph."
    )


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)
    backend: Literal["networkx", "neo4j"] = "networkx"
    limit: int = Field(default=12, ge=1, le=50)


class ChatResponse(BaseModel):
    answer: str
    allowed: bool
    stage: str
    reason: str
    backend_used: str
    guardrails_engine: str
    triples: list[dict[str, Any]]


@app.get("/health")
def health() -> dict[str, Any]:
    g = get_nx_graph()
    return {
        "status": "ok",
        "networkx_nodes": g.number_of_nodes(),
        "networkx_edges": g.number_of_edges(),
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    input_gate = guardrails.check_input(req.query)
    if not input_gate["allowed"]:
        return ChatResponse(
            answer=input_gate["refusal"],
            allowed=False,
            stage="input_rail",
            reason=input_gate["reason"],
            backend_used="none",
            guardrails_engine="nemo" if guardrails._nemo_rails else "rule_fallback",
            triples=[],
        )

    triples, backend_used = retrieve_triples(
        req.query, backend=req.backend, limit=req.limit
    )
    draft_answer = generate_grounded_answer(req.query, triples)
    validation = guardrails.validate_turn(req.query, draft_answer, triples)

    return ChatResponse(
        answer=validation["response"],
        allowed=validation["allowed"],
        stage=validation["stage"],
        reason=validation["reason"],
        backend_used=backend_used,
        guardrails_engine=validation["engine"],
        triples=triples if validation["allowed"] else [],
    )
