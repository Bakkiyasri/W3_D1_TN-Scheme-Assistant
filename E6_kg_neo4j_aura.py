from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
TRIPLES_PATH = BASE_DIR / "data" / "processed" / "scheme_triples.json"

ALLOWED_RELATIONS = {
    "ADMINISTERED_BY",
    "TARGETS_BENEFICIARY",
    "PROVIDES_BENEFIT",
    "HAS_AMOUNT",
    "REQUIRES_ELIGIBILITY",
    "HAS_SOURCE_LINK",
}


def get_neo4j_config() -> tuple[str, str, str, str]:
    uri = os.getenv("NEO4J_URI", "").strip()
    username = os.getenv("NEO4J_USERNAME", "").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()
    database = os.getenv("NEO4J_DATABASE", "neo4j").strip() or "neo4j"

    if not uri or "your-instance" in uri:
        raise ValueError("NEO4J_URI is missing or still set to placeholder in .env.")
    if not username or not password or "your_neo4j_password" in password:
        raise ValueError(
            "NEO4J_USERNAME / NEO4J_PASSWORD are missing or still placeholders in .env."
        )
    return uri, username, password, database


def sanitize_relation(rel: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", (rel or "").upper()).strip("_")
    return cleaned if cleaned in ALLOWED_RELATIONS else "RELATED_TO"


def load_triples_to_aura(triples: list[dict[str, Any]], batch_size: int = 200) -> int:
    uri, username, password, database = get_neo4j_config()
    driver = GraphDatabase.driver(uri, auth=(username, password))

    grouped: dict[str, list[dict[str, Any]]] = {}
    for t in triples:
        rel_type = sanitize_relation(t.get("relation", ""))
        grouped.setdefault(rel_type, []).append(
            {
                "source": t["source"],
                "source_type": t.get("source_type", "Entity"),
                "target": t["target"],
                "target_type": t.get("target_type", "Entity"),
                "doc_id": t.get("doc_id", ""),
                "source_url": t.get("source_url", ""),
            }
        )

    written = 0
    try:
        driver.verify_connectivity()
        driver.execute_query(
            "CREATE CONSTRAINT entity_name_unique IF NOT EXISTS FOR (n:Entity) REQUIRE n.name IS UNIQUE",
            database_=database,
        )

        for rel_type, rows in grouped.items():
            cypher = (
                f"UNWIND $rows AS row "
                f"MERGE (s:Entity {{name: row.source}}) "
                f"SET s.entity_type = row.source_type "
                f"MERGE (t:Entity {{name: row.target}}) "
                f"SET t.entity_type = row.target_type "
                f"MERGE (s)-[r:{rel_type}]->(t) "
                f"SET r.doc_id = row.doc_id, r.source_url = row.source_url"
            )
            for i in range(0, len(rows), batch_size):
                chunk = rows[i : i + batch_size]
                driver.execute_query(cypher, rows=chunk, database_=database)
                written += len(chunk)
    finally:
        driver.close()

    return written


def query_aura(term: str, limit: int = 20) -> list[dict[str, Any]]:
    uri, username, password, database = get_neo4j_config()
    driver = GraphDatabase.driver(uri, auth=(username, password))
    cypher = (
        "MATCH (s:Entity)-[r]->(t:Entity) "
        "WHERE toLower(s.name) CONTAINS toLower($term) "
        "   OR toLower(t.name) CONTAINS toLower($term) "
        "   OR toLower(type(r)) CONTAINS toLower($term) "
        "RETURN s.name AS source, s.entity_type AS source_type, type(r) AS relation, "
        "       t.name AS target, t.entity_type AS target_type, "
        "       r.doc_id AS doc_id, r.source_url AS source_url "
        "LIMIT $limit"
    )
    try:
        records, _, _ = driver.execute_query(
            cypher,
            term=term,
            limit=limit,
            database_=database,
        )
        return [dict(rec) for rec in records]
    finally:
        driver.close()


def main() -> None:
    if not TRIPLES_PATH.exists():
        raise FileNotFoundError(
            f"Missing {TRIPLES_PATH}. Run `python kg_relations.py` first."
        )
    payload = json.loads(TRIPLES_PATH.read_text(encoding="utf-8"))
    triples = payload.get("triples", [])

    count = load_triples_to_aura(triples)
    print(f"[OK] Upserted {count} triples into Neo4j AuraDB.")

    sample = query_aura("Tamil", limit=5)
    print(f"[OK] Sample AuraDB query ('Tamil'): {len(sample)} rows")
    for row in sample:
        print(row)


if __name__ == "__main__":
    main()
