from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
ENTITIES_PATH = BASE_DIR / "data" / "processed" / "scheme_entities.json"
TRIPLES_OUT_PATH = BASE_DIR / "data" / "processed" / "scheme_triples.json"


@dataclass
class KGTriple:
    source: str
    source_type: str
    relation: str
    target: str
    target_type: str
    doc_id: str
    source_url: str = ""


def clean_node_label(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "")).strip()


def build_triples(entities_payload: dict[str, Any]) -> list[KGTriple]:
    triples: list[KGTriple] = []
    seen: set[tuple[str, str, str, str]] = set()

    for item in entities_payload.get("entities", []):
        doc_id = clean_node_label(item.get("doc_id", ""))
        scheme = clean_node_label(item.get("scheme_name", ""))
        department = clean_node_label(item.get("department", ""))
        links = item.get("links") or []
        primary_link = clean_node_label(links[0]) if links else ""

        if not scheme:
            continue

        def add_triple(
            src: str, src_type: str, rel: str, dst: str, dst_type: str, url: str = ""
        ) -> None:
            src_c, rel_c, dst_c = (
                clean_node_label(src),
                clean_node_label(rel),
                clean_node_label(dst),
            )
            if not (src_c and rel_c and dst_c):
                return
            key = (src_c.lower(), rel_c, dst_c.lower(), doc_id)
            if key in seen:
                return
            seen.add(key)
            triples.append(
                KGTriple(
                    source=src_c,
                    source_type=src_type,
                    relation=rel_c,
                    target=dst_c,
                    target_type=dst_type,
                    doc_id=doc_id,
                    source_url=url,
                )
            )

        if department:
            add_triple(
                scheme,
                "Scheme",
                "ADMINISTERED_BY",
                department,
                "Department",
                primary_link,
            )

        for beneficiary in item.get("beneficiaries") or []:
            add_triple(
                scheme,
                "Scheme",
                "TARGETS_BENEFICIARY",
                beneficiary,
                "BeneficiaryGroup",
                primary_link,
            )

        for benefit in item.get("benefits") or []:
            add_triple(
                scheme, "Scheme", "PROVIDES_BENEFIT", benefit, "Benefit", primary_link
            )

        for amount in item.get("monetary_amounts") or []:
            add_triple(scheme, "Scheme", "HAS_AMOUNT", amount, "Amount", primary_link)

        for hint in item.get("eligibility_hints") or []:
            add_triple(
                scheme,
                "Scheme",
                "REQUIRES_ELIGIBILITY",
                hint,
                "Eligibility",
                primary_link,
            )

        if primary_link:
            add_triple(
                scheme,
                "Scheme",
                "HAS_SOURCE_LINK",
                primary_link,
                "DocumentLink",
                primary_link,
            )

    return triples


def run_relationship_mapping(
    input_path: Path = ENTITIES_PATH,
    output_path: Path = TRIPLES_OUT_PATH,
) -> list[dict[str, Any]]:
    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing {input_path}. Run Step 2 (`python kg_entities.py`) first."
        )

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    triples = build_triples(payload)
    rows = [asdict(t) for t in triples]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "triple_count": len(rows),
                "triples": rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return rows


if __name__ == "__main__":
    mapped = run_relationship_mapping()
    print(f"[OK] Mapped {len(mapped)} triples -> {TRIPLES_OUT_PATH}")
    for sample in mapped[:5]:
        print(json.dumps(sample, ensure_ascii=False))
