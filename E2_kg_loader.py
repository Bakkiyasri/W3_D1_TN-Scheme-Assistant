from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
RAW_JSON_PATH = BASE_DIR / "data" / "raw" / "tn_schemes_latest.json"
LOADED_DOCS_PATH = BASE_DIR / "data" / "processed" / "scheme_documents.json"


@dataclass
class SchemeDocument:
    doc_id: str
    title: str
    department: str
    text: str
    details: str
    primary_link: str
    all_links: list[str] = field(default_factory=list)
    source_url: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def clean_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def make_doc_id(title: str, link: str) -> str:
    seed = f"{title.lower().strip()}|{link.lower().strip()}"
    return "scheme_" + hashlib.sha1(seed.encode("utf-8")).hexdigest()[:10]


def infer_department_from_page(page_title: str, source_url: str) -> str:
    if page_title:
        cleaned = re.sub(
            r"[-|]\s*Government of Tamil Nadu.*", "", page_title, flags=re.I
        ).strip()
        if cleaned and len(cleaned) > 3:
            return cleaned
    return (
        f"Tamil Nadu Department ({source_url})"
        if source_url
        else "Tamil Nadu Government"
    )


def load_scheme_documents(
    input_path: Path = RAW_JSON_PATH,
    output_path: Path = LOADED_DOCS_PATH,
) -> list[SchemeDocument]:
    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing {input_path}. Run Step 1 (`python scrape_tn_schemes.py`) first."
        )

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    source_url = payload.get("final_url") or payload.get("source_url") or ""
    page_title = clean_whitespace(payload.get("page_title", ""))
    default_department = infer_department_from_page(page_title, source_url)

    docs: list[SchemeDocument] = []
    seen_ids: set[str] = set()

    for idx, rec in enumerate(payload.get("records", [])):
        title = clean_whitespace(rec.get("title", ""))
        details = clean_whitespace(rec.get("details", ""))
        links = [
            u.strip() for u in rec.get("links", []) if isinstance(u, str) and u.strip()
        ]
        primary_link = links[0] if links else ""

        if not title:
            continue

        doc_id = make_doc_id(title, primary_link)
        if doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)

        text_parts = [f"Scheme: {title}", f"Department: {default_department}"]
        if details:
            text_parts.append(f"Details: {details}")
        if primary_link:
            text_parts.append(f"Link: {primary_link}")

        doc = SchemeDocument(
            doc_id=doc_id,
            title=title,
            department=default_department,
            text="\n".join(text_parts),
            details=details,
            primary_link=primary_link,
            all_links=links,
            source_url=source_url,
            metadata={
                "source_type": rec.get("source_type", "unknown"),
                "row_index": rec.get("row_index", idx),
                "table_index": rec.get("table_index"),
                "headers": rec.get("headers", []),
            },
        )
        docs.append(doc)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "document_count": len(docs),
                "source_url": source_url,
                "page_title": page_title,
                "documents": [asdict(d) for d in docs],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return docs


if __name__ == "__main__":
    loaded = load_scheme_documents()
    print(f"[OK] Loaded {len(loaded)} documents -> {LOADED_DOCS_PATH}")
    for sample in loaded[:3]:
        print(json.dumps(asdict(sample), ensure_ascii=False))
