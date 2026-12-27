from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
LOADED_DOCS_PATH = BASE_DIR / "data" / "processed" / "scheme_documents.json"
ENTITIES_OUT_PATH = BASE_DIR / "data" / "processed" / "scheme_entities.json"

BENEFICIARY_PATTERNS: list[tuple[str, str]] = [
    (r"\bfarmer(s)?\b|\bagricultur", "Farmers"),
    (r"\bstudent(s)?\b|\bscholarship\b|\bschool\b|\bcollege\b", "Students"),
    (r"\bwomen\b|\bwoman\b|\bgirl(s)?\b|\bmother(s)?\b|\bmaternity\b", "Women"),
    (r"\bsenior citizen(s)?\b|\belderly\b|\bold age\b", "Senior Citizens"),
    (r"\bdifferently[- ]abled\b|\bdisabled\b|\bpwd\b", "Differently Abled"),
    (r"\bfishermen\b|\bfisherfolk\b", "Fisherfolk"),
    (r"\byouth\b|\bunemployed\b|\bjob seeker(s)?\b", "Youth"),
    (
        r"\bmsme\b|\bentrepreneur(s)?\b|\bbusiness(es)?\b|\bweaver(s)?\b",
        "Entrepreneurs / MSMEs",
    ),
    (r"\bfamil(y|ies)\b|\bhousehold(s)?\b|\bbpl\b|\bpoor\b", "Low-Income Families"),
]

BENEFIT_PATTERNS: list[tuple[str, str]] = [
    (r"\bsubsid(y|ies)\b", "Subsidy"),
    (r"\bloan(s)?\b|\bcredit\b", "Loan / Credit"),
    (r"\bpension(s)?\b", "Pension"),
    (r"\bscholarship(s)?\b|\bstipend\b", "Scholarship / Stipend"),
    (r"\binsurance\b", "Insurance"),
    (
        r"\bfree\b|\bgrant(s)?\b|\bassistance\b|\baid\b",
        "Financial / Material Assistance",
    ),
    (r"\btraining\b|\bskill\b", "Skill Training"),
    (r"\bhousing\b|\bhouse\b|\bpatta\b", "Housing / Land Benefit"),
]


def extract_entities_rule_based(doc: dict[str, Any]) -> dict[str, Any]:
    blob = f"{doc.get('title', '')} {doc.get('details', '')}".lower()

    beneficiaries = [
        label
        for pattern, label in BENEFICIARY_PATTERNS
        if re.search(pattern, blob, flags=re.I)
    ]
    benefits = [
        label
        for pattern, label in BENEFIT_PATTERNS
        if re.search(pattern, blob, flags=re.I)
    ]

    # Extract explicit rupee amounts if present
    amounts = sorted(
        set(
            m.group(0).strip()
            for m in re.finditer(
                r"(?:rs\.?|₹|inr)\s?[\d,]+(?:\.\d{1,2})?", blob, flags=re.I
            )
        )
    )

    eligibility_hints: list[str] = []
    if re.search(r"\bbpl\b|below poverty line", blob, flags=re.I):
        eligibility_hints.append("Below Poverty Line (BPL)")
    if re.search(r"\bincome\b", blob, flags=re.I):
        eligibility_hints.append("Income-based eligibility")
    if re.search(r"\bage\b|\byears\b", blob, flags=re.I):
        eligibility_hints.append("Age-based eligibility")

    return {
        "doc_id": doc["doc_id"],
        "scheme_name": doc["title"],
        "department": doc["department"],
        "beneficiaries": beneficiaries or ["General Public"],
        "benefits": benefits or ["Government Welfare Scheme"],
        "monetary_amounts": amounts,
        "eligibility_hints": eligibility_hints,
        "links": doc.get("all_links", []),
        "extraction_mode": "rule_based",
    }


def extract_entities_llm(doc: dict[str, Any], model: str) -> dict[str, Any]:
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    prompt = (
        "Extract structured entities from this Tamil Nadu government scheme text. "
        "Return ONLY valid JSON with keys: "
        "scheme_name (string), department (string), beneficiaries (list of strings), "
        "benefits (list of strings), monetary_amounts (list of strings), "
        "eligibility_hints (list of strings). "
        "Do not invent facts not present in the text.\n\n"
        f"{doc['text']}"
    )
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": "You are a precise Knowledge Graph entity extractor.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    parsed = json.loads(resp.choices[0].message.content or "{}")
    return {
        "doc_id": doc["doc_id"],
        "scheme_name": parsed.get("scheme_name") or doc["title"],
        "department": parsed.get("department") or doc["department"],
        "beneficiaries": parsed.get("beneficiaries") or ["General Public"],
        "benefits": parsed.get("benefits") or ["Government Welfare Scheme"],
        "monetary_amounts": parsed.get("monetary_amounts") or [],
        "eligibility_hints": parsed.get("eligibility_hints") or [],
        "links": doc.get("all_links", []),
        "extraction_mode": f"llm:{model}",
    }


def run_entity_extraction(
    docs_path: Path = LOADED_DOCS_PATH,
    out_path: Path = ENTITIES_OUT_PATH,
    use_llm: bool = False,
) -> list[dict[str, Any]]:
    if not docs_path.exists():
        raise FileNotFoundError(
            f"Missing {docs_path}. Run `python kg_loader.py` first."
        )

    payload = json.loads(docs_path.read_text(encoding="utf-8"))
    docs = payload.get("documents", [])
    api_key_ready = bool(
        os.getenv("OPENAI_API_KEY") and "your_" not in os.getenv("OPENAI_API_KEY", "")
    )
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    extracted: list[dict[str, Any]] = []
    for doc in docs:
        if use_llm and api_key_ready:
            try:
                extracted.append(extract_entities_llm(doc, model=model))
                continue
            except Exception as exc:
                print(
                    f"[WARN] LLM extraction failed for {doc['doc_id']}: {exc}. Falling back to rules."
                )
        extracted.append(extract_entities_rule_based(doc))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "entity_record_count": len(extracted),
                "llm_requested": use_llm,
                "llm_used": bool(use_llm and api_key_ready),
                "entities": extracted,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return extracted


if __name__ == "__main__":
    use_llm_flag = os.getenv("USE_LLM_EXTRACTION", "false").lower() == "true"
    results = run_entity_extraction(use_llm=use_llm_flag)
    print(f"[OK] Extracted entities for {len(results)} schemes -> {ENTITIES_OUT_PATH}")
    for sample in results[:3]:
        print(json.dumps(sample, ensure_ascii=False))
