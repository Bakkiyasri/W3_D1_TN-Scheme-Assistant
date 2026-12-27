from __future__ import annotations

import csv
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()

DEFAULT_URL = "https://www.tn.gov.in/scheme_list.php?dep_id=Mg=="
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()  # "value" - if empty


def fetch_html(url: str, timeout: int = 20) -> tuple[str, int, str]:
    headers = {
        "User-Agent": os.getenv(
            "USER_AGENT",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9,ta;q=0.8",
        "Connection": "keep-alive",
    }
    response = requests.get(url, headers=headers, timeout=timeout)
    status = response.status_code
    response.raise_for_status()
    response.encoding = response.apparent_encoding or "utf-8"
    return response.text, status, response.url


def detect_render_issue(html: str, records: list[dict[str, Any]]) -> str | None:
    lowered = html.lower()
    block_markers = [
        "access denied",
        "request rejected",
        "captcha",
        "cloudflare",
        "incapsula",
        "enable javascript",
    ]
    if any(marker in lowered for marker in block_markers) and len(records) == 0:
        return "Possible WAF/bot-block or JS challenge detected in HTML."
    if len(records) == 0:
        return (
            "No scheme rows/links parsed from static HTML. "
            "Page may be empty, restructured, or JS-rendered (fallback needed in later step)."
        )
    return None


def parse_schemes(html: str, source_url: str) -> tuple[str, list[dict[str, Any]]]:
    soup = BeautifulSoup(html, "html.parser")
    page_title = (
        clean_text(soup.title.string) if soup.title and soup.title.string else ""
    )

    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    # Strategy 1: Table rows (common on tn.gov.in scheme listings)
    for table_idx, table in enumerate(soup.find_all("table")):
        headers = [
            clean_text(th.get_text(" ", strip=True)) for th in table.find_all("th")
        ]
        for row_idx, tr in enumerate(table.find_all("tr")):
            cells = [
                clean_text(td.get_text(" ", strip=True))
                for td in tr.find_all(["td", "th"])
            ]
            if not cells or all(c in headers for c in cells):
                continue
            links = [
                urljoin(source_url, a["href"])
                for a in tr.find_all("a", href=True)
                if a["href"].strip()
            ]
            title = cells[0] if cells else ""
            summary = " | ".join(cells[1:]) if len(cells) > 1 else ""
            key = (title, links[0] if links else "")
            if title and key not in seen:
                seen.add(key)
                records.append(
                    {
                        "source_type": "table_row",
                        "table_index": table_idx,
                        "row_index": row_idx,
                        "headers": headers,
                        "title": title,
                        "details": summary,
                        "cells": cells,
                        "links": links,
                    }
                )

    # Strategy 2: Fallback scheme-like anchor tags if no tables yielded records
    if not records:
        for a in soup.find_all("a", href=True):
            text = clean_text(a.get_text(" ", strip=True))
            href = urljoin(source_url, a["href"].strip())
            if len(text) < 6:
                continue
            if any(
                k in href.lower()
                for k in ("scheme", "dep_id", "pdf", "view", "details")
            ):
                key = (text, href)
                if key not in seen:
                    seen.add(key)
                    records.append(
                        {
                            "source_type": "anchor",
                            "table_index": None,
                            "row_index": None,
                            "headers": [],
                            "title": text,
                            "details": "",
                            "cells": [text],
                            "links": [href],
                        }
                    )

    return page_title, records


def save_outputs(
    source_url: str,
    final_url: str,
    status_code: int,
    page_title: str,
    html: str,
    records: list[dict[str, Any]],
    warning: str | None,
) -> tuple[Path, Path, Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw_html_path = RAW_DIR / f"tn_schemes_{timestamp}.html"
    raw_json_path = RAW_DIR / "tn_schemes_latest.json"
    clean_csv_path = PROCESSED_DIR / "tn_schemes_latest.csv"

    raw_html_path.write_text(html, encoding="utf-8")

    payload = {
        "scraped_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_url": source_url,
        "final_url": final_url,
        "http_status": status_code,
        "page_title": page_title,
        "record_count": len(records),
        "warning": warning,
        "records": records,
    }
    raw_json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fieldnames = [
        "source_type",
        "table_index",
        "row_index",
        "title",
        "details",
        "primary_link",
        "all_links",
    ]
    with clean_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            links = r.get("links", [])
            writer.writerow(
                {
                    "source_type": r.get("source_type", ""),
                    "table_index": r.get("table_index", ""),
                    "row_index": r.get("row_index", ""),
                    "title": r.get("title", ""),
                    "details": r.get("details", ""),
                    "primary_link": links[0] if links else "",
                    "all_links": " ; ".join(links),
                }
            )

    return raw_html_path, raw_json_path, clean_csv_path


def main() -> None:
    url = os.getenv("TARGET_URL", DEFAULT_URL)
    timeout = int(os.getenv("REQUEST_TIMEOUT", "20"))

    try:
        html, status_code, final_url = fetch_html(url, timeout=timeout)
        
    except requests.RequestException as exc:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        error_report = {
            "scraped_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_url": url,
            "error": str(exc),
            "fallback_note": "Static requests failed; consider Playwright/Selenium or local HTML fixture in later step.",
        }
        err_path = RAW_DIR / "scrape_error_latest.json"
        err_path.write_text(json.dumps(error_report, indent=2), encoding="utf-8")
        print(f"[ERROR] Fetch failed: {exc}")
        print(f"[INFO] Wrote fallback diagnostic to {err_path}")
        raise SystemExit(1) from exc

    page_title, records = parse_schemes(html, final_url)
    warning = detect_render_issue(html, records)
    raw_html_path, raw_json_path, clean_csv_path = save_outputs(
        source_url=url,
        final_url=final_url,
        status_code=status_code,
        page_title=page_title,
        html=html,
        records=records,
        warning=warning,
    )

    print(f"[OK] HTTP {status_code} | Title: {page_title!r} | Records: {len(records)}")
    print(f"[OK] Raw HTML: {raw_html_path}")
    print(f"[OK] JSON:     {raw_json_path}")
    print(f"[OK] CSV:      {clean_csv_path}")
    if warning:
        print(f"[WARN] {warning}")

    print("\n--- Sample Output (up to 5 records) ---")
    for rec in records[:5]:
        print(json.dumps(rec, ensure_ascii=False))


if __name__ == "__main__":
    main()
