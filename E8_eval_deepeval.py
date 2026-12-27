from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
EVAL_DIR = BASE_DIR / "data" / "eval"
REPORT_PATH = EVAL_DIR / "deepeval_report.json"

THRESHOLD = float(os.getenv("DEEPEVAL_THRESHOLD", "0.7"))

# Baseline test suite anchored to KG triples
SAMPLE_TEST_CASES: list[dict[str, Any]] = [
    {
        "input": "Which beneficiary group is targeted by Farmer Subsidy Scheme?",
        "actual_output": "The Farmer Subsidy Scheme targets Farmers and provides a Subsidy.",
        "expected_output": "The Farmer Subsidy Scheme targets Farmers and provides a Subsidy.",
        "retrieval_context": [
            "Farmer Subsidy Scheme --[TARGETS_BENEFICIARY]--> Farmers",
            "Farmer Subsidy Scheme --[PROVIDES_BENEFIT]--> Subsidy",
        ],
    },
    {
        "input": "What benefits are provided by the Women Entrepreneurship Loan?",
        "actual_output": "Women Entrepreneurship Loan targets Women and provides Loan / Credit.",
        "expected_output": "Women Entrepreneurship Loan targets Women and provides Loan / Credit.",
        "retrieval_context": [
            "Women Entrepreneurship Loan --[TARGETS_BENEFICIARY]--> Women",
            "Women Entrepreneurship Loan --[PROVIDES_BENEFIT]--> Loan / Credit",
        ],
    },
]


def run_deepeval(
    test_cases: list[dict[str, Any]] = SAMPLE_TEST_CASES,
) -> dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY", "")
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    if not api_key or "your_" in api_key:
        report = {
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "skipped_missing_api_key",
            "threshold": THRESHOLD,
            "note": (
                "Set a valid OPENAI_API_KEY in .env to execute live DeepEval LLM-as-judge metrics "
                "(Faithfulness, AnswerRelevancy, ContextualPrecision, ContextualRecall)."
            ),
            "test_case_count": len(test_cases),
        }
        REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[SKIP] Missing OPENAI_API_KEY. Wrote status report -> {REPORT_PATH}")
        return report

    from deepeval import evaluate
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        FaithfulnessMetric,
    )
    from deepeval.test_case import LLMTestCase

    llm_cases = [
        LLMTestCase(
            input=tc["input"],
            actual_output=tc["actual_output"],
            expected_output=tc["expected_output"],
            retrieval_context=tc["retrieval_context"],
        )
        for tc in test_cases
    ]

    metrics = [
        FaithfulnessMetric(
            threshold=THRESHOLD, model=os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        ),
        AnswerRelevancyMetric(
            threshold=THRESHOLD, model=os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        ),
        ContextualPrecisionMetric(
            threshold=THRESHOLD, model=os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        ),
        ContextualRecallMetric(
            threshold=THRESHOLD, model=os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        ),
    ]

    results = evaluate(test_cases=llm_cases, metrics=metrics)

    summary_rows: list[dict[str, Any]] = []
    for tr in results.test_results:
        summary_rows.append(
            {
                "input": tr.input,
                "success": tr.success,
                "metrics": [
                    {
                        "name": m.name,
                        "score": m.score,
                        "threshold": m.threshold,
                        "success": m.success,
                        "reason": m.reason,
                    }
                    for m in (tr.metrics_data or [])
                ],
            }
        )

    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "threshold": THRESHOLD,
        "results": summary_rows,
    }
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[OK] DeepEval complete -> {REPORT_PATH}")
    return report


if __name__ == "__main__":
    run_deepeval()
