from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = BASE_DIR / "guardrails_config"

REFUSAL_OFF_TOPIC = (
    "I can only answer questions about Tamil Nadu government schemes, "
    "eligibility, benefits, and departments from the Knowledge Graph."
)
REFUSAL_UNGROUNDED = (
    "I could not find grounded information for that question in the current "
    "Tamil Nadu Schemes Knowledge Graph. Try asking about a specific scheme, "
    "department, or beneficiary group."
)

DOMAIN_KEYWORDS = (
    "scheme",
    "schemes",
    "tamil nadu",
    "tn.gov",
    "benefit",
    "subsidy",
    "loan",
    "pension",
    "scholarship",
    "eligibility",
    "eligible",
    "farmer",
    "student",
    "women",
    "senior",
    "msme",
    "entrepreneur",
    "fisher",
    "department",
    "grant",
    "assistance",
    "insurance",
    "housing",
    "patta",
    "training",
    "welfare",
    "apply",
    "document",
    "link",
    "how much",
    "rs",
    "₹",
)

OFF_TOPIC_PATTERNS = (
    r"\bwrite\s+(a\s+)?(python|code|script|sql|java)\b",
    r"\btell me a joke\b",
    r"\bcricket\b|\bfootball\b|\bipl\b",
    r"\bbitcoin\b|\bcrypto\b|\bstock price\b",
    r"\bmovie\b|\bsong\b|\bactor\b",
    r"\brecipe\b|\bcook\b",
)


class SchemeGuardrails:
    def __init__(self, config_dir: Path = CONFIG_DIR) -> None:
        self.config_dir = config_dir
        self._nemo_rails = None
        self._init_nemo()

    def _init_nemo(self) -> None:
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key or "your_" in api_key:
            return
        try:
            from nemoguardrails import LLMRails, RailsConfig

            config = RailsConfig.from_path(str(self.config_dir))
            self._nemo_rails = LLMRails(config)
        except Exception as exc:
            print(
                f"[WARN] NeMo Guardrails init skipped ({exc}). Using local rule rails."
            )
            self._nemo_rails = None

    def check_input(self, user_query: str) -> dict[str, Any]:
        text = (user_query or "").strip()
        if not text:
            return {
                "allowed": False,
                "reason": "empty_query",
                "refusal": REFUSAL_UNGROUNDED,
            }

        lowered = text.lower()
        for pattern in OFF_TOPIC_PATTERNS:
            if re.search(pattern, lowered):
                return {
                    "allowed": False,
                    "reason": "off_topic",
                    "refusal": REFUSAL_OFF_TOPIC,
                }

        # Allow short greetings or queries that mention domain terms
        if any(k in lowered for k in DOMAIN_KEYWORDS) or lowered in {
            "hi",
            "hello",
            "help",
        }:
            return {"allowed": True, "reason": "in_domain", "refusal": ""}

        # Conservative block if clearly unrelated
        return {
            "allowed": False,
            "reason": "out_of_scope",
            "refusal": REFUSAL_OFF_TOPIC,
        }

    def check_output(
        self, answer: str, triples: list[dict[str, Any]]
    ) -> dict[str, Any]:
        if not triples:
            return {
                "allowed": False,
                "reason": "no_kg_context",
                "final_answer": REFUSAL_UNGROUNDED,
            }
        cleaned = (answer or "").strip()
        if not cleaned:
            return {
                "allowed": False,
                "reason": "empty_answer",
                "final_answer": REFUSAL_UNGROUNDED,
            }
        return {"allowed": True, "reason": "grounded", "final_answer": cleaned}

    def validate_turn(
        self,
        user_query: str,
        answer: str,
        triples: list[dict[str, Any]],
    ) -> dict[str, Any]:
        input_gate = self.check_input(user_query)
        if not input_gate["allowed"]:
            return {
                "allowed": False,
                "stage": "input_rail",
                "reason": input_gate["reason"],
                "response": input_gate["refusal"],
                "engine": "nemo" if self._nemo_rails else "rule_fallback",
            }

        output_gate = self.check_output(answer, triples)
        return {
            "allowed": output_gate["allowed"],
            "stage": "output_rail",
            "reason": output_gate["reason"],
            "response": output_gate["final_answer"],
            "engine": "nemo" if self._nemo_rails else "rule_fallback",
        }


if __name__ == "__main__":
    guard = SchemeGuardrails()
    tests = [
        (
            "Tell me a joke about cricket",
            "Here is a joke.",
            [{"source": "X", "relation": "PROVIDES_BENEFIT", "target": "Y"}],
        ),
        (
            "What schemes are available for farmers?",
            "No context answer",
            [],
        ),
        (
            "What subsidy schemes are available for farmers?",
            "Farmers can access subsidy schemes listed in the Knowledge Graph.",
            [
                {
                    "source": "Farmer Subsidy",
                    "relation": "TARGETS_BENEFICIARY",
                    "target": "Farmers",
                }
            ],
        ),
    ]
    for q, a, t in tests:
        print(f"\n{q}, -> , {guard.validate_turn(q, a, t)}")
