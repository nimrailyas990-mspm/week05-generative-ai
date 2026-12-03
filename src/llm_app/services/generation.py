"""Validation and control layer.

Generate a candidate -> parse JSON -> validate schema -> return it, or repair
with a bounded number of retries. Every run records why it stopped.
"""

import json
import logging
import re
from dataclasses import dataclass, field

from pydantic import ValidationError

from llm_app.config import settings
from llm_app.llm.client import LLMError
from llm_app.llm.prompts import (
    build_chain_classification_messages,
    build_classification_messages,
    build_extraction_messages,
    build_repair_messages,
)
from llm_app.schemas.outputs import ClaimInput, ClaimResult, ExtractedFacts

logger = logging.getLogger("llm_app")


@dataclass
class RunReport:
    """Observability for one classification run."""

    claim_id: str
    result: ClaimResult | None = None
    termination_reason: str = ""
    model_calls: int = 0
    validation_failures: int = 0
    total_latency_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.result is not None

    def to_dict(self) -> dict:
        return {
            "claim_id": self.claim_id,
            "ok": self.ok,
            "result": self.result.model_dump() if self.result else None,
            "termination_reason": self.termination_reason,
            "model_calls": self.model_calls,
            "validation_failures": self.validation_failures,
            "total_latency_seconds": round(self.total_latency_seconds, 3),
            "errors": self.errors,
        }


def extract_json(text: str) -> dict:
    """Parsing check: accept a JSON object, even if wrapped in ```json fences."""
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


class ClaimClassifier:
    def __init__(self, client, max_retries: int | None = None):
        self.client = client
        self.max_retries = settings.MAX_RETRIES if max_retries is None else max_retries

    def classify(self, claim: ClaimInput, few_shot: bool = False) -> RunReport:
        report = RunReport(claim_id=claim.claim_id)
        messages = build_classification_messages(claim.description, few_shot=few_shot)

        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.chat(messages, json_mode=True)
            except LLMError as exc:
                # Model unavailable / network failure: retrying the format will not help.
                report.errors.append(str(exc))
                report.termination_reason = "model_error"
                logger.error("Model error for %s: %s", claim.claim_id, exc)
                return report

            report.model_calls += 1
            report.total_latency_seconds += response.latency_seconds

            try:
                report.result = ClaimResult.model_validate(extract_json(response.content))
                report.termination_reason = "valid_output"
                logger.info("Claim %s classified on attempt %d", claim.claim_id, attempt + 1)
                return report
            except (json.JSONDecodeError, ValueError, ValidationError) as exc:
                report.validation_failures += 1
                error = _short_error(exc)
                report.errors.append(error)
                logger.warning("Invalid output for %s (attempt %d): %s", claim.claim_id, attempt + 1, error)
                messages = build_repair_messages(claim.description, response.content, error)

        report.termination_reason = "retry_budget_exhausted"
        return report

    def classify_chained(self, claim: ClaimInput) -> RunReport:
        """Two-stage chain: extract facts, then classify from the extracted facts."""
        report = RunReport(claim_id=claim.claim_id)
        try:
            first = self.client.chat(build_extraction_messages(claim.description), json_mode=True)
            report.model_calls += 1
            report.total_latency_seconds += first.latency_seconds
            extracted = ExtractedFacts.model_validate(extract_json(first.content))

            second = self.client.chat(
                build_chain_classification_messages(extracted.facts, extracted.missing_information),
                json_mode=True,
            )
            report.model_calls += 1
            report.total_latency_seconds += second.latency_seconds
            report.result = ClaimResult.model_validate(extract_json(second.content))
            report.termination_reason = "valid_output"
        except LLMError as exc:
            report.errors.append(str(exc))
            report.termination_reason = "model_error"
        except (json.JSONDecodeError, ValueError, ValidationError) as exc:
            report.validation_failures += 1
            report.errors.append(_short_error(exc))
            report.termination_reason = "invalid_output"
        return report


def rule_based_classify(text: str) -> str:
    """Conventional keyword baseline, for comparison with the LLM."""
    lowered = text.lower()
    if any(word in lowered for word in ("car", "vehicle", "collision", "motorbike")):
        return "vehicle"
    if any(word in lowered for word in ("house", "apartment", "pipe", "roof", "fire", "flood")):
        return "property"
    if any(word in lowered for word in ("flight", "luggage", "suitcase", "airline", "trip")):
        return "travel"
    return "other"


def _short_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or 'output'}: {err['msg']}" for err in exc.errors()
        )
    return f"{type(exc).__name__}: {exc}"
