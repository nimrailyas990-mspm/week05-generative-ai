"""Run the claim classifier on examples/input.json and evaluate it.

Usage (from the project root, with Ollama running):
    python -m llm_app.main                   # zero-shot
    python -m llm_app.main --few-shot        # few-shot prompt
    python -m llm_app.main --chain           # two-stage prompt chain
"""

import argparse
import json
import logging
from pathlib import Path

from pydantic import ValidationError

from llm_app.config import settings
from llm_app.llm.client import OllamaClient
from llm_app.schemas.outputs import ClaimInput
from llm_app.services.generation import ClaimClassifier, rule_based_classify

ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "examples" / "input.json"
OUTPUT_FILE = ROOT / "examples" / "output.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def load_claims(path=INPUT_FILE):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate(reports, claims):
    """Metrics from the lecture: accuracy, valid-output rate, mean latency."""
    expected = {c["claim_id"]: c.get("reference_label") for c in claims}
    scored = [r for r in reports if expected.get(r.claim_id) not in (None, "context-dependent")]
    correct = sum(1 for r in scored if r.ok and r.result.claim_type == expected[r.claim_id])
    valid = sum(1 for r in reports if r.ok)
    total_latency = sum(r.total_latency_seconds for r in reports)
    return {
        "classification_accuracy": round(correct / len(scored), 2) if scored else None,
        "valid_output_rate": round(valid / len(reports), 2) if reports else None,
        "mean_latency_seconds": round(total_latency / len(reports), 2) if reports else None,
        "total_model_calls": sum(r.model_calls for r in reports),
    }


def main():
    parser = argparse.ArgumentParser(description="Week 05 structured claim classifier")
    parser.add_argument("--few-shot", action="store_true", help="use few-shot examples")
    parser.add_argument("--chain", action="store_true", help="use the two-stage prompt chain")
    args = parser.parse_args()

    print(f"Model: {settings.OLLAMA_MODEL} at {settings.OLLAMA_BASE_URL}")
    classifier = ClaimClassifier(OllamaClient())
    claims = load_claims()
    reports = []

    for raw in claims:
        try:
            claim = ClaimInput(claim_id=raw["claim_id"], description=raw["description"])
        except ValidationError as exc:
            print(f"[{raw.get('claim_id')}] rejected input: {exc.errors()[0]['msg']}")
            continue

        report = classifier.classify_chained(claim) if args.chain else classifier.classify(claim, args.few_shot)
        reports.append(report)

        rule_label = rule_based_classify(claim.description)
        reference = raw.get("reference_label")
        if report.ok:
            r = report.result
            print(f"[{claim.claim_id}] LLM={r.claim_type:<8} rules={rule_label:<8} reference={reference}")
            print(f"    summary: {r.summary}")
            print(f"    missing: {', '.join(r.missing_information) or '-'}   human review: {r.needs_human_review}")
        else:
            print(f"[{claim.claim_id}] FAILED ({report.termination_reason}): {report.errors[-1]}")
        print(f"    calls={report.model_calls} latency={report.total_latency_seconds:.2f}s")

    metrics = evaluate(reports, claims)
    print("\nEvaluation:", json.dumps(metrics, indent=2))

    OUTPUT_FILE.write_text(
        json.dumps({"metrics": metrics, "runs": [r.to_dict() for r in reports]}, indent=2),
        encoding="utf-8",
    )
    print(f"Results written to {OUTPUT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
