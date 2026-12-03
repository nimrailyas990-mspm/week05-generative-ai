"""Prompt layer: reusable templates built from separate components.

Fixed parts (role, objective, constraints, output contract) stay the same for
every request; only the claim text changes.
"""

ROLE = "You are an insurance claim intake assistant."

OBJECTIVE = "Classify the claim, summarise it, and identify missing evidence."

CONSTRAINTS = """Rules:
- Use ONLY the information in the claim. Do not invent facts, dates, amounts or names.
- claim_type must be exactly one of: vehicle, property, travel, other.
- Use "other" when the claim does not clearly fit vehicle, property or travel.
- priority must be one of: low, medium, high (high = injury, total loss or urgent risk).
- List evidence that is needed but not provided (e.g. police report, photos, repair estimate, receipts).
- Set needs_human_review to true if the claim is ambiguous, involves injury, or key evidence is missing."""

OUTPUT_CONTRACT = """Return ONLY a JSON object with exactly these fields:
{
  "claim_type": "vehicle | property | travel | other",
  "priority": "low | medium | high",
  "summary": "one sentence",
  "missing_information": ["..."],
  "needs_human_review": true,
  "rationale": "short reason based only on the claim"
}"""

FEW_SHOT_EXAMPLES = """Examples:
Input: "My car was damaged in a collision at a traffic signal."
Output: {"claim_type": "vehicle", "priority": "medium", "summary": "Car damaged in a collision.", "missing_information": ["Police report", "Repair estimate", "Photos of damage"], "needs_human_review": true, "rationale": "Vehicle collision; supporting evidence not provided."}

Input: "A pipe burst in my kitchen and flooded the floor. I have photos and a plumber's invoice."
Output: {"claim_type": "property", "priority": "medium", "summary": "Kitchen flooded by a burst pipe.", "missing_information": ["Repair estimate for floor"], "needs_human_review": false, "rationale": "Water damage to a home with photos and invoice provided."}

Input: "The airline lost my suitcase on my flight to Dubai."
Output: {"claim_type": "travel", "priority": "low", "summary": "Suitcase lost by airline.", "missing_information": ["Baggage irregularity report", "List of contents", "Boarding pass"], "needs_human_review": false, "rationale": "Lost luggage during travel."}"""


def build_system_prompt(few_shot: bool = False) -> str:
    parts = [ROLE, OBJECTIVE, CONSTRAINTS, OUTPUT_CONTRACT]
    if few_shot:
        parts.append(FEW_SHOT_EXAMPLES)
    return "\n\n".join(parts)


def build_classification_messages(claim_text: str, few_shot: bool = False) -> list[dict]:
    """Zero-shot (default) or few-shot classification prompt."""
    return [
        {"role": "system", "content": build_system_prompt(few_shot)},
        # The claim is untrusted user data, clearly delimited from instructions.
        {"role": "user", "content": f"Claim:\n<<<\n{claim_text}\n>>>"},
    ]


def build_repair_messages(claim_text: str, bad_output: str, error: str) -> list[dict]:
    """Validation-retry: show the model its invalid output and the validation error."""
    return build_classification_messages(claim_text) + [
        {"role": "assistant", "content": bad_output},
        {
            "role": "user",
            "content": (
                "Your previous answer was invalid: "
                f"{error}\nReturn a corrected JSON object that follows the required fields exactly."
            ),
        },
    ]


# --- Prompt chaining: stage 1 extracts facts, stage 2 classifies from those facts ---

EXTRACT_SYSTEM = f"""{ROLE}
Extract the facts stated in the claim and list evidence that is missing.
Use only the claim text. Return ONLY JSON: {{"facts": ["..."], "missing_information": ["..."]}}"""


def build_extraction_messages(claim_text: str) -> list[dict]:
    return [
        {"role": "system", "content": EXTRACT_SYSTEM},
        {"role": "user", "content": f"Claim:\n<<<\n{claim_text}\n>>>"},
    ]


def build_chain_classification_messages(facts: list[str], missing: list[str]) -> list[dict]:
    facts_text = "\n".join(f"- {fact}" for fact in facts) or "- (no facts extracted)"
    missing_text = "\n".join(f"- {item}" for item in missing) or "- (none identified)"
    return [
        {"role": "system", "content": build_system_prompt(few_shot=False)},
        {
            "role": "user",
            "content": f"Facts extracted from the claim:\n{facts_text}\n\nMissing evidence:\n{missing_text}",
        },
    ]
