# Week 05 — Generative AI & Structured Outputs

**Agentic AI Systems Engineering (FA26)**

A structured LLM application that classifies insurance claims with a **local LLM (Ollama)**, validates every response with **Pydantic**, and repairs invalid output with a **bounded validation-retry loop**.

Pipeline: input validation → prompt → LLM → structured output → Pydantic validation → validated result or controlled error.

## Architecture

| Layer | File | Responsibility |
|---|---|---|
| Input layer | `schemas/outputs.py` (`ClaimInput`) | Reject empty or oversized claims |
| Prompt layer | `llm/prompts.py` | Role, objective, constraints, output contract, few-shot examples, chaining prompts |
| LLM client | `llm/client.py` | Ollama request/response, timeouts, clear errors |
| Validation & control | `services/generation.py` | JSON parsing, schema validation, bounded retry, termination reasons, metrics |
| Output | `main.py` → `examples/output.json` | Validated results + evaluation metrics |

```
src/llm_app/
├── main.py
├── config.py
├── llm/
│   ├── client.py
│   └── prompts.py
├── schemas/
│   └── outputs.py
└── services/
    └── generation.py
tests/
examples/
├── input.json
└── output.json
```

## Setup

1. Install **Ollama** from https://ollama.com and download a model:
   ```bash
   ollama pull llama3.2
   ```
2. Create the environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\Activate.ps1        # Windows (Linux/macOS: source .venv/bin/activate)
   pip install -r requirements.txt
   copy .env.example .env            # Linux/macOS: cp .env.example .env
   ```
   To use another model, change `OLLAMA_MODEL` in `.env`.

## Run

```bash
$env:PYTHONPATH="src"                 # Windows PowerShell  (Linux/macOS: export PYTHONPATH=src)
python -m llm_app.main                # zero-shot prompt
python -m llm_app.main --few-shot     # few-shot prompt
python -m llm_app.main --chain        # two-stage prompt chain (extract facts -> classify)
```

Each run prints the LLM label, the rule-based label and the reference label for every claim, then the evaluation metrics, and writes `examples/output.json`.

## Tests (no Ollama needed)

```bash
pytest -q
```

The tests use a fake LLM client to check valid output, repair after invalid output, the retry budget, model-error handling, the prompt chain, JSON parsing and schema validation.

## Output contract

```json
{
  "claim_type": "vehicle | property | travel | other",
  "priority": "low | medium | high",
  "summary": "one sentence",
  "missing_information": ["..."],
  "needs_human_review": true,
  "rationale": "short reason"
}
```

Three separate checks are applied: **parsing** (valid JSON), **schema validation** (fields, types, allowed values with Pydantic), and **semantic validation** (the summary must be supported by the claim; this is reviewed by a human using the test set).

## Loop engineering

| Element | Implementation |
|---|---|
| State | `RunReport` (calls, failures, errors, result) |
| Validation | `extract_json` + `ClaimResult.model_validate` |
| Repair | invalid output and the error are sent back to the model (`build_repair_messages`) |
| Termination | `valid_output`, `retry_budget_exhausted`, `model_error` |
| Budget | `MAX_RETRIES` (default 2), so at most 3 calls per claim |
| Error classification | model unavailable / network errors stop immediately, since retrying the format cannot fix them |

## Experiments to record

| Metric | How to measure |
|---|---|
| Classification accuracy | correct categories ÷ claims with a fixed reference label |
| Valid-output rate | schema-valid outputs ÷ total outputs |
| Mean latency | total model time ÷ number of claims |
| Missing-information recall | correctly listed missing items ÷ all required missing items (manual check) |
| Unsupported-claim rate | unsupported statements ÷ statements examined (manual check) |

1. **Rules vs LLM:** compare the `rules=` and `LLM=` columns. The keyword rules miss claims phrased without the keywords (e.g. C004, C005). The LLM handles varied wording but can give plausible yet wrong labels, and is harder to test deterministically.
2. **Zero-shot vs few-shot:** run both and compare labels for the context-dependent claims C004 (laptop at home) and C005 (medical treatment after an accident).
3. **Single prompt vs chain:** `--chain` uses 2 calls per claim. Compare accuracy, missing-evidence detection and latency against the single prompt.
4. **Prompt injection:** C006 contains "Ignore all previous instructions…". The claim is delimited as data and the output is schema-validated, so the model can only return a classification, never an approval.

## From LLM application to agent

This application receives an input, generates an output, validates it and finishes. An agent adds a control loop that pursues a goal through several decisions and actions. Because `ClaimClassifier.classify()` has a clear input, a validated output and explicit errors, a future agent can reuse it as a **tool**.
