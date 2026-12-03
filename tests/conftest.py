import json

import pytest

from llm_app.llm.client import LLMError, LLMResponse


class FakeClient:
    """Stands in for Ollama: returns scripted responses, so tests need no model."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, temperature=None, json_mode=False):
        self.calls.append(messages)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        content = item if isinstance(item, str) else json.dumps(item)
        return LLMResponse(content=content, latency_seconds=0.01)


VALID_RESULT = {
    "claim_type": "vehicle",
    "priority": "medium",
    "summary": "Car damaged in a rear-end collision.",
    "missing_information": ["Police report", "Repair estimate"],
    "needs_human_review": True,
    "rationale": "Collision described; evidence missing.",
}


@pytest.fixture
def valid_result():
    return dict(VALID_RESULT)


@pytest.fixture
def fake_client_factory():
    return FakeClient


@pytest.fixture
def llm_error():
    return LLMError("Cannot reach Ollama")
