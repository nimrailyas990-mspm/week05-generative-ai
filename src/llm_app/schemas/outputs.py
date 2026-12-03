"""Output contract for claim classification (validated with Pydantic)."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ClaimType = Literal["vehicle", "property", "travel", "other"]
Priority = Literal["low", "medium", "high"]


class ClaimInput(BaseModel):
    """Input layer: a claim description must be present and reasonably sized."""

    claim_id: str
    description: str = Field(min_length=10, max_length=2000)

    @field_validator("description")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("description cannot be blank")
        return value.strip()


class ClaimResult(BaseModel):
    """Structured result the model must return."""

    claim_type: ClaimType
    priority: Priority
    summary: str = Field(min_length=5, max_length=300)
    missing_information: list[str]
    needs_human_review: bool
    rationale: str = Field(min_length=5)


class ExtractedFacts(BaseModel):
    """Stage 1 of the prompt chain."""

    facts: list[str]
    missing_information: list[str]
