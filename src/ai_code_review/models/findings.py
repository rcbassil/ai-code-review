"""Finding, deduplication, and filter models."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from ai_code_review.models.diff import DiffSide


class Severity(StrEnum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"

    @property
    def rank(self) -> int:
        order = {
            Severity.CRITICAL: 5,
            Severity.HIGH: 4,
            Severity.MEDIUM: 3,
            Severity.LOW: 2,
            Severity.INFO: 1,
        }
        return order[self]


class Category(StrEnum):
    LOGIC = "logic"
    PERFORMANCE = "performance"
    SECURITY = "security"
    ARCHITECTURE = "architecture"


class AgentName(StrEnum):
    LOGIC = "logic_agent"
    PERFORMANCE = "performance_agent"
    SECURITY = "security_agent"
    ARCHITECTURAL = "architectural_agent"
    FILTER = "filter_agent"


class SuggestedFix(BaseModel):
    """Actionable code replacement suitable for a GitHub inline suggestion block."""

    description: str = Field(description="Brief explanation of why this fix resolves the issue.")
    replacement_code: str | None = Field(
        default=None,
        description=(
            "Exact replacement code lines for the target line range. "
            "No markdown code fences. Leave null if a local inline patch is not safe/clear."
        ),
    )
    start_line: int | None = Field(
        default=None,
        ge=1,
        description="Optional start line for a multi-line GitHub suggestion.",
    )
    end_line: int | None = Field(
        default=None,
        ge=1,
        description="Optional end line for a multi-line GitHub suggestion.",
    )


class CandidateFinding(BaseModel):
    """Schema requested directly from specialist review agents via structured output."""

    path: str = Field(description="Repository-relative file path from the diff.")
    line: int = Field(ge=1, description="Primary line number of the issue in the file.")
    end_line: int | None = Field(
        default=None,
        ge=1,
        description="Optional ending line number if the issue spans multiple lines.",
    )
    side: DiffSide = Field(
        default="RIGHT", description="RIGHT for new/context lines, LEFT removed."
    )
    severity: Severity
    category: Category
    title: str = Field(max_length=140, description="Short, specific finding title.")
    comment: str = Field(description="Clear inline review comment explaining the issue and impact.")
    evidence: str = Field(
        default="",
        description="Concrete code, AST, Semgrep rule, or call-graph evidence supporting this.",
    )
    confidence: float = Field(ge=0.0, le=1.0, default=0.8)
    suggested_fix: SuggestedFix | None = None
    semgrep_rule_ids: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)

    @field_validator("path")
    @classmethod
    def normalize_path(cls, value: str) -> str:
        return value.strip().lstrip("./")

    @field_validator("end_line")
    @classmethod
    def validate_end_line(cls, value: int | None, info) -> int | None:
        start = info.data.get("line")
        if value is not None and start is not None and value < start:
            return start
        return value


class AgentReviewOutput(BaseModel):
    """Structured output returned by each specialist agent."""

    summary: str = Field(description="Concise summary of this agent's findings on the PR.")
    findings: list[CandidateFinding] = Field(default_factory=list)


class ReviewFinding(CandidateFinding):
    """Tracked finding enriched with identity, provenance, and dedup metadata."""

    id: str = Field(default_factory=lambda: uuid4().hex[:10])
    source_agent: AgentName
    detected_by_agents: list[AgentName] = Field(default_factory=list)
    duplicate_count: int = Field(default=1, ge=1)
    is_inline_valid: bool = False
    filter_rationale: str | None = None

    @classmethod
    def from_candidate(cls, candidate: CandidateFinding, agent: AgentName) -> ReviewFinding:
        data = candidate.model_dump()
        return cls(
            **data,
            source_agent=agent,
            detected_by_agents=[agent],
            duplicate_count=1,
        )


class DeduplicationGroup(BaseModel):
    """Audit record for findings merged during deterministic deduplication."""

    canonical_id: str
    merged_ids: list[str] = Field(default_factory=list)
    reason: str
    reasons: dict[str, str] = Field(default_factory=dict)  # merged id -> rule
    path: str
    line: int


class FilterDecisionType(StrEnum):
    KEEP = "keep"
    DROP = "drop"
    MERGE = "merge"


class FilterDecision(BaseModel):
    """Decision made by the Filter Agent for a candidate finding."""

    finding_id: str
    decision: FilterDecisionType
    rationale: str
    merge_into_id: str | None = Field(
        default=None,
        description="Required when decision='merge': the finding_id this duplicate merges into.",
    )
    adjusted_severity: Severity | None = None
    adjusted_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    refined_comment: str | None = None
    refined_suggested_fix: SuggestedFix | None = None


class FindingDecision(BaseModel):
    """Audit record of the final outcome for one deduplicated finding."""

    finding_id: str
    agent: AgentName
    path: str
    line: int
    severity: Severity
    confidence: float
    title: str
    outcome: Literal["keep", "merge", "drop"]
    rule: str
    merged_into: str | None = None
    reason: str | None = None


class FilterReport(BaseModel):
    """Structured output returned by the final Filter & Critic Agent."""

    overall_summary: str
    decisions: list[FilterDecision] = Field(default_factory=list)
