"""Tests for deterministic deduplication and FilterAgent logic."""

from ai_code_review.config import DedupeConfig
from ai_code_review.models.findings import (
    AgentName,
    Category,
    ReviewFinding,
    Severity,
    SuggestedFix,
)
from ai_code_review.pipeline.dedup import deduplicate_findings


def test_dedup_merges_multi_agent_overlap_and_boosts_confidence() -> None:
    f1 = ReviewFinding(
        path="app/db.py",
        line=42,
        severity=Severity.HIGH,
        category=Category.SECURITY,
        title="SQL injection via string concatenation",
        comment="User input is interpolated directly into the SQL query string.",
        confidence=0.80,
        source_agent=AgentName.SECURITY,
        detected_by_agents=[AgentName.SECURITY],
        semgrep_rule_ids=["python.sqli"],
        suggested_fix=SuggestedFix(
            description="Use parameterized query",
            replacement_code="cursor.execute('SELECT * FROM users WHERE id = %s', (user_id,))",
        ),
    )
    f2 = ReviewFinding(
        path="app/db.py",
        line=43,
        severity=Severity.MEDIUM,
        category=Category.LOGIC,
        title="Unsafe SQL query construction",
        comment="String formatting breaks on quotes and allows SQL injection.",
        confidence=0.75,
        source_agent=AgentName.LOGIC,
        detected_by_agents=[AgentName.LOGIC],
        semgrep_rule_ids=["python.sqli"],
    )
    f3 = ReviewFinding(
        path="app/utils.py",
        line=10,
        severity=Severity.LOW,
        category=Category.PERFORMANCE,
        title="Repeated list lookup inside loop",
        comment="Convert list to set before iterating.",
        confidence=0.70,
        source_agent=AgentName.PERFORMANCE,
        detected_by_agents=[AgentName.PERFORMANCE],
    )

    deduped, groups = deduplicate_findings([f1, f2, f3], DedupeConfig())
    assert len(deduped) == 2
    assert len(groups) == 1
    merged = next(f for f in deduped if f.path == "app/db.py")
    assert set(merged.detected_by_agents) == {AgentName.SECURITY, AgentName.LOGIC}
    assert merged.duplicate_count == 2
    assert merged.confidence > 0.80
    assert merged.suggested_fix is not None
