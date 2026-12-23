"""Record and log what happened to every finding.

INFO lines carry only ids, agents, locations, severities and rule names. Titles,
evidence and reasons can quote code, so they are logged at DEBUG only.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from ai_code_review.config import FilterConfig
from ai_code_review.models.findings import (
    DeduplicationGroup,
    FilterDecisionType,
    FindingDecision,
    ReviewFinding,
)

logger = logging.getLogger("ai_code_review.decisions")


@dataclass
class FilterTrace:
    """What the Filter Agent did with one candidate, before global thresholds."""

    finding: ReviewFinding
    decision: FilterDecisionType | None = None
    merged_into: str | None = None


def build_filter_decisions(
    candidates: list[ReviewFinding],
    traces: dict[str, FilterTrace],
    final_findings: list[ReviewFinding],
    config: FilterConfig,
) -> list[FindingDecision]:
    final = {f.id: f for f in final_findings}
    decisions: list[FindingDecision] = []
    for candidate in candidates:
        trace = traces.get(candidate.id) or FilterTrace(candidate)
        finding = final.get(candidate.id, trace.finding)
        by_agent = "filter_agent" if trace.decision is not None else "thresholds"
        if candidate.id in final:
            outcome, rule = "keep", by_agent
        elif trace.merged_into:
            outcome, rule = "merge", "filter_agent"
        elif trace.decision == FilterDecisionType.DROP:
            outcome, rule = "drop", "filter_agent"
        elif finding.severity.rank < config.min_severity.rank:
            outcome, rule = "drop", "below_min_severity"
        elif finding.confidence < config.min_confidence:
            outcome, rule = "drop", "below_min_confidence"
        else:
            outcome, rule = "drop", "over_max_final_findings"
        decisions.append(
            FindingDecision(
                finding_id=finding.id,
                agent=finding.source_agent,
                path=finding.path,
                line=finding.line,
                severity=finding.severity,
                confidence=finding.confidence,
                title=finding.title,
                outcome=outcome,
                rule=rule,
                merged_into=trace.merged_into if outcome == "merge" else None,
                reason=finding.filter_rationale,
            )
        )
    return decisions


def _clean(text: str) -> str:
    # One line per entry: model text must not be able to start a CI workflow command
    return " ".join(text.split())


def _emit(line: str) -> None:
    logger.info("%s", _clean(line))


def _detail(label: str, text: str | None) -> None:
    if text:
        logger.debug("    %s: %s", label, _clean(text))


def log_decisions(
    raw_findings: list[ReviewFinding],
    dedup_groups: list[DeduplicationGroup],
    decisions: list[FindingDecision],
) -> None:
    for f in raw_findings:
        _emit(
            f"[found] {f.id} {f.source_agent.value} {f.path}:{f.line} "
            f"severity={f.severity.value} confidence={f.confidence:.2f}"
        )
        _detail("title", f.title)
        _detail("evidence", f.evidence)
    for group in dedup_groups:
        for merged_id, reason in group.reasons.items():
            _emit(f"[dedup] {merged_id} merged into {group.canonical_id} rule={reason}")
    for d in decisions:
        target = f" into {d.merged_into}" if d.merged_into else ""
        _emit(
            f"[filter] {d.finding_id} {d.outcome}{target} {d.path}:{d.line} "
            f"severity={d.severity.value} rule={d.rule}"
        )
        _detail("title", d.title)
        _detail("reason", d.reason)
