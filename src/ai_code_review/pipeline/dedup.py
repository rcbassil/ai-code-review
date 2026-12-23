"""Deterministic deduplication stage executed before the final Filter Agent."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from ai_code_review.config import DedupeConfig
from ai_code_review.models.findings import DeduplicationGroup, ReviewFinding

TOKEN_RE = re.compile(r"[a-z0-9_]+")
STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "when",
    "then",
    "line",
    "code",
    "should",
    "could",
    "would",
    "use",
    "using",
    "avoid",
    "may",
    "can",
    "will",
    "not",
    "are",
    "was",
    "were",
    "has",
    "have",
    "been",
}


def _normalize_tokens(text: str) -> set[str]:
    tokens = set(TOKEN_RE.findall(text.lower()))
    return {t for t in tokens if len(t) > 2 and t not in STOPWORDS}


def _text_similarity(a: ReviewFinding, b: ReviewFinding) -> float:
    title_a = a.title.lower().strip()
    title_b = b.title.lower().strip()
    seq_ratio = SequenceMatcher(None, title_a, title_b).ratio()

    tokens_a = _normalize_tokens(f"{a.title} {a.comment}")
    tokens_b = _normalize_tokens(f"{b.title} {b.comment}")
    if not tokens_a or not tokens_b:
        return seq_ratio
    jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
    return max(seq_ratio, jaccard)


def _merge_reason(a: ReviewFinding, b: ReviewFinding, config: DedupeConfig) -> str | None:
    if a.path != b.path or a.side != b.side:
        return None
    if abs(a.line - b.line) > config.line_tolerance:
        return None

    shared_rules = set(a.semgrep_rule_ids) & set(b.semgrep_rule_ids)
    if shared_rules:
        return f"shared_semgrep_rule({','.join(sorted(shared_rules))})"

    fix_a = (
        a.suggested_fix.replacement_code.strip()
        if a.suggested_fix and a.suggested_fix.replacement_code
        else ""
    )
    fix_b = (
        b.suggested_fix.replacement_code.strip()
        if b.suggested_fix and b.suggested_fix.replacement_code
        else ""
    )
    if fix_a and fix_a == fix_b:
        return "identical_suggested_fix"

    sim = _text_similarity(a, b)
    if sim >= config.similarity_threshold:
        return f"location_and_text_similarity({sim:.2f})"

    return None


def _pick_canonical_score(f: ReviewFinding) -> tuple[int, int, float, int]:
    has_fix = 1 if (f.suggested_fix and f.suggested_fix.replacement_code) else 0
    return (f.severity.rank, has_fix, f.confidence, len(f.evidence) + len(f.comment))


def _merge_into(canonical: ReviewFinding, dup: ReviewFinding) -> None:
    for agent in dup.detected_by_agents:
        if agent not in canonical.detected_by_agents:
            canonical.detected_by_agents.append(agent)
    canonical.duplicate_count += dup.duplicate_count
    if dup.severity.rank > canonical.severity.rank:
        canonical.severity = dup.severity
    # Small confidence boost when multiple independent agents flag the same issue
    if len(canonical.detected_by_agents) > 1:
        canonical.confidence = round(min(max(canonical.confidence, dup.confidence) + 0.08, 1.0), 3)
    else:
        canonical.confidence = max(canonical.confidence, dup.confidence)
    for rule_id in dup.semgrep_rule_ids:
        if rule_id not in canonical.semgrep_rule_ids:
            canonical.semgrep_rule_ids.append(rule_id)
    for tag in dup.tags:
        if tag not in canonical.tags:
            canonical.tags.append(tag)
    if (
        (canonical.suggested_fix is None or not canonical.suggested_fix.replacement_code)
        and dup.suggested_fix is not None
        and dup.suggested_fix.replacement_code
    ):
        canonical.suggested_fix = dup.suggested_fix
    if len(dup.evidence) > len(canonical.evidence):
        canonical.evidence = dup.evidence


def deduplicate_findings(
    findings: list[ReviewFinding],
    config: DedupeConfig,
) -> tuple[list[ReviewFinding], list[DeduplicationGroup]]:
    """Cluster and merge duplicate findings deterministically without spending LLM tokens."""
    if not config.enabled or len(findings) <= 1:
        return list(findings), []

    # Sort best candidates first so clusters anchor on highest-quality finding
    ordered = sorted(
        (f.model_copy(deep=True) for f in findings),
        key=_pick_canonical_score,
        reverse=True,
    )
    kept: list[ReviewFinding] = []
    groups: dict[str, DeduplicationGroup] = {}

    for candidate in ordered:
        matched_canonical: ReviewFinding | None = None
        matched_reason: str | None = None
        for existing in kept:
            reason = _merge_reason(existing, candidate, config)
            if reason is not None:
                matched_canonical = existing
                matched_reason = reason
                break

        if matched_canonical is not None and matched_reason is not None:
            _merge_into(matched_canonical, candidate)
            if matched_canonical.id not in groups:
                groups[matched_canonical.id] = DeduplicationGroup(
                    canonical_id=matched_canonical.id,
                    merged_ids=[],
                    reason=matched_reason,
                    path=matched_canonical.path,
                    line=matched_canonical.line,
                )
            groups[matched_canonical.id].merged_ids.append(candidate.id)
            groups[matched_canonical.id].reasons[candidate.id] = matched_reason
        else:
            kept.append(candidate)

    return kept, list(groups.values())
