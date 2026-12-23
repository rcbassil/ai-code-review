"""Final Filter & Critic Agent that eliminates false positives, merges semantic duplicates, and refines fixes."""

from __future__ import annotations

import time

from ai_code_review.agents.base import StructuredLLMClient
from ai_code_review.config import FilterConfig
from ai_code_review.metrics import aggregate_agent_metric
from ai_code_review.models.context import ReviewContext
from ai_code_review.models.diff import PullRequestDiff
from ai_code_review.models.findings import (
    AgentName,
    FilterDecisionType,
    FilterReport,
    ReviewFinding,
)
from ai_code_review.models.metrics import AgentMetric, LLMCallMetric
from ai_code_review.pipeline.decision_log import FilterTrace

FILTER_SYSTEM_PROMPT = """
You are the **Final Filter & Critic Agent** in a multi-agent AI code review system.
Four specialist agents (Logic, Performance, Security, Architectural) have already reviewed the PR in parallel, and deterministic deduplication has run.

Your job is to act as a calm, skeptical staff engineer reviewing their candidate findings BEFORE they are posted to GitHub:
1. **Drop false positives & noise** (`decision: "drop"`):
   - Unverifiable speculation or hypothetical issues without evidence in the diff
   - Pure style/nitpick comments that don't justify interrupting the author
   - Issues in unchanged code that the PR did not introduce or worsen
   - Findings whose cited line/code doesn't match the actual diff hunk
2. **Merge semantic duplicates** (`decision: "merge"`):
   - If two findings describe the same root issue using different wording or adjacent lines, keep the stronger one and merge the other with `merge_into_id` set to the kept finding's `id`.
3. **Keep and sharpen high-signal findings** (`decision: "keep"`):
   - Adjust severity or confidence if overstated/understated.
   - Leave `refined_comment` and `refined_suggested_fix` as `null` unless the original genuinely needs tightening or bug-fixing (do NOT copy unchanged text verbatim — this saves tokens and prevents truncation).
4. Provide a decision entry for EVERY candidate `finding_id` listed in the prompt. Keep each `rationale` to 1 short sentence.
5. Keep `overall_summary` concise (2-4 sentences) summarizing the PR's real risk profile.
""".strip()


def _format_candidates(findings: list[ReviewFinding]) -> str:
    blocks: list[str] = []
    for f in findings:
        agents = ", ".join(a.value for a in f.detected_by_agents)
        fix_str = (
            f"SuggestedFix: {f.suggested_fix.description} | code={f.suggested_fix.replacement_code!r}"
            if f.suggested_fix
            else "SuggestedFix: none"
        )
        blocks.append(
            f"- [id={f.id}] `{f.path}:{f.line}` (side={f.side}, severity={f.severity.value}, "
            f"category={f.category.value}, conf={f.confidence:.2f}, agents=[{agents}])\n"
            f"  Title: {f.title}\n"
            f"  Comment: {f.comment}\n"
            f"  Evidence: {f.evidence or 'none'}\n"
            f"  {fix_str}"
        )
    return "\n".join(blocks)


def _format_relevant_diff(pr_diff: PullRequestDiff, findings: list[ReviewFinding]) -> str:
    paths = {f.path.lstrip("./") for f in findings}
    parts: list[str] = []
    for cf in pr_diff.files:
        if cf.path.lstrip("./") in paths:
            parts.append(
                f"### `{cf.path}`\n```diff\n{cf.render_patch(include_line_numbers=True)}\n```"
            )
    return "\n\n".join(parts)


class FilterAgent:
    """Critiques, deduplicates semantically, and filters candidate findings."""

    agent_name = AgentName.FILTER

    def __init__(
        self,
        llm_client: StructuredLLMClient,
        model: str,
        config: FilterConfig,
    ) -> None:
        self.llm_client = llm_client
        self.model = model
        self.config = config

    async def filter_findings(
        self,
        pr_diff: PullRequestDiff,
        context: ReviewContext,
        candidates: list[ReviewFinding],
        traces: dict[str, FilterTrace] | None = None,
    ) -> tuple[list[ReviewFinding], int, int, AgentMetric, list[LLMCallMetric], str]:
        """Run AI filtering plus hard config thresholds.

        Returns (kept_findings, dropped_count, merged_count, metric, calls, summary).
        """
        start = time.perf_counter()
        if not candidates:
            metric = aggregate_agent_metric(
                agent_name=self.agent_name.value,
                model=self.model,
                calls=[],
                wall_latency_ms=0.0,
                findings_produced=0,
            )
            return [], 0, 0, metric, [], "No candidate findings required filtering."

        if not self.config.enabled:
            kept = self.apply_thresholds(candidates)
            dropped = len(candidates) - len(kept)
            metric = aggregate_agent_metric(
                agent_name=self.agent_name.value,
                model=self.model,
                calls=[],
                wall_latency_ms=(time.perf_counter() - start) * 1000.0,
                findings_produced=len(kept),
            )
            return kept, dropped, 0, metric, [], "Filter agent disabled; applied thresholds only."

        sg_hint = (
            f"Semgrep hits on PR: {len(context.semgrep_findings)}; "
            f"Graph cycles: {len(context.graph_summary.stats.circular_dependencies)}; "
            f"Impacted callers: {len(context.graph_summary.impacted_callers)}."
        )
        user_prompt = (
            f"## PR: {pr_diff.title}\n{sg_hint}\n\n"
            f"## Candidate Findings ({len(candidates)})\n{_format_candidates(candidates)}\n\n"
            f"## Relevant Diff Hunks\n{_format_relevant_diff(pr_diff, candidates)}\n\n"
            "Evaluate every candidate finding ID above and return the structured FilterReport."
        )

        try:
            report, calls = await self.llm_client.structured_completion(
                agent_name=self.agent_name.value,
                model=self.model,
                system_prompt=FILTER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                response_model=FilterReport,
            )
            assert isinstance(report, FilterReport)
        except Exception as exc:
            # Fail open with deterministic thresholds so a filter error never wipes valid findings
            failed_calls: list[LLMCallMetric] = getattr(exc, "calls", [])
            kept = self.apply_thresholds(candidates)
            dropped = len(candidates) - len(kept)
            wall_ms = (time.perf_counter() - start) * 1000.0
            metric = aggregate_agent_metric(
                agent_name=self.agent_name.value,
                model=self.model,
                calls=failed_calls,
                wall_latency_ms=wall_ms,
                findings_produced=len(kept),
                context_chars=len(user_prompt),
                error=str(exc),
            )
            return (
                kept,
                dropped,
                0,
                metric,
                failed_calls,
                f"Filter agent failed ({exc}); fell back to threshold filtering.",
            )

        by_id: dict[str, ReviewFinding] = {f.id: f.model_copy(deep=True) for f in candidates}
        dropped_ids: set[str] = set()
        merged_count = 0

        for dec in report.decisions:
            target = by_id.get(dec.finding_id)
            if target is None:
                continue
            target.filter_rationale = dec.rationale

            if dec.decision == FilterDecisionType.DROP:
                dropped_ids.add(dec.finding_id)
            elif dec.decision == FilterDecisionType.MERGE:
                canonical = by_id.get(dec.merge_into_id or "")
                if (
                    canonical is not None
                    and canonical.id != target.id
                    and canonical.id not in dropped_ids
                ):
                    for agent in target.detected_by_agents:
                        if agent not in canonical.detected_by_agents:
                            canonical.detected_by_agents.append(agent)
                    canonical.duplicate_count += target.duplicate_count
                    if target.severity.rank > canonical.severity.rank:
                        canonical.severity = target.severity
                    canonical.confidence = min(
                        max(canonical.confidence, target.confidence) + 0.05, 1.0
                    )
                    dropped_ids.add(target.id)
                    merged_count += 1
                else:
                    # Keep if merge target is invalid/missing
                    pass
            else:
                if dec.adjusted_severity is not None:
                    target.severity = dec.adjusted_severity
                if dec.adjusted_confidence is not None:
                    target.confidence = dec.adjusted_confidence
                if dec.refined_comment:
                    target.comment = dec.refined_comment
                if dec.refined_suggested_fix is not None:
                    target.suggested_fix = dec.refined_suggested_fix

        if traces is not None:
            for fid, finding in by_id.items():
                traces[fid] = FilterTrace(finding)
            for dec in report.decisions:
                if (trace := traces.get(dec.finding_id)) is None:
                    continue
                trace.decision = dec.decision
                merged = dec.decision == FilterDecisionType.MERGE and dec.finding_id in dropped_ids
                trace.merged_into = dec.merge_into_id if merged else None

        survivors = [f for fid, f in by_id.items() if fid not in dropped_ids]
        final_findings = self.apply_thresholds(survivors)
        dropped_total = (len(dropped_ids) - merged_count) + (len(survivors) - len(final_findings))

        wall_ms = (time.perf_counter() - start) * 1000.0
        metric = aggregate_agent_metric(
            agent_name=self.agent_name.value,
            model=self.model,
            calls=calls,
            wall_latency_ms=wall_ms,
            findings_produced=len(final_findings),
            context_chars=len(user_prompt),
        )
        return (
            final_findings,
            max(dropped_total, 0),
            merged_count,
            metric,
            calls,
            report.overall_summary,
        )

    def apply_thresholds(self, findings: list[ReviewFinding]) -> list[ReviewFinding]:
        min_rank = self.config.min_severity.rank
        filtered = [
            f
            for f in findings
            if f.severity.rank >= min_rank and f.confidence >= self.config.min_confidence
        ]
        filtered.sort(
            key=lambda f: (
                f.severity.rank,
                len(f.detected_by_agents),
                f.confidence,
            ),
            reverse=True,
        )
        return filtered[: self.config.max_final_findings]
