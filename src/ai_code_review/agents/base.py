"""Base specialist agent implementation and shared prompt formatting."""

from __future__ import annotations

import time
from typing import Protocol

from pydantic import BaseModel

from ai_code_review.metrics import aggregate_agent_metric
from ai_code_review.models.context import AgentContextSlice
from ai_code_review.models.findings import AgentName, AgentReviewOutput, ReviewFinding
from ai_code_review.models.metrics import AgentMetric, LLMCallMetric


class StructuredLLMClient(Protocol):
    async def structured_completion(
        self,
        *,
        agent_name: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
    ) -> tuple[BaseModel, list[LLMCallMetric]]: ...


COMMON_REVIEW_RULES = """
Review Guidelines:
1. Only report REAL, actionable issues introduced or directly affected by this PR's diff.
2. Anchor every finding to the exact repository-relative `path` and `line` number shown in the diff (the numeric prefix before `+`, `-`, or ` `).
3. Prefer `side: "RIGHT"` for added/modified/context lines; use `side: "LEFT"` only for removed lines.
4. Provide concrete evidence from the diff, Semgrep hits, Tree-sitter AST, Ctags, or NetworkX call graph.
5. When a safe, minimal replacement for the target line(s) exists, populate `suggested_fix.replacement_code` with exact replacement code WITHOUT markdown fences and matching indentation. Leave `replacement_code` null if the fix requires broader refactoring across multiple files.
6. Skip trivial formatting/style nitpicks unless they cause real bugs, performance regressions, security risks, or architectural decay.
7. Be honest with `confidence` (0.0 to 1.0). Never fabricate findings — returning an empty `findings` list is ideal for clean code.
""".strip()


def format_agent_user_prompt(context_slice: AgentContextSlice) -> str:
    """Render a focused markdown prompt combining diff + Semgrep + Tree-sitter + Ctags + NetworkX."""
    sections = [
        f"## Pull Request: {context_slice.pr_title}",
    ]
    if context_slice.pr_description:
        sections.append(f"### Description\n{context_slice.pr_description}")
    sections.extend(
        [
            f"## Diff (with line numbers)\n{context_slice.diff_markdown}",
            f"## Semgrep Static Analysis\n{context_slice.semgrep_summary}",
            f"## Tree-sitter AST Context\n{context_slice.ast_summary}",
            f"## Universal Ctags Index\n{context_slice.ctags_summary}",
            f"## NetworkX Code Graph & Blast Radius\n{context_slice.graph_summary}",
        ]
    )
    if context_slice.extra_notes:
        sections.append(f"## Additional Notes\n{context_slice.extra_notes}")
    return "\n\n".join(sections)


class SpecialistAgent:
    """Base class for the four parallel domain-specialist code review agents."""

    agent_name: AgentName
    role_prompt: str

    def __init__(self, llm_client: StructuredLLMClient, model: str) -> None:
        self.llm_client = llm_client
        self.model = model

    @property
    def system_prompt(self) -> str:
        return f"{self.role_prompt.strip()}\n\n{COMMON_REVIEW_RULES}"

    async def review(
        self, context_slice: AgentContextSlice
    ) -> tuple[list[ReviewFinding], AgentMetric, list[LLMCallMetric], str]:
        start = time.perf_counter()
        user_prompt = format_agent_user_prompt(context_slice)
        try:
            output, calls = await self.llm_client.structured_completion(
                agent_name=self.agent_name.value,
                model=self.model,
                system_prompt=self.system_prompt,
                user_prompt=user_prompt,
                response_model=AgentReviewOutput,
            )
            assert isinstance(output, AgentReviewOutput)
            findings = [ReviewFinding.from_candidate(c, self.agent_name) for c in output.findings]
            wall_ms = (time.perf_counter() - start) * 1000.0
            metric = aggregate_agent_metric(
                agent_name=self.agent_name.value,
                model=self.model,
                calls=calls,
                wall_latency_ms=wall_ms,
                findings_produced=len(findings),
                context_chars=context_slice.estimated_chars,
            )
            return findings, metric, calls, output.summary
        except Exception as exc:
            failed_calls: list[LLMCallMetric] = getattr(exc, "calls", [])
            wall_ms = (time.perf_counter() - start) * 1000.0
            metric = aggregate_agent_metric(
                agent_name=self.agent_name.value,
                model=self.model,
                calls=failed_calls,
                wall_latency_ms=wall_ms,
                findings_produced=0,
                context_chars=context_slice.estimated_chars,
                error=str(exc),
            )
            return [], metric, failed_calls, f"{self.agent_name.value} failed: {exc}"
