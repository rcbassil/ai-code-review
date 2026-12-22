"""Metrics models for LLM calls, agents, context pipeline, and findings funnel."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field


class LLMCallMetric(BaseModel):
    """Telemetry recorded for a single LiteLLM invocation."""

    call_id: str
    agent_name: str
    model: str
    provider: str = "unknown"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    retries: int = 0
    repair_attempts: int = 0
    success: bool = True
    error: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AgentMetric(BaseModel):
    """Aggregated telemetry for one specialist or filter agent."""

    agent_name: str
    model: str
    status: str = "completed"
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0
    retries: int = 0
    repair_attempts: int = 0
    findings_produced: int = 0
    error: str | None = None
    context_chars: int = 0


class ContextMetric(BaseModel):
    """Telemetry describing the static analysis & graph context build phase."""

    build_latency_ms: float = 0.0
    semgrep_latency_ms: float = 0.0
    tree_sitter_latency_ms: float = 0.0
    ctags_latency_ms: float = 0.0
    graph_latency_ms: float = 0.0
    files_changed: int = 0
    hunks_count: int = 0
    lines_added: int = 0
    lines_deleted: int = 0
    semgrep_available: bool = False
    semgrep_findings: int = 0
    tree_sitter_files_parsed: int = 0
    tree_sitter_changed_files: int = 0
    tree_sitter_neighbor_files: int = 0
    tree_sitter_symbols: int = 0
    ctags_available: bool = False
    ctags_entries: int = 0
    graph_nodes: int = 0
    graph_edges: int = 0
    graph_cycles: int = 0
    impacted_callers: int = 0
    impacted_callees: int = 0
    context_speedup_ratio: float = 1.0
    warnings: list[str] = Field(default_factory=list)


class PipelineFunnelMetric(BaseModel):
    """Counts showing how findings narrow through dedup and AI filtering."""

    raw_findings: int = 0
    after_deterministic_dedup: int = 0
    deterministic_merged_count: int = 0
    after_filter_agent: int = 0
    filter_dropped_count: int = 0
    filter_merged_count: int = 0
    inline_comments_posted: int = 0
    out_of_diff_findings: int = 0
    multi_agent_consensus_findings: int = 0
    avg_confidence: float = 0.0
    by_severity: dict[str, int] = Field(default_factory=dict)
    by_category: dict[str, int] = Field(default_factory=dict)


class ReviewMetrics(BaseModel):
    """Top-level metrics bundle for a full review run."""

    run_id: str
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None
    total_wall_ms: float = 0.0
    parallel_agents_wall_ms: float = 0.0
    dedup_ms: float = 0.0
    filter_ms: float = 0.0
    github_post_ms: float = 0.0
    parallel_speedup_ratio: float = 1.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cached_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_calls: int = 0
    total_retries: int = 0
    total_errors: int = 0
    context: ContextMetric = Field(default_factory=ContextMetric)
    agents: list[AgentMetric] = Field(default_factory=list)
    llm_calls: list[LLMCallMetric] = Field(default_factory=list)
    funnel: PipelineFunnelMetric = Field(default_factory=PipelineFunnelMetric)
