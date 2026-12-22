"""Context enrichment models (Semgrep, Tree-sitter, Universal Ctags, NetworkX)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SemgrepFinding(BaseModel):
    """Normalized Semgrep static analysis hit."""

    rule_id: str
    path: str
    start_line: int
    end_line: int
    severity: str = "WARNING"
    message: str
    snippet: str = ""
    suggested_fix: str | None = None
    category: str | None = None
    cwe: list[str] = Field(default_factory=list)
    owasp: list[str] = Field(default_factory=list)
    confidence: str | None = None
    references: list[str] = Field(default_factory=list)


class ASTSymbol(BaseModel):
    """A code symbol extracted via Tree-sitter."""

    id: str = Field(description="Unique ID formatted as path::qualified_name")
    path: str
    name: str
    qualified_name: str
    kind: str = Field(description="function, method, class, interface, struct, etc.")
    language: str
    start_line: int
    end_line: int
    signature: str = ""
    calls: list[str] = Field(default_factory=list)
    complexity_score: int = Field(default=1, ge=1)
    max_loop_depth: int = Field(default=0, ge=0)
    has_await_in_loop: bool = False
    is_async: bool = False
    docstring: str | None = None


class FileASTInfo(BaseModel):
    """Tree-sitter analysis result for a single file."""

    path: str
    language: str
    symbols: list[ASTSymbol] = Field(default_factory=list)
    imports: list[str] = Field(default_factory=list)
    parse_errors: int = 0


class CTagEntry(BaseModel):
    """A symbol record extracted from Universal Ctags JSON output."""

    name: str
    path: str
    line: int
    kind: str
    scope: str | None = None
    scope_kind: str | None = None
    signature: str | None = None
    language: str | None = None
    pattern: str | None = None


class ImpactedSymbol(BaseModel):
    """A symbol connected to modified code in the NetworkX code graph."""

    symbol_id: str
    path: str
    name: str
    kind: str
    line: int
    relationship: str = Field(description="caller, callee, enclosing, or importer")
    hops: int = 1
    centrality: float = 0.0


class GraphStats(BaseModel):
    """Summary statistics for the NetworkX repository code graph."""

    node_count: int = 0
    edge_count: int = 0
    file_nodes: int = 0
    symbol_nodes: int = 0
    import_edges: int = 0
    call_edges: int = 0
    define_edges: int = 0
    circular_dependencies: list[list[str]] = Field(default_factory=list)
    top_hubs: list[tuple[str, float]] = Field(default_factory=list)


class CodeGraphSummary(BaseModel):
    """High-level graph insights attached to the review context."""

    stats: GraphStats = Field(default_factory=GraphStats)
    modified_symbols: list[str] = Field(default_factory=list)
    impacted_callers: list[ImpactedSymbol] = Field(default_factory=list)
    impacted_callees: list[ImpactedSymbol] = Field(default_factory=list)
    file_coupling: dict[str, dict[str, int]] = Field(
        default_factory=dict,
        description="Mapping of file path -> {'fan_in': int, 'fan_out': int}",
    )
    high_risk_hotspots: list[str] = Field(default_factory=list)


class ReviewContext(BaseModel):
    """Complete context assembled from diff + Semgrep + Tree-sitter + Ctags + NetworkX."""

    semgrep_findings: list[SemgrepFinding] = Field(default_factory=list)
    ast_by_file: dict[str, FileASTInfo] = Field(default_factory=dict)
    ctags: list[CTagEntry] = Field(default_factory=list)
    graph_summary: CodeGraphSummary = Field(default_factory=CodeGraphSummary)
    enclosing_symbols_by_file: dict[str, list[ASTSymbol]] = Field(default_factory=dict)
    tool_status: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class AgentContextSlice(BaseModel):
    """Focused, token-budgeted context prepared for a specific specialist agent."""

    agent_name: str
    pr_title: str
    pr_description: str
    diff_markdown: str
    semgrep_summary: str
    ast_summary: str
    ctags_summary: str
    graph_summary: str
    extra_notes: str = ""
    estimated_chars: int = 0
