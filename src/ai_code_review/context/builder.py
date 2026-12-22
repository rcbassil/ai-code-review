"""Context orchestrator producing ReviewContext and tailored per-agent slices."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ai_code_review.config import ContextConfig
from ai_code_review.context.batcher import format_file_diff, split_diff
from ai_code_review.context.ctags_runner import run_ctags
from ai_code_review.context.graph_builder import build_code_graph
from ai_code_review.context.neighbor_discovery import discover_neighbor_files
from ai_code_review.context.semgrep_runner import run_semgrep
from ai_code_review.context.tree_sitter_analyzer import analyze_files_with_tree_sitter
from ai_code_review.models.context import AgentContextSlice, ReviewContext, SemgrepFinding
from ai_code_review.models.diff import PullRequestDiff
from ai_code_review.models.findings import AgentName
from ai_code_review.models.metrics import ContextMetric

SECURITY_KEYWORDS = (
    "security",
    "inject",
    "sqli",
    "xss",
    "ssrf",
    "auth",
    "secret",
    "crypto",
    "path-traversal",
    "deserial",
    "command",
    "rce",
    "csrf",
    "eval",
    "exec",
)
PERF_KEYWORDS = ("perf", "performance", "complexity", "loop", "n+1", "regex", "redos", "alloc")


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 30] + "\n... [truncated to budget]"


def _format_diff(pr_diff: PullRequestDiff, max_chars: int) -> str:
    return _truncate("\n\n".join(format_file_diff(cf) for cf in pr_diff.files), max_chars)


def _format_semgrep(findings: list[SemgrepFinding], filter_mode: str) -> str:
    if not findings:
        return "No Semgrep findings reported on changed files."
    selected = findings
    if filter_mode == "security":
        selected = [
            f
            for f in findings
            if f.cwe
            or f.owasp
            or any(k in (f.rule_id + " " + f.message).lower() for k in SECURITY_KEYWORDS)
        ] or findings[:10]
    elif filter_mode == "performance":
        selected = [
            f
            for f in findings
            if any(k in (f.rule_id + " " + f.message).lower() for k in PERF_KEYWORDS)
        ]
        if not selected:
            return "No performance-specific Semgrep findings."
    lines: list[str] = []
    for f in selected[:25]:
        meta = []
        if f.cwe:
            meta.append(f"CWE: {', '.join(f.cwe)}")
        if f.owasp:
            meta.append(f"OWASP: {', '.join(f.owasp)}")
        meta_str = f" [{'; '.join(meta)}]" if meta else ""
        lines.append(
            f"- [{f.severity}] `{f.path}:{f.start_line}-{f.end_line}` `{f.rule_id}`{meta_str}: "
            f"{f.message}"
        )
    return "\n".join(lines)


def _format_ast(context: ReviewContext, agent: AgentName) -> str:
    lines: list[str] = []
    for path, symbols in context.enclosing_symbols_by_file.items():
        lines.append(f"#### `{path}` (touched symbols)")
        for sym in symbols[:20]:
            flags: list[str] = []
            if sym.is_async:
                flags.append("async")
            if sym.complexity_score >= 6:
                flags.append(f"complexity={sym.complexity_score}")
            if sym.max_loop_depth >= 1:
                flags.append(f"max_loop_depth={sym.max_loop_depth}")
            if sym.has_await_in_loop:
                flags.append("AWAIT_IN_LOOP")
            flag_str = f" ({', '.join(flags)})" if flags else ""
            lines.append(
                f"- {sym.kind} `{sym.qualified_name}` L{sym.start_line}-{sym.end_line}{flag_str}"
            )
            if agent in (AgentName.LOGIC, AgentName.SECURITY) and sym.calls:
                lines.append(f"  - calls: {', '.join(sym.calls[:12])}")
            if agent == AgentName.PERFORMANCE and (sym.max_loop_depth or sym.has_await_in_loop):
                lines.append(
                    f"  - perf cue: loop_depth={sym.max_loop_depth}, calls={sym.calls[:10]}"
                )
    if agent == AgentName.ARCHITECTURAL:
        for path, ast_info in context.ast_by_file.items():
            if ast_info.imports:
                lines.append(f"#### `{path}` imports ({len(ast_info.imports)})")
                for imp in ast_info.imports[:15]:
                    lines.append(f"  - `{imp}`")
    return "\n".join(lines) if lines else "No Tree-sitter symbols overlapping diff hunks."


def _format_ctags(context: ReviewContext, changed_paths: set[str], agent: AgentName) -> str:
    if not context.ctags:
        return "Universal Ctags index unavailable (skipped or not installed)."
    # Prioritize symbols in changed files or cross-file architectural overview
    relevant = [t for t in context.ctags if t.path in changed_paths]
    if agent == AgentName.ARCHITECTURAL:
        others = [t for t in context.ctags if t.path not in changed_paths][:40]
        relevant = relevant[:40] + others
    else:
        relevant = relevant[:35]
    if not relevant:
        return f"Universal Ctags indexed {len(context.ctags)} repo symbols (none in changed files)."
    lines = [f"Repo-wide Ctags indexed: {len(context.ctags)} symbols. Relevant entries:"]
    for t in relevant:
        scope = f" (in {t.scope})" if t.scope else ""
        lines.append(f"- `{t.path}:{t.line}` {t.kind} `{t.name}`{scope}")
    return "\n".join(lines)


def _format_graph(context: ReviewContext, agent: AgentName) -> str:
    gs = context.graph_summary
    st = gs.stats
    lines = [
        f"Graph: {st.node_count} nodes ({st.file_nodes} files, {st.symbol_nodes} symbols), "
        f"{st.edge_count} edges ({st.import_edges} imports, {st.call_edges} calls)."
    ]
    if gs.impacted_callers:
        lines.append("Impacted callers (reverse call-graph blast radius):")
        for imp in gs.impacted_callers[:12]:
            lines.append(
                f"- `{imp.symbol_id}` ({imp.path}:{imp.line}, hops={imp.hops}, "
                f"centrality={imp.centrality:.4f})"
            )
    if gs.impacted_callees and agent in (
        AgentName.LOGIC,
        AgentName.PERFORMANCE,
        AgentName.SECURITY,
    ):
        lines.append("Direct/transitive callees:")
        for imp in gs.impacted_callees[:12]:
            lines.append(f"- `{imp.symbol_id}` ({imp.path}:{imp.line}, hops={imp.hops})")
    if gs.high_risk_hotspots and agent in (
        AgentName.PERFORMANCE,
        AgentName.LOGIC,
        AgentName.ARCHITECTURAL,
    ):
        lines.append("High-risk graph/complexity hotspots:")
        for h in gs.high_risk_hotspots[:10]:
            lines.append(f"- {h}")
    if agent == AgentName.ARCHITECTURAL:
        if st.circular_dependencies:
            lines.append("Circular file dependencies detected:")
            for cyc in st.circular_dependencies[:8]:
                lines.append(f"- {' -> '.join(cyc)} -> {cyc[0]}")
        if gs.file_coupling:
            lines.append("Changed file coupling (fan-in / fan-out):")
            for path, metrics in gs.file_coupling.items():
                lines.append(
                    f"- `{path}`: fan_in={metrics['fan_in']}, fan_out={metrics['fan_out']}"
                )
        if st.top_hubs:
            lines.append("Top PageRank hub symbols:")
            for name, score in st.top_hubs[:8]:
                lines.append(f"- `{name}` ({score:.4f})")
    return "\n".join(lines)


class ContextBuilder:
    """Builds ReviewContext from Semgrep, Tree-sitter, Universal Ctags, and NetworkX."""

    def __init__(self, config: ContextConfig) -> None:
        self.config = config

    def build(
        self,
        repo_root: Path,
        pr_diff: PullRequestDiff,
    ) -> tuple[ReviewContext, ContextMetric]:
        total_start = time.perf_counter()
        target_paths = [
            f.path.lstrip("./") for f in pr_diff.files if f.status != "removed" and not f.is_binary
        ]

        warnings: list[str] = []
        tool_status: dict[str, str] = {}

        # 1-3. Run Semgrep, Tree-sitter (changed files), and Universal Ctags (in parallel if enabled)
        def _run_ts_with_neighbors() -> tuple[dict, float, str | None, int, int]:
            if not self.config.enable_tree_sitter:
                return {}, 0.0, None, 0, 0
            changed_ast, base_ms, base_warn = analyze_files_with_tree_sitter(
                repo_root, target_paths
            )
            changed_count = len(changed_ast)
            neighbor_count = 0
            extra_warn: list[str] = [base_warn] if base_warn else []

            if self.config.expand_neighbor_files and self.config.max_neighbor_files > 0:
                neighbors = discover_neighbor_files(
                    repo_root,
                    pr_diff,
                    changed_ast,
                    ignore_dirs=self.config.ignore_dirs,
                    max_neighbors=self.config.max_neighbor_files,
                )
                if neighbors:
                    neighbor_ast, n_ms, n_warn = analyze_files_with_tree_sitter(
                        repo_root, neighbors
                    )
                    base_ms += n_ms
                    neighbor_count = len(neighbor_ast)
                    changed_ast.update(neighbor_ast)
                    if n_warn:
                        extra_warn.append(n_warn)

            combined_warn = "; ".join(extra_warn) if extra_warn else None
            return changed_ast, base_ms, combined_warn, changed_count, neighbor_count

        if self.config.parallelize_analyzers:
            with ThreadPoolExecutor(max_workers=3) as pool:
                sg_fut = pool.submit(run_semgrep, repo_root, target_paths, self.config)
                ts_fut = pool.submit(_run_ts_with_neighbors)
                ct_fut = pool.submit(run_ctags, repo_root, self.config)
                semgrep_findings, semgrep_ok, semgrep_ms, semgrep_warn = sg_fut.result()
                ast_by_file, ts_ms, ts_warn, ts_changed_count, ts_neighbor_count = ts_fut.result()
                ctags_entries, ctags_ok, ctags_ms, ctags_warn = ct_fut.result()
        else:
            semgrep_findings, semgrep_ok, semgrep_ms, semgrep_warn = run_semgrep(
                repo_root, target_paths, self.config
            )
            ast_by_file, ts_ms, ts_warn, ts_changed_count, ts_neighbor_count = (
                _run_ts_with_neighbors()
            )
            ctags_entries, ctags_ok, ctags_ms, ctags_warn = run_ctags(repo_root, self.config)

        tool_status["semgrep"] = "ok" if semgrep_ok else "unavailable"
        if semgrep_warn:
            warnings.append(semgrep_warn)

        tool_status["tree_sitter"] = "ok" if self.config.enable_tree_sitter else "disabled"
        if ts_warn:
            warnings.append(ts_warn)

        tool_status["ctags"] = "ok" if ctags_ok else "unavailable"
        if ctags_warn:
            warnings.append(ctags_warn)

        # 4. NetworkX code graph
        if self.config.enable_graph:
            _, graph_summary, enclosing_by_file, graph_ms = build_code_graph(
                pr_diff,
                ast_by_file,
                ctags_entries,
                semgrep_findings,
                max_hops=self.config.graph_max_hops,
            )
            tool_status["networkx"] = "ok"
        else:
            from ai_code_review.models.context import CodeGraphSummary

            graph_summary, enclosing_by_file, graph_ms = CodeGraphSummary(), {}, 0.0
            tool_status["networkx"] = "disabled"

        context = ReviewContext(
            semgrep_findings=semgrep_findings,
            ast_by_file=ast_by_file,
            ctags=ctags_entries,
            graph_summary=graph_summary,
            enclosing_symbols_by_file=enclosing_by_file,
            tool_status=tool_status,
            warnings=warnings,
        )

        total_ms = (time.perf_counter() - total_start) * 1000.0
        analyzers_sum = semgrep_ms + ts_ms + ctags_ms + graph_ms
        context_speedup = round(analyzers_sum / total_ms, 2) if total_ms > 0 else 1.0
        ts_symbols = sum(len(info.symbols) for info in ast_by_file.values())
        metrics = ContextMetric(
            build_latency_ms=round(total_ms, 2),
            semgrep_latency_ms=round(semgrep_ms, 2),
            tree_sitter_latency_ms=round(ts_ms, 2),
            ctags_latency_ms=round(ctags_ms, 2),
            graph_latency_ms=round(graph_ms, 2),
            files_changed=len(pr_diff.files),
            hunks_count=sum(len(f.hunks) for f in pr_diff.files),
            lines_added=pr_diff.total_additions,
            lines_deleted=pr_diff.total_deletions,
            semgrep_available=semgrep_ok,
            semgrep_findings=len(semgrep_findings),
            tree_sitter_files_parsed=len(ast_by_file),
            tree_sitter_changed_files=ts_changed_count,
            tree_sitter_neighbor_files=ts_neighbor_count,
            tree_sitter_symbols=ts_symbols,
            ctags_available=ctags_ok,
            ctags_entries=len(ctags_entries),
            graph_nodes=graph_summary.stats.node_count,
            graph_edges=graph_summary.stats.edge_count,
            graph_cycles=len(graph_summary.stats.circular_dependencies),
            impacted_callers=len(graph_summary.impacted_callers),
            impacted_callees=len(graph_summary.impacted_callees),
            context_speedup_ratio=context_speedup,
            warnings=warnings,
        )
        return context, metrics

    @property
    def _diff_budget(self) -> int:
        return int(self.config.max_context_chars_per_agent * 0.55)

    def split_into_batches(
        self, pr_diff: PullRequestDiff
    ) -> tuple[list[PullRequestDiff], list[str]]:
        """Split the diff so that no agent prompt silently drops part of it."""
        return split_diff(pr_diff, self._diff_budget)

    def slice_for_agent(
        self,
        agent: AgentName,
        pr_diff: PullRequestDiff,
        context: ReviewContext,
    ) -> AgentContextSlice:
        """Build a focused, token-budgeted context slice tailored to one specialist agent."""
        budget = self.config.max_context_chars_per_agent
        changed_paths = {f.path.lstrip("./") for f in pr_diff.files}

        diff_md = _format_diff(pr_diff, self._diff_budget)
        sg_mode = (
            "security"
            if agent == AgentName.SECURITY
            else "performance"
            if agent == AgentName.PERFORMANCE
            else "all"
        )
        sg_md = _truncate(_format_semgrep(context.semgrep_findings, sg_mode), int(budget * 0.15))
        ast_md = _truncate(_format_ast(context, agent), int(budget * 0.15))
        ctags_md = _truncate(_format_ctags(context, changed_paths, agent), int(budget * 0.08))
        graph_md = _truncate(_format_graph(context, agent), int(budget * 0.12))

        total_chars = len(diff_md) + len(sg_md) + len(ast_md) + len(ctags_md) + len(graph_md)
        return AgentContextSlice(
            agent_name=agent.value,
            pr_title=pr_diff.title,
            pr_description=pr_diff.description[:1500],
            diff_markdown=diff_md,
            semgrep_summary=sg_md,
            ast_summary=ast_md,
            ctags_summary=ctags_md,
            graph_summary=graph_md,
            estimated_chars=total_chars,
        )
