"""Rich terminal and Markdown reporting helpers."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ai_code_review.pipeline.orchestrator import ReviewResult


def print_review_report(result: ReviewResult, console: Console | None = None) -> None:
    """Render a readable terminal summary with findings and metrics."""
    con = console or Console()
    m = result.metrics
    ctx = m.context

    con.print(
        Panel(
            f"[bold]{result.pr_title}[/bold]\n{result.summary}\n\n"
            f"Run ID: [cyan]{result.run_id}[/cyan] | "
            f"Wall: [green]{m.total_wall_ms / 1000:.2f}s[/green] "
            f"(speedup [green]{m.parallel_speedup_ratio:.2f}x[/green]) | "
            f"Tokens: [yellow]{m.total_tokens:,}[/yellow] | "
            f"Cost: [yellow]${m.total_cost_usd:.6f}[/yellow]",
            title="AI Code Review Summary",
        )
    )

    # Findings table
    ftable = Table(title=f"Final Findings ({len(result.final_findings)})")
    ftable.add_column("Severity", style="bold")
    ftable.add_column("Category")
    ftable.add_column("Location")
    ftable.add_column("Inline")
    ftable.add_column("Title")
    ftable.add_column("Agents")
    ftable.add_column("Conf")
    for f in result.final_findings:
        sev_style = {
            "critical": "red",
            "high": "orange3",
            "medium": "yellow",
            "low": "cyan",
            "info": "dim",
        }.get(f.severity.value, "white")
        ftable.add_row(
            f"[{sev_style}]{f.severity.value.upper()}[/{sev_style}]",
            f.category.value,
            f"{f.path}:{f.line}",
            "yes" if f.is_inline_valid else "summary",
            f.title,
            ", ".join(a.value.replace("_agent", "") for a in f.detected_by_agents),
            f"{f.confidence:.0%}",
        )
    con.print(ftable)

    # Agent metrics table
    atable = Table(title="Agent Metrics")
    atable.add_column("Agent")
    atable.add_column("Model")
    atable.add_column("Status")
    atable.add_column("Latency", justify="right")
    atable.add_column("Tokens (P/C/T)", justify="right")
    atable.add_column("Cost", justify="right")
    atable.add_column("Findings", justify="right")
    for a in m.agents:
        atable.add_row(
            a.agent_name,
            a.model,
            a.status,
            f"{a.latency_ms:.0f}ms",
            f"{a.prompt_tokens:,}/{a.completion_tokens:,}/{a.total_tokens:,}",
            f"${a.cost_usd:.6f}",
            str(a.findings_produced),
        )
    con.print(atable)

    # Context summary
    con.print(
        f"[bold]Context:[/bold] "
        f"semgrep={'ok' if ctx.semgrep_available else 'off'}({ctx.semgrep_findings}) | "
        f"tree-sitter={ctx.tree_sitter_files_parsed}f"
        f"({ctx.tree_sitter_changed_files}c+{ctx.tree_sitter_neighbor_files}n)"
        f"/{ctx.tree_sitter_symbols}sym | "
        f"ctags={'ok' if ctx.ctags_available else 'off'}({ctx.ctags_entries}) | "
        f"networkx={ctx.graph_nodes}n/{ctx.graph_edges}e/{ctx.graph_cycles}cyc "
        f"(ctx speedup {ctx.context_speedup_ratio:.2f}x)"
    )
    con.print(
        f"[bold]Funnel:[/bold] raw={m.funnel.raw_findings} -> "
        f"dedup={m.funnel.after_deterministic_dedup} -> "
        f"filtered={m.funnel.after_filter_agent} "
        f"(inline={m.funnel.inline_comments_posted}, summary={m.funnel.out_of_diff_findings})"
    )
    for w in ctx.warnings:
        con.print(f"[dim]Warning: {w}[/dim]")
    for a in m.agents:
        if a.error:
            con.print(f"[red]Agent error ({a.agent_name}):[/red] {a.error}")
