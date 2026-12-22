"""NetworkX code graph builder combining AST symbols, Ctags, imports, calls, and Semgrep."""

from __future__ import annotations

import re
import time
from collections import defaultdict
from pathlib import Path

import networkx as nx

from ai_code_review.models.context import (
    ASTSymbol,
    CodeGraphSummary,
    CTagEntry,
    FileASTInfo,
    GraphStats,
    ImpactedSymbol,
    SemgrepFinding,
)
from ai_code_review.models.diff import PullRequestDiff

PY_IMPORT_RE = re.compile(
    r"^\s*(?:from\s+(?P<from_mod>[.\w]+)\s+import|import\s+(?P<imp_mod>[\w.]+))"
)
JS_IMPORT_RE = re.compile(r"""(?:from|require\()\s*['"](?P<mod>[^'"]+)['"]""")


def _resolve_import_target(
    importer_path: str,
    import_stmt: str,
    known_files: set[str],
) -> list[str]:
    """Best-effort resolution of an import statement to repository file paths."""
    resolved: list[str] = []
    importer_dir = Path(importer_path).parent

    # Python import
    py_match = PY_IMPORT_RE.match(import_stmt)
    if py_match:
        mod = py_match.group("from_mod") or py_match.group("imp_mod") or ""
        if mod.startswith("."):
            dots = len(mod) - len(mod.lstrip("."))
            base_dir = importer_dir
            for _ in range(dots - 1):
                base_dir = base_dir.parent
            rel = mod.lstrip(".").replace(".", "/")
            candidates = [
                str((base_dir / f"{rel}.py").as_posix()),
                str((base_dir / rel / "__init__.py").as_posix()),
            ]
        else:
            rel = mod.replace(".", "/")
            candidates = [
                f"{rel}.py",
                f"{rel}/__init__.py",
                f"src/{rel}.py",
                f"src/{rel}/__init__.py",
            ]
        for c in candidates:
            norm = c.lstrip("./")
            if norm in known_files:
                resolved.append(norm)
        # Also match suffix for nested package roots
        if not resolved and rel:
            for kf in known_files:
                if kf.endswith(f"/{rel}.py") or kf.endswith(f"/{rel}/__init__.py"):
                    resolved.append(kf)
        return resolved

    # JS/TS import
    js_match = JS_IMPORT_RE.search(import_stmt)
    if js_match:
        mod = js_match.group("mod")
        if mod.startswith("."):
            base = (importer_dir / mod).as_posix()
            # Normalize parent segments safely
            norm_base = str(Path(base).as_posix())
            for ext in ("", ".ts", ".tsx", ".js", ".jsx", "/index.ts", "/index.js"):
                candidate = f"{norm_base}{ext}".lstrip("./")
                if candidate in known_files:
                    resolved.append(candidate)
    return resolved


def _bfs_neighbors(
    graph: nx.DiGraph,
    start_nodes: list[str],
    *,
    direction: str,
    max_hops: int,
    allowed_edge_types: set[str],
) -> list[tuple[str, int]]:
    """Collect reachable nodes within max_hops following specified edge types."""
    visited: dict[str, int] = {}
    frontier: list[tuple[str, int]] = [(n, 0) for n in start_nodes if n in graph]
    start_set = set(start_nodes)

    while frontier:
        node, dist = frontier.pop(0)
        if dist >= max_hops:
            continue
        edges = (
            graph.in_edges(node, data=True)
            if direction == "in"
            else graph.out_edges(node, data=True)
        )
        for u, v, data in edges:
            if data.get("edge_type") not in allowed_edge_types:
                continue
            nxt = u if direction == "in" else v
            if nxt in start_set:
                continue
            ndist = dist + 1
            if nxt not in visited or ndist < visited[nxt]:
                visited[nxt] = ndist
                frontier.append((nxt, ndist))
    return sorted(visited.items(), key=lambda pair: (pair[1], pair[0]))


def build_code_graph(
    pr_diff: PullRequestDiff,
    ast_by_file: dict[str, FileASTInfo],
    ctags: list[CTagEntry],
    semgrep_findings: list[SemgrepFinding],
    *,
    max_hops: int = 2,
) -> tuple[nx.DiGraph, CodeGraphSummary, dict[str, list[ASTSymbol]], float]:
    """Construct a multi-layer NetworkX code graph and extract blast-radius & coupling insights."""
    start = time.perf_counter()
    graph = nx.DiGraph()
    import_graph = nx.DiGraph()

    known_files: set[str] = set()
    for f in pr_diff.files:
        known_files.add(f.path.lstrip("./"))
    for p in ast_by_file:
        known_files.add(p.lstrip("./"))
    for tag in ctags:
        known_files.add(tag.path.lstrip("./"))

    # Add file nodes
    for path in known_files:
        graph.add_node(f"file::{path}", node_type="file", path=path, name=Path(path).name)
        import_graph.add_node(path)

    # Index symbols by simple name for call edge resolution
    symbol_index: dict[str, list[str]] = defaultdict(list)

    # Populate from Universal Ctags first (repo-wide coverage)
    for tag in ctags:
        sym_qname = f"{tag.scope}.{tag.name}" if tag.scope else tag.name
        sym_id = f"sym::{tag.path}::{sym_qname}"
        if sym_id not in graph:
            graph.add_node(
                sym_id,
                node_type="symbol",
                path=tag.path,
                name=tag.name,
                qualified_name=sym_qname,
                kind=tag.kind,
                line=tag.line,
                source="ctags",
                complexity=1,
            )
            file_node = f"file::{tag.path}"
            graph.add_edge(file_node, sym_id, edge_type="defines")
            symbol_index[tag.name].append(sym_id)

    # Overlay richer Tree-sitter AST symbols (and collect calls/imports)
    for path, ast_info in ast_by_file.items():
        file_node = f"file::{path}"
        if file_node not in graph:
            graph.add_node(file_node, node_type="file", path=path, name=Path(path).name)
            import_graph.add_node(path)

        for imp in ast_info.imports:
            for target_file in _resolve_import_target(path, imp, known_files):
                if target_file != path:
                    graph.add_edge(file_node, f"file::{target_file}", edge_type="imports")
                    import_graph.add_edge(path, target_file)

        for sym in ast_info.symbols:
            sym_id = f"sym::{sym.id}"
            graph.add_node(
                sym_id,
                node_type="symbol",
                path=sym.path,
                name=sym.name,
                qualified_name=sym.qualified_name,
                kind=sym.kind,
                line=sym.start_line,
                end_line=sym.end_line,
                source="tree_sitter",
                complexity=sym.complexity_score,
                max_loop_depth=sym.max_loop_depth,
                has_await_in_loop=sym.has_await_in_loop,
            )
            graph.add_edge(file_node, sym_id, edge_type="defines")
            if sym_id not in symbol_index[sym.name]:
                symbol_index[sym.name].append(sym_id)

    # Add call edges from Tree-sitter call sites
    for ast_info in ast_by_file.values():
        for sym in ast_info.symbols:
            caller_id = f"sym::{sym.id}"
            for raw_call in sym.calls:
                short_name = raw_call.split(".")[-1]
                targets = symbol_index.get(short_name, [])
                for tgt_id in targets[:5]:
                    if tgt_id != caller_id:
                        graph.add_edge(caller_id, tgt_id, edge_type="calls")

    # Annotate nodes with Semgrep hit counts
    for sg in semgrep_findings:
        file_node = f"file::{sg.path}"
        if file_node in graph:
            graph.nodes[file_node]["semgrep_hits"] = (
                graph.nodes[file_node].get("semgrep_hits", 0) + 1
            )

    # Determine enclosing/modified symbols overlapping diff hunks
    enclosing_by_file: dict[str, list[ASTSymbol]] = {}
    modified_sym_nodes: list[str] = []
    modified_sym_ids: list[str] = []

    for cf in pr_diff.files:
        norm_path = cf.path.lstrip("./")
        ast_info = ast_by_file.get(norm_path)
        if not ast_info:
            continue
        touched_lines = cf.right_side_lines
        matched: list[ASTSymbol] = []
        for sym in ast_info.symbols:
            if any(sym.start_line <= ln <= sym.end_line for ln in touched_lines):
                matched.append(sym)
                node_id = f"sym::{sym.id}"
                if node_id not in modified_sym_nodes:
                    modified_sym_nodes.append(node_id)
                    modified_sym_ids.append(sym.id)
        if matched:
            enclosing_by_file[norm_path] = matched

    # Compute centrality on symbol/file call+import graph
    centrality: dict[str, float] = {}
    if graph.number_of_nodes() > 0:
        try:
            centrality = nx.pagerank(graph, alpha=0.85, max_iter=100)
        except Exception:
            max_deg = max((d for _, d in graph.degree()), default=1) or 1
            centrality = {n: d / max_deg for n, d in graph.degree()}

    # Compute blast radius (callers and callees)
    callers_raw = _bfs_neighbors(
        graph,
        modified_sym_nodes,
        direction="in",
        max_hops=max_hops,
        allowed_edge_types={"calls"},
    )
    callees_raw = _bfs_neighbors(
        graph,
        modified_sym_nodes,
        direction="out",
        max_hops=max_hops,
        allowed_edge_types={"calls"},
    )

    impacted_callers = [
        ImpactedSymbol(
            symbol_id=nid.removeprefix("sym::"),
            path=graph.nodes[nid].get("path", ""),
            name=graph.nodes[nid].get("name", nid),
            kind=graph.nodes[nid].get("kind", "symbol"),
            line=int(graph.nodes[nid].get("line", 1)),
            relationship="caller",
            hops=hops,
            centrality=round(centrality.get(nid, 0.0), 5),
        )
        for nid, hops in callers_raw[:25]
    ]
    impacted_callees = [
        ImpactedSymbol(
            symbol_id=nid.removeprefix("sym::"),
            path=graph.nodes[nid].get("path", ""),
            name=graph.nodes[nid].get("name", nid),
            kind=graph.nodes[nid].get("kind", "symbol"),
            line=int(graph.nodes[nid].get("line", 1)),
            relationship="callee",
            hops=hops,
            centrality=round(centrality.get(nid, 0.0), 5),
        )
        for nid, hops in callees_raw[:25]
    ]

    # Detect circular dependencies on file import graph
    cycles: list[list[str]] = []
    if import_graph.number_of_edges() > 0:
        try:
            for idx, cycle in enumerate(nx.simple_cycles(import_graph)):
                if idx >= 10:
                    break
                cycles.append(cycle)
        except Exception:
            pass

    # Compute coupling metrics for changed files
    file_coupling: dict[str, dict[str, int]] = {}
    for cf in pr_diff.files:
        norm = cf.path.lstrip("./")
        if norm in import_graph:
            file_coupling[norm] = {
                "fan_in": import_graph.in_degree(norm),
                "fan_out": import_graph.out_degree(norm),
            }

    # Graph stats
    file_nodes = sum(1 for _, d in graph.nodes(data=True) if d.get("node_type") == "file")
    symbol_nodes = sum(1 for _, d in graph.nodes(data=True) if d.get("node_type") == "symbol")
    import_edges = sum(1 for _, _, d in graph.edges(data=True) if d.get("edge_type") == "imports")
    call_edges = sum(1 for _, _, d in graph.edges(data=True) if d.get("edge_type") == "calls")
    define_edges = sum(1 for _, _, d in graph.edges(data=True) if d.get("edge_type") == "defines")

    top_hubs = sorted(
        (
            (nid.removeprefix("sym::").removeprefix("file::"), round(score, 5))
            for nid, score in centrality.items()
            if graph.nodes[nid].get("node_type") == "symbol"
        ),
        key=lambda item: item[1],
        reverse=True,
    )[:10]

    # Highlight modified symbols that have high complexity, loops, or high centrality
    hotspots: list[str] = []
    for node_id in modified_sym_nodes:
        attrs = graph.nodes[node_id]
        flags: list[str] = []
        if attrs.get("has_await_in_loop"):
            flags.append("await-in-loop")
        if attrs.get("max_loop_depth", 0) >= 2:
            flags.append(f"nested-loops(depth={attrs['max_loop_depth']})")
        if attrs.get("complexity", 1) >= 10:
            flags.append(f"high-complexity({attrs['complexity']})")
        if centrality.get(node_id, 0.0) >= 0.05:
            flags.append(f"high-centrality({centrality[node_id]:.3f})")
        if flags:
            hotspots.append(f"{node_id.removeprefix('sym::')} [{', '.join(flags)}]")

    stats = GraphStats(
        node_count=graph.number_of_nodes(),
        edge_count=graph.number_of_edges(),
        file_nodes=file_nodes,
        symbol_nodes=symbol_nodes,
        import_edges=import_edges,
        call_edges=call_edges,
        define_edges=define_edges,
        circular_dependencies=cycles,
        top_hubs=top_hubs,
    )
    summary = CodeGraphSummary(
        stats=stats,
        modified_symbols=modified_sym_ids[:40],
        impacted_callers=impacted_callers,
        impacted_callees=impacted_callees,
        file_coupling=file_coupling,
        high_risk_hotspots=hotspots[:20],
    )
    latency_ms = (time.perf_counter() - start) * 1000.0
    return graph, summary, enclosing_by_file, latency_ms
