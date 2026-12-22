"""Tests for Tree-sitter AST extraction and NetworkX code graph construction."""

from pathlib import Path

from ai_code_review.config import ContextConfig
from ai_code_review.context.builder import ContextBuilder
from ai_code_review.context.diff_parser import parse_unified_diff
from ai_code_review.context.graph_builder import build_code_graph
from ai_code_review.context.tree_sitter_analyzer import analyze_files_with_tree_sitter
from ai_code_review.models.context import CTagEntry, SemgrepFinding


def test_tree_sitter_and_networkx_graph(tmp_path: Path) -> None:
    # Create two files with a circular import and an await-in-loop hotspot
    (tmp_path / "a.py").write_text(
        """
from b import helper

async def fetch_all(items):
    results = []
    for item in items:
        for sub in item:
            results.append(await helper(sub))
    return results
""".strip()
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "b.py").write_text(
        """
from a import fetch_all

async def helper(x):
    return x * 2

def entry(items):
    return fetch_all(items)
""".strip()
        + "\n",
        encoding="utf-8",
    )

    ast_by_file, _, warn = analyze_files_with_tree_sitter(tmp_path, ["a.py", "b.py"])
    assert warn is None
    assert "a.py" in ast_by_file
    assert "b.py" in ast_by_file

    fetch_sym = next(s for s in ast_by_file["a.py"].symbols if s.name == "fetch_all")
    assert fetch_sym.is_async is True
    assert fetch_sym.max_loop_depth >= 2
    assert fetch_sym.has_await_in_loop is True
    assert "helper" in fetch_sym.calls

    diff_text = """diff --git a/a.py b/a.py
--- a/a.py
+++ b/a.py
@@ -4,4 +4,5 @@
     results = []
     for item in items:
         for sub in item:
+            # modified line
             results.append(await helper(sub))
"""
    pr_diff = parse_unified_diff(diff_text)
    ctags = [
        CTagEntry(name="external_caller", path="c.py", line=10, kind="function"),
    ]
    sg = [
        SemgrepFinding(
            rule_id="test.rule",
            path="a.py",
            start_line=7,
            end_line=7,
            severity="WARNING",
            message="Sample finding",
        )
    ]

    graph, summary, enclosing, _ = build_code_graph(pr_diff, ast_by_file, ctags, sg, max_hops=2)
    assert graph.number_of_nodes() >= 6
    assert "a.py" in enclosing
    assert any(s.name == "fetch_all" for s in enclosing["a.py"])
    # Circular dependency a.py <-> b.py detected
    assert len(summary.stats.circular_dependencies) >= 1
    # entry() in b.py calls fetch_all() in a.py -> impacted caller
    assert any(c.name == "entry" for c in summary.impacted_callers)
    # fetch_all() calls helper() -> impacted callee
    assert any(c.name == "helper" for c in summary.impacted_callees)
    # Hotspot flagged await-in-loop and nested-loops
    assert any("await-in-loop" in h for h in summary.high_risk_hotspots)


def test_targeted_neighbor_expansion_catches_unchanged_callers_and_skips_unrelated(
    tmp_path: Path,
) -> None:
    (tmp_path / "helpers.py").write_text(
        "def clamp_rate(rate):\n    return max(0.0, min(rate, 1.0))\n",
        encoding="utf-8",
    )
    (tmp_path / "pricing.py").write_text(
        "from helpers import clamp_rate\n\n"
        "def calculate_discount(price, rate):\n"
        "    return price * clamp_rate(rate)\n",
        encoding="utf-8",
    )
    (tmp_path / "checkout.py").write_text(
        "from pricing import calculate_discount\n\n"
        "def checkout_cart(total, rate):\n"
        "    return total - calculate_discount(total, rate)\n",
        encoding="utf-8",
    )
    (tmp_path / "unrelated.py").write_text(
        "def send_newsletter(users):\n    return len(users)\n",
        encoding="utf-8",
    )

    diff_text = """diff --git a/pricing.py b/pricing.py
--- a/pricing.py
+++ b/pricing.py
@@ -1,4 +1,4 @@
 from helpers import clamp_rate
 
 def calculate_discount(price, rate):
-    return price * rate
+    return price * clamp_rate(rate)
"""
    pr_diff = parse_unified_diff(diff_text)
    cfg = ContextConfig(
        enable_semgrep=False,
        enable_ctags=False,
        parallelize_analyzers=True,
        expand_neighbor_files=True,
        max_neighbor_files=10,
    )
    context, metric = ContextBuilder(cfg).build(tmp_path, pr_diff)

    assert metric.tree_sitter_changed_files == 1
    assert metric.tree_sitter_neighbor_files == 2
    assert "pricing.py" in context.ast_by_file
    assert "helpers.py" in context.ast_by_file
    assert "checkout.py" in context.ast_by_file
    assert "unrelated.py" not in context.ast_by_file
    # Incoming unchanged caller and outgoing callee are both captured in NetworkX
    assert any(c.name == "checkout_cart" for c in context.graph_summary.impacted_callers)
    assert any(c.name == "clamp_rate" for c in context.graph_summary.impacted_callees)
