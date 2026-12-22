"""Fast, bounded discovery of related neighbor files (direct imports + candidate callers)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from ai_code_review.context.diff_parser import EXTENSION_LANGUAGE_MAP, detect_language
from ai_code_review.context.graph_builder import _resolve_import_target
from ai_code_review.context.tree_sitter_analyzer import TS_LANGUAGE_ALIASES
from ai_code_review.models.context import FileASTInfo
from ai_code_review.models.diff import PullRequestDiff

MAX_SCAN_FILE_BYTES = 512_000  # skip huge generated/minified files
MIN_SYMBOL_NAME_LEN = 3
NOISY_SYMBOL_NAMES = {
    "get",
    "set",
    "run",
    "main",
    "init",
    "__init__",
    "__str__",
    "__repr__",
    "__call__",
    "__len__",
    "parse",
    "build",
    "load",
    "save",
    "read",
    "write",
    "close",
    "open",
    "start",
    "stop",
    "update",
    "create",
    "delete",
    "reset",
    "clear",
    "handle",
    "process",
    "execute",
    "format",
    "render",
    "validate",
    "check",
    "test",
    "setup",
    "teardown",
}


def _iter_source_files(repo_root: Path, ignore_dirs: set[str]) -> list[str]:
    """Walk repo files matching supported Tree-sitter languages while pruning ignored dirs."""
    supported_exts = {
        ext for ext, lang in EXTENSION_LANGUAGE_MAP.items() if lang in TS_LANGUAGE_ALIASES
    }
    results: list[str] = []
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in ignore_dirs and not d.startswith(".git")]
        root_path = Path(root)
        for name in files:
            suffix = Path(name).suffix.lower()
            if suffix not in supported_exts:
                continue
            full = root_path / name
            try:
                if full.stat().st_size > MAX_SCAN_FILE_BYTES:
                    continue
            except OSError:
                continue
            results.append(full.relative_to(repo_root).as_posix())
    return results


def _extract_modified_symbol_names(
    pr_diff: PullRequestDiff,
    changed_ast: dict[str, FileASTInfo],
) -> list[str]:
    """Collect distinctive symbol names modified by diff hunks (for fast caller lookup)."""
    names: list[str] = []
    seen: set[str] = set()
    for cf in pr_diff.files:
        norm = cf.path.lstrip("./")
        ast_info = changed_ast.get(norm)
        if not ast_info:
            continue
        touched = cf.right_side_lines
        for sym in ast_info.symbols:
            if not any(sym.start_line <= ln <= sym.end_line for ln in touched):
                continue
            if len(sym.name) < MIN_SYMBOL_NAME_LEN:
                continue
            if sym.name.lower() in NOISY_SYMBOL_NAMES:
                continue
            if sym.name not in seen:
                seen.add(sym.name)
                names.append(sym.name)
    return names[:30]


def _find_caller_files_with_rg(
    repo_root: Path,
    symbol_names: list[str],
    ignore_dirs: set[str],
) -> list[str] | None:
    """Use ripgrep if installed for ultra-fast symbol reference scanning."""
    rg_bin = shutil.which("rg")
    if not rg_bin or not symbol_names:
        return None
    pattern = r"\b(" + "|".join(re.escape(n) for n in symbol_names) + r")\b"
    cmd = [rg_bin, "--files-with-matches", "--no-messages", pattern]
    for ignore in ignore_dirs:
        cmd.extend(["--glob", f"!{ignore}/**"])
    try:
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode not in (0, 1):
            return None
        matches: list[str] = []
        for line in proc.stdout.splitlines():
            rel = line.strip().lstrip("./")
            lang = detect_language(rel)
            if lang and lang in TS_LANGUAGE_ALIASES:
                matches.append(rel)
        return matches
    except Exception:
        return None


def _find_caller_files_python(
    repo_root: Path,
    candidate_files: list[str],
    symbol_names: list[str],
) -> list[str]:
    """Portable fallback word-boundary scan when ripgrep is unavailable."""
    if not symbol_names:
        return []
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in symbol_names) + r")\b")
    matches: list[str] = []
    for rel in candidate_files:
        try:
            text = (repo_root / rel).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if pattern.search(text):
            matches.append(rel)
    return matches


def discover_neighbor_files(
    repo_root: Path,
    pr_diff: PullRequestDiff,
    changed_ast: dict[str, FileASTInfo],
    *,
    ignore_dirs: list[str],
    max_neighbors: int,
) -> list[str]:
    """Select high-value unchanged neighbor files without parsing the entire repository.

    Priority order:
    1. Direct import targets of changed files (resolved immediately)
    2. Candidate caller files referencing modified symbol names (via rg or bounded regex scan)
    """
    if max_neighbors <= 0:
        return []

    changed_set = {f.path.lstrip("./") for f in pr_diff.files}
    ignore_set = set(ignore_dirs)
    all_source_files = _iter_source_files(repo_root, ignore_set)
    known_files = set(all_source_files) | changed_set

    selected: list[str] = []
    seen: set[str] = set(changed_set)

    # 1. Direct import targets of changed files
    for path, ast_info in changed_ast.items():
        for imp in ast_info.imports:
            for target in _resolve_import_target(path, imp, known_files):
                if target not in seen:
                    seen.add(target)
                    selected.append(target)
                    if len(selected) >= max_neighbors:
                        return selected

    # 2. Candidate callers of modified symbols (via rg first, fallback to Python scan)
    symbol_names = _extract_modified_symbol_names(pr_diff, changed_ast)
    if symbol_names:
        rg_matches = _find_caller_files_with_rg(repo_root, symbol_names, ignore_set)
        if rg_matches is None:
            remaining = [f for f in all_source_files if f not in seen]
            caller_candidates = _find_caller_files_python(repo_root, remaining, symbol_names)
        else:
            caller_candidates = rg_matches

        for rel in caller_candidates:
            if rel not in seen and (repo_root / rel).is_file():
                seen.add(rel)
                selected.append(rel)
                if len(selected) >= max_neighbors:
                    return selected

    return selected
