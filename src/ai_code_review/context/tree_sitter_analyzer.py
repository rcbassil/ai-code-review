"""Tree-sitter AST analyzer for extracting symbols, calls, imports, and complexity cues."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ai_code_review.context.diff_parser import detect_language
from ai_code_review.models.context import ASTSymbol, FileASTInfo

# Map our normalized language names to tree-sitter-language-pack identifiers
TS_LANGUAGE_ALIASES: dict[str, str] = {
    "python": "python",
    "javascript": "javascript",
    "typescript": "typescript",
    "tsx": "tsx",
    "go": "go",
    "rust": "rust",
    "java": "java",
    "kotlin": "kotlin",
    "ruby": "ruby",
    "php": "php",
    "c": "c",
    "cpp": "cpp",
    "c_sharp": "c_sharp",
}

FUNCTION_NODE_TYPES = {
    "function_definition",
    "function_declaration",
    "method_definition",
    "method_declaration",
    "arrow_function",
    "function_item",
    "func_literal",
}

CLASS_NODE_TYPES = {
    "class_definition",
    "class_declaration",
    "interface_declaration",
    "struct_item",
    "struct_specifier",
    "enum_declaration",
    "impl_item",
    "trait_item",
    "type_spec",
}

IMPORT_NODE_TYPES = {
    "import_statement",
    "import_from_statement",
    "import_declaration",
    "import_spec",
    "use_declaration",
    "preproc_include",
}

CALL_NODE_TYPES = {
    "call",
    "call_expression",
    "method_invocation",
    "function_call_expression",
}

BRANCH_NODE_TYPES = {
    "if_statement",
    "elif_clause",
    "else_clause",
    "for_statement",
    "for_in_statement",
    "while_statement",
    "try_statement",
    "except_clause",
    "catch_clause",
    "match_statement",
    "switch_statement",
    "case_clause",
    "conditional_expression",
    "ternary_expression",
    "boolean_operator",
    "binary_expression",
}

LOOP_NODE_TYPES = {
    "for_statement",
    "for_in_statement",
    "while_statement",
    "enhanced_for_statement",
    "do_statement",
    "loop_expression",
    "list_comprehension",
    "dictionary_comprehension",
    "set_comprehension",
    "generator_expression",
}


def _get_parser(language: str) -> Any | None:
    ts_lang = TS_LANGUAGE_ALIASES.get(language)
    if not ts_lang:
        return None
    try:
        from tree_sitter import Language, Parser

        # 1. Prefer bundled zero-network official grammar packages
        if ts_lang == "python":
            import tree_sitter_python as mod

            return Parser(Language(mod.language()))
        if ts_lang == "javascript":
            import tree_sitter_javascript as mod

            return Parser(Language(mod.language()))
        if ts_lang == "typescript":
            import tree_sitter_typescript as mod

            return Parser(Language(mod.language_typescript()))
        if ts_lang == "tsx":
            import tree_sitter_typescript as mod

            return Parser(Language(mod.language_tsx()))
        if ts_lang == "go":
            import tree_sitter_go as mod

            return Parser(Language(mod.language()))
        if ts_lang == "rust":
            import tree_sitter_rust as mod

            return Parser(Language(mod.language()))
        if ts_lang == "java":
            import tree_sitter_java as mod

            return Parser(Language(mod.language()))
    except Exception:
        pass

    # 2. Optional fallback to tree-sitter-language-pack (supports v0/v1 and v2 APIs)
    try:
        import tree_sitter_language_pack as tslp  # type: ignore[import-untyped]
        from tree_sitter import Parser

        if hasattr(tslp, "get_parser"):
            return tslp.get_parser(ts_lang)
        if hasattr(tslp, "get_language"):
            return Parser(tslp.get_language(ts_lang))
    except Exception:
        return None
    return None


def _node_text(node: Any, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _extract_name(node: Any, source_bytes: bytes) -> str | None:
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return _node_text(name_node, source_bytes).strip()
    # Handle Go/C/JS declarator patterns
    declarator = node.child_by_field_name("declarator")
    if declarator is not None:
        inner = declarator.child_by_field_name("declarator") or declarator
        return _node_text(inner, source_bytes).split("(")[0].strip()
    for child in node.children:
        if child.type in ("identifier", "property_identifier", "type_identifier"):
            return _node_text(child, source_bytes).strip()
    return None


def _extract_signature(node: Any, source_bytes: bytes) -> str:
    text = _node_text(node, source_bytes)
    first_line = text.splitlines()[0] if text else ""
    return first_line[:160].strip()


def _extract_call_name(node: Any, source_bytes: bytes) -> str | None:
    func_node = (
        node.child_by_field_name("function")
        or node.child_by_field_name("name")
        or (node.children[0] if node.children else None)
    )
    if func_node is None:
        return None
    raw = _node_text(func_node, source_bytes).strip()
    if not raw or len(raw) > 120:
        return None
    # Strip trailing arguments or newlines if malformed
    raw = raw.splitlines()[0].strip()
    return raw


def _compute_metrics(
    node: Any,
    source_bytes: bytes,
) -> tuple[list[str], int, int, bool]:
    """Traverse a symbol subtree for calls, complexity, max loop depth, and await-in-loop."""
    calls: list[str] = []
    seen_calls: set[str] = set()
    complexity = 1
    max_loop_depth = 0
    has_await_in_loop = False

    def _walk(cur: Any, loop_depth: int) -> None:
        nonlocal complexity, max_loop_depth, has_await_in_loop
        ntype = cur.type

        if ntype in BRANCH_NODE_TYPES:
            if ntype == "binary_expression":
                op = cur.child_by_field_name("operator")
                if op and _node_text(op, source_bytes) in ("&&", "||", "and", "or"):
                    complexity += 1
            else:
                complexity += 1

        next_loop_depth = loop_depth
        if ntype in LOOP_NODE_TYPES:
            next_loop_depth += 1
            if next_loop_depth > max_loop_depth:
                max_loop_depth = next_loop_depth

        if ntype in ("await", "await_expression") and next_loop_depth > 0:
            has_await_in_loop = True

        if ntype in CALL_NODE_TYPES:
            cname = _extract_call_name(cur, source_bytes)
            if cname and cname not in seen_calls:
                seen_calls.add(cname)
                calls.append(cname)

        for child in cur.children:
            _walk(child, next_loop_depth)

    _walk(node, 0)
    return calls, complexity, max_loop_depth, has_await_in_loop


def _extract_docstring(node: Any, source_bytes: bytes, language: str) -> str | None:
    if language != "python":
        return None
    body = node.child_by_field_name("body")
    if body is None or not body.children:
        return None
    first = body.children[0]
    if first.type == "expression_statement" and first.children:
        expr = first.children[0]
        if expr.type == "string":
            raw = _node_text(expr, source_bytes).strip().strip("\"'")
            return raw.splitlines()[0][:140] if raw else None
    return None


def analyze_source(path: str, source: str, language: str) -> FileASTInfo | None:
    """Parse source text with Tree-sitter and extract AST symbols and imports."""
    parser = _get_parser(language)
    if parser is None:
        return None

    source_bytes = source.encode("utf-8", errors="replace")
    tree = parser.parse(source_bytes)
    root = tree.root_node

    symbols: list[ASTSymbol] = []
    imports: list[str] = []
    seen_imports: set[str] = set()
    parse_errors = 0

    def _visit(node: Any, scope: list[str]) -> None:
        nonlocal parse_errors
        ntype = node.type
        if ntype == "ERROR":
            parse_errors += 1

        if ntype in IMPORT_NODE_TYPES:
            imp_text = _node_text(node, source_bytes).strip().splitlines()[0][:160]
            if imp_text and imp_text not in seen_imports:
                seen_imports.add(imp_text)
                imports.append(imp_text)
            return

        if ntype in CLASS_NODE_TYPES:
            name = _extract_name(node, source_bytes)
            if name:
                qname = ".".join([*scope, name])
                kind = "class"
                if "interface" in ntype:
                    kind = "interface"
                elif "struct" in ntype:
                    kind = "struct"
                elif "enum" in ntype:
                    kind = "enum"
                elif "trait" in ntype:
                    kind = "trait"
                symbols.append(
                    ASTSymbol(
                        id=f"{path}::{qname}",
                        path=path,
                        name=name,
                        qualified_name=qname,
                        kind=kind,
                        language=language,
                        start_line=node.start_point[0] + 1,
                        end_line=node.end_point[0] + 1,
                        signature=_extract_signature(node, source_bytes),
                        docstring=_extract_docstring(node, source_bytes, language),
                    )
                )
                for child in node.children:
                    _visit(child, [*scope, name])
                return

        if ntype in FUNCTION_NODE_TYPES:
            name = _extract_name(node, source_bytes)
            if name:
                qname = ".".join([*scope, name])
                kind = "method" if scope else "function"
                sig = _extract_signature(node, source_bytes)
                is_async = sig.startswith("async ") or " async " in sig[:20]
                calls, complexity, max_loop_depth, await_in_loop = _compute_metrics(
                    node, source_bytes
                )
                symbols.append(
                    ASTSymbol(
                        id=f"{path}::{qname}",
                        path=path,
                        name=name,
                        qualified_name=qname,
                        kind=kind,
                        language=language,
                        start_line=node.start_point[0] + 1,
                        end_line=node.end_point[0] + 1,
                        signature=sig,
                        calls=calls[:40],
                        complexity_score=complexity,
                        max_loop_depth=max_loop_depth,
                        has_await_in_loop=await_in_loop,
                        is_async=is_async,
                        docstring=_extract_docstring(node, source_bytes, language),
                    )
                )
                # Still recurse to catch nested helper functions
                for child in node.children:
                    _visit(child, [*scope, name])
                return

        for child in node.children:
            _visit(child, scope)

    _visit(root, [])

    return FileASTInfo(
        path=path,
        language=language,
        symbols=symbols,
        imports=imports[:80],
        parse_errors=parse_errors,
    )


def analyze_files_with_tree_sitter(
    repo_root: Path,
    target_paths: list[str],
) -> tuple[dict[str, FileASTInfo], float, str | None]:
    """Run Tree-sitter AST extraction over target files.

    Returns (ast_by_file, latency_ms, warning).
    """
    start = time.perf_counter()
    results: dict[str, FileASTInfo] = {}
    warnings: list[str] = []

    for rel_path in target_paths:
        full_path = repo_root / rel_path
        if not full_path.is_file():
            continue
        lang = detect_language(rel_path)
        if not lang or lang not in TS_LANGUAGE_ALIASES:
            continue
        try:
            source = full_path.read_text(encoding="utf-8", errors="replace")
            info = analyze_source(rel_path.lstrip("./"), source, lang)
            if info is not None:
                results[rel_path.lstrip("./")] = info
        except Exception as exc:
            warnings.append(f"Tree-sitter failed on {rel_path}: {exc}")

    latency_ms = (time.perf_counter() - start) * 1000.0
    warning = "; ".join(warnings) if warnings else None
    return results, latency_ms, warning
