"""Unified diff parser and local git diff loader."""

from __future__ import annotations

import fnmatch
import re
import subprocess
from pathlib import Path

from ai_code_review.models.diff import (
    ChangedFile,
    DiffHunk,
    DiffLine,
    FileStatus,
    PullRequestDiff,
)

HUNK_HEADER_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@(?P<header>.*)$"
)
DIFF_GIT_RE = re.compile(r"^diff --git a/(?P<old>.+?) b/(?P<new>.+)$")

EXTENSION_LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".rb": "ruby",
    ".php": "php",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".cs": "c_sharp",
    ".swift": "swift",
    ".scala": "scala",
    ".sql": "sql",
    ".sh": "bash",
    ".bash": "bash",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".toml": "toml",
    ".tf": "hcl",
    ".hcl": "hcl",
    ".html": "html",
    ".css": "css",
    ".scss": "css",
    ".md": "markdown",
}


def detect_language(path: str) -> str | None:
    """Detect programming language from file extension."""
    suffix = Path(path).suffix.lower()
    return EXTENSION_LANGUAGE_MAP.get(suffix)


def should_ignore_file(path: str, ignored_patterns: list[str] | None = None) -> bool:
    """Check whether a changed file matches ignored glob patterns."""
    if not ignored_patterns:
        return False
    name = Path(path).name
    normalized = path.lstrip("./")
    for pattern in ignored_patterns:
        if fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(normalized, pattern):
            return True
    return False


def _strip_diff_prefix(path: str) -> str:
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def parse_unified_diff(
    diff_text: str,
    *,
    title: str = "Local Diff Review",
    description: str = "",
    base_ref: str = "",
    head_ref: str = "",
    base_sha: str | None = None,
    head_sha: str | None = None,
    repository: str | None = None,
    pr_number: int | None = None,
    ignored_patterns: list[str] | None = None,
) -> PullRequestDiff:
    """Parse a standard git/GitHub unified diff into a PullRequestDiff model."""
    files: list[ChangedFile] = []
    current_file: ChangedFile | None = None
    current_hunk: DiffHunk | None = None
    old_line = 0
    new_line = 0

    def _finalize_hunk() -> None:
        nonlocal current_hunk
        if current_file is not None and current_hunk is not None:
            current_file.hunks.append(current_hunk)
            current_hunk = None

    def _finalize_file() -> None:
        nonlocal current_file
        _finalize_hunk()
        if current_file is not None and not should_ignore_file(current_file.path, ignored_patterns):
            current_file.language = detect_language(current_file.path)
            files.append(current_file)
        current_file = None

    for raw_line in diff_text.splitlines():
        git_match = DIFF_GIT_RE.match(raw_line)
        if git_match:
            _finalize_file()
            old_path = git_match.group("old")
            new_path = git_match.group("new")
            current_file = ChangedFile(
                path=new_path,
                previous_path=old_path if old_path != new_path else None,
                status="modified",
            )
            continue

        if current_file is None:
            continue

        if raw_line.startswith("new file mode "):
            current_file.status = "added"
            continue
        if raw_line.startswith("deleted file mode "):
            current_file.status = "removed"
            continue
        if raw_line.startswith("rename from "):
            current_file.previous_path = raw_line.removeprefix("rename from ").strip()
            current_file.status = "renamed"
            continue
        if raw_line.startswith("rename to "):
            current_file.path = raw_line.removeprefix("rename to ").strip()
            current_file.status = "renamed"
            continue
        if raw_line.startswith("Binary files ") or raw_line.startswith("GIT binary patch"):
            current_file.is_binary = True
            continue
        if raw_line.startswith("--- ") and current_hunk is None:
            candidate = raw_line.removeprefix("--- ").strip()
            if candidate == "/dev/null":
                current_file.status = "added"
            else:
                prev = _strip_diff_prefix(candidate)
                if prev != current_file.path:
                    current_file.previous_path = prev
            continue
        if raw_line.startswith("+++ ") and current_hunk is None:
            candidate = raw_line.removeprefix("+++ ").strip()
            if candidate == "/dev/null":
                current_file.status = "removed"
            else:
                current_file.path = _strip_diff_prefix(candidate)
            continue

        hunk_match = HUNK_HEADER_RE.match(raw_line)
        if hunk_match:
            _finalize_hunk()
            old_start = int(hunk_match.group("old_start"))
            old_count = int(hunk_match.group("old_count")) if hunk_match.group("old_count") else 1
            new_start = int(hunk_match.group("new_start"))
            new_count = int(hunk_match.group("new_count")) if hunk_match.group("new_count") else 1
            old_line = old_start
            new_line = new_start
            current_hunk = DiffHunk(
                old_start=old_start,
                old_count=old_count,
                new_start=new_start,
                new_count=new_count,
                header=hunk_match.group("header").strip(),
            )
            continue

        if current_hunk is None:
            continue

        if raw_line.startswith("\\"):
            # "\ No newline at end of file"
            continue
        if raw_line.startswith("+"):
            current_hunk.lines.append(
                DiffLine(
                    kind="added",
                    content=raw_line[1:],
                    old_line=None,
                    new_line=new_line,
                )
            )
            current_file.additions += 1
            new_line += 1
        elif raw_line.startswith("-"):
            current_hunk.lines.append(
                DiffLine(
                    kind="removed",
                    content=raw_line[1:],
                    old_line=old_line,
                    new_line=None,
                )
            )
            current_file.deletions += 1
            old_line += 1
        elif raw_line.startswith(" "):
            current_hunk.lines.append(
                DiffLine(
                    kind="context",
                    content=raw_line[1:],
                    old_line=old_line,
                    new_line=new_line,
                )
            )
            old_line += 1
            new_line += 1

    _finalize_file()

    return PullRequestDiff(
        title=title,
        description=description,
        base_ref=base_ref,
        head_ref=head_ref,
        base_sha=base_sha,
        head_sha=head_sha,
        repository=repository,
        pr_number=pr_number,
        files=files,
    )


def parse_file_patch(path: str, patch: str, status: FileStatus = "modified") -> ChangedFile:
    """Parse a single file's GitHub API patch field (no diff --git header)."""
    header = f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n"
    if status == "added":
        header = (
            f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n"
        )
    elif status == "removed":
        header = (
            f"diff --git a/{path} b/{path}\ndeleted file mode 100644\n--- a/{path}\n+++ /dev/null\n"
        )
    parsed = parse_unified_diff(header + patch)
    if parsed.files:
        cf = parsed.files[0]
        cf.status = status
        return cf
    return ChangedFile(path=path, status=status, language=detect_language(path))


def load_local_git_diff(
    repo_root: Path,
    *,
    base: str | None = None,
    head: str | None = None,
    staged: bool = False,
    ignored_patterns: list[str] | None = None,
) -> PullRequestDiff:
    """Load a unified diff directly from a local git repository."""
    cmd = ["git", "diff", "--no-color", "--unified=3"]
    label_base = base or "HEAD"
    label_head = head or "WORKTREE"
    if staged:
        cmd.append("--cached")
        label_head = "STAGED"
    elif base and head:
        cmd.append(f"{base}...{head}")
    elif base:
        cmd.append(base)
    elif head:
        cmd.extend([f"{head}~1", head])
        label_base = f"{head}~1"

    proc = subprocess.run(
        cmd,
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git diff failed ({proc.returncode}): {proc.stderr.strip()}")

    return parse_unified_diff(
        proc.stdout,
        title=f"Local diff {label_base} -> {label_head}",
        base_ref=label_base,
        head_ref=label_head,
        ignored_patterns=ignored_patterns,
    )
