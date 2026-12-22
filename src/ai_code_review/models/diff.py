"""Diff and Pull Request models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DiffSide = Literal["LEFT", "RIGHT"]
FileStatus = Literal["added", "modified", "removed", "renamed", "copied", "unchanged"]


class DiffLine(BaseModel):
    """A single line inside a unified diff hunk."""

    kind: Literal["context", "added", "removed"]
    content: str
    old_line: int | None = None
    new_line: int | None = None

    @property
    def target_line(self) -> int | None:
        return self.new_line if self.kind != "removed" else self.old_line

    @property
    def side(self) -> DiffSide:
        return "LEFT" if self.kind == "removed" else "RIGHT"


class DiffHunk(BaseModel):
    """A unified diff hunk with exact line mappings."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    header: str = ""
    lines: list[DiffLine] = Field(default_factory=list)

    @property
    def added_lines(self) -> list[int]:
        return [ln.new_line for ln in self.lines if ln.kind == "added" and ln.new_line is not None]

    @property
    def right_side_lines(self) -> set[int]:
        return {ln.new_line for ln in self.lines if ln.kind in ("added", "context") and ln.new_line}

    @property
    def left_side_lines(self) -> set[int]:
        return {ln.old_line for ln in self.lines if ln.kind == "removed" and ln.old_line}

    def render(self, include_line_numbers: bool = True) -> str:
        header = f"@@ -{self.old_start},{self.old_count} +{self.new_start},{self.new_count} @@"
        if self.header:
            header = f"{header} {self.header}"
        rendered = [header]
        for ln in self.lines:
            prefix = {"added": "+", "removed": "-", "context": " "}[ln.kind]
            if include_line_numbers:
                num = ln.new_line if ln.kind != "removed" else ln.old_line
                num_str = f"{num:>4}" if num is not None else "    "
                rendered.append(f"{num_str} {prefix}{ln.content}")
            else:
                rendered.append(f"{prefix}{ln.content}")
        return "\n".join(rendered)


class ChangedFile(BaseModel):
    """A file modified in a pull request or git diff."""

    path: str
    previous_path: str | None = None
    status: FileStatus = "modified"
    language: str | None = None
    additions: int = 0
    deletions: int = 0
    is_binary: bool = False
    hunks: list[DiffHunk] = Field(default_factory=list)

    @property
    def right_side_lines(self) -> set[int]:
        lines: set[int] = set()
        for hunk in self.hunks:
            lines.update(hunk.right_side_lines)
        return lines

    @property
    def left_side_lines(self) -> set[int]:
        lines: set[int] = set()
        for hunk in self.hunks:
            lines.update(hunk.left_side_lines)
        return lines

    @property
    def added_lines(self) -> set[int]:
        lines: set[int] = set()
        for hunk in self.hunks:
            lines.update(hunk.added_lines)
        return lines

    def has_valid_inline_line(self, line: int, side: DiffSide = "RIGHT") -> bool:
        if side == "RIGHT":
            return line in self.right_side_lines
        return line in self.left_side_lines

    def render_patch(self, include_line_numbers: bool = True) -> str:
        if self.is_binary:
            return f"Binary file {self.path} changed"
        return "\n".join(h.render(include_line_numbers=include_line_numbers) for h in self.hunks)


class PullRequestDiff(BaseModel):
    """Normalized pull request or local git diff representation."""

    title: str = "Local Diff Review"
    description: str = ""
    base_ref: str = ""
    head_ref: str = ""
    base_sha: str | None = None
    head_sha: str | None = None
    repository: str | None = None
    pr_number: int | None = None
    files: list[ChangedFile] = Field(default_factory=list)

    @property
    def total_additions(self) -> int:
        return sum(f.additions for f in self.files)

    @property
    def total_deletions(self) -> int:
        return sum(f.deletions for f in self.files)

    def get_file(self, path: str) -> ChangedFile | None:
        normalized = path.lstrip("./")
        for f in self.files:
            if f.path.lstrip("./") == normalized:
                return f
        return None
