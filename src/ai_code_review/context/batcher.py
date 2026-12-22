"""Split a large diff into batches that each fit the per-agent diff budget."""

from __future__ import annotations

from ai_code_review.models.diff import ChangedFile, DiffHunk, DiffLine, PullRequestDiff


def format_file_diff(cf: ChangedFile) -> str:
    """Render one file the way it appears in an agent prompt."""
    header = f"### `{cf.path}` ({cf.status}, +{cf.additions}/-{cf.deletions})"
    if cf.language == "binary":
        return header
    return f"{header}\n```diff\n{cf.render_patch(include_line_numbers=True)}\n```"


def _sub_hunk(hunk: DiffHunk, lines: list[DiffLine], old_start: int, new_start: int) -> DiffHunk:
    return DiffHunk(
        old_start=old_start,
        old_count=sum(1 for ln in lines if ln.kind != "added"),
        new_start=new_start,
        new_count=sum(1 for ln in lines if ln.kind != "removed"),
        header=hunk.header,
        lines=lines,
    )


def _split_hunk(hunk: DiffHunk, max_chars: int) -> list[DiffHunk]:
    pieces: list[DiffHunk] = []
    lines: list[DiffLine] = []
    size = 0
    old_start, new_start = hunk.old_start, hunk.new_start
    old_next, new_next = old_start, new_start
    for line in hunk.lines:
        line_size = len(line.content) + 7  # line number, prefix and newline
        if lines and size + line_size > max_chars:
            pieces.append(_sub_hunk(hunk, lines, old_start, new_start))
            lines, size = [], 0
            old_start, new_start = old_next, new_next
        lines.append(line)
        size += line_size
        old_next += line.kind != "added"
        new_next += line.kind != "removed"
    if lines:
        pieces.append(_sub_hunk(hunk, lines, old_start, new_start))
    return pieces


def _split_file(cf: ChangedFile, max_chars: int) -> list[ChangedFile]:
    """Split one oversized file by hunks, and oversized hunks by lines."""
    if len(format_file_diff(cf)) <= max_chars or not cf.hunks:
        return [cf]

    overhead = len(format_file_diff(cf.model_copy(update={"hunks": []}))) + 200
    room = max(max_chars - overhead, 500)
    hunks = [piece for hunk in cf.hunks for piece in _split_hunk(hunk, room)]

    pieces: list[ChangedFile] = []
    current: list[DiffHunk] = []
    size = 0
    for hunk in hunks:
        hunk_size = len(hunk.render()) + 1
        if current and size + hunk_size > room:
            pieces.append(cf.model_copy(update={"hunks": current}))
            current, size = [], 0
        current.append(hunk)
        size += hunk_size
    pieces.append(cf.model_copy(update={"hunks": current}))
    return pieces


def split_diff(pr_diff: PullRequestDiff, max_chars: int) -> tuple[list[PullRequestDiff], list[str]]:
    """Pack changed files into batches of at most max_chars rendered characters.

    Returns (batches, truncated_paths). A path is truncated only when a single
    diff line is larger than a whole batch.
    """
    batches: list[list[ChangedFile]] = []
    truncated: list[str] = []
    current: list[ChangedFile] = []
    size = 0
    for cf in pr_diff.files:
        for piece in _split_file(cf, max_chars):
            piece_size = len(format_file_diff(piece)) + 2
            if piece_size - 2 > max_chars and piece.path not in truncated:
                truncated.append(piece.path)
            if current and size + piece_size > max_chars:
                batches.append(current)
                current, size = [], 0
            current.append(piece)
            size += piece_size
    if current:
        batches.append(current)
    return [pr_diff.model_copy(update={"files": files}) for files in batches], truncated
