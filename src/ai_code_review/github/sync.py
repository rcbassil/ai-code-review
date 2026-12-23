"""Match new inline comments against ones posted by earlier runs."""

from __future__ import annotations

import base64
import json
import re
from difflib import SequenceMatcher

from ai_code_review.models.findings import ReviewFinding
from ai_code_review.models.github import InlineCommentPayload

MARKER_RE = re.compile(r"<!-- ai-review-finding:([A-Za-z0-9+/=]+) -->")
LINE_TOLERANCE = 3
TITLE_SIMILARITY = 0.6


def finding_marker(finding: ReviewFinding) -> str:
    """Hidden tag that lets a later run recognize this comment."""
    data = json.dumps({"c": finding.category.value, "t": finding.title})
    return f"<!-- ai-review-finding:{base64.b64encode(data.encode()).decode()} -->"


def _read_marker(body: str) -> dict | None:
    matches = MARKER_RE.findall(body)
    if not matches:
        return None
    try:
        return json.loads(base64.b64decode(matches[-1]))
    except ValueError:
        return None


def has_marker(comment: dict) -> bool:
    return _read_marker(comment.get("body") or "") is not None


def is_own(item: dict, login: str) -> bool:
    """Only trust markers written by our own account, so others cannot mute findings."""
    return (item.get("user") or {}).get("login") == login


def plan_comment_sync(
    new: list[InlineCommentPayload], existing: list[dict]
) -> tuple[list[InlineCommentPayload], list[tuple[int, str]]]:
    """Return (comments to post, (comment_id, body) updates for existing ones).

    Outdated comments (no current line) are never matched, so a finding that
    survives a code change is posted again where it is visible.
    """
    pairs: list[tuple[int, float, int, int]] = []
    for i, comment in enumerate(new):
        marker = _read_marker(comment.body) or {}
        for j, old in enumerate(existing):
            old_marker = _read_marker(old.get("body") or "")
            line = old.get("line")
            if old_marker is None or line is None or old.get("in_reply_to_id"):
                continue
            if old.get("path") != comment.path or old.get("side", "RIGHT") != comment.side:
                continue
            distance = abs(line - comment.line)
            similarity = SequenceMatcher(
                None, marker.get("t", "").lower(), old_marker.get("t", "").lower()
            ).ratio()
            nearby = distance <= LINE_TOLERANCE and marker.get("c") == old_marker.get("c")
            if nearby or similarity >= TITLE_SIMILARITY:
                pairs.append((distance, -similarity, i, j))

    matched_new: set[int] = set()
    matched_old: set[int] = set()
    updates: list[tuple[int, str]] = []
    for _, _, i, j in sorted(pairs):
        if i in matched_new or j in matched_old:
            continue
        matched_new.add(i)
        matched_old.add(j)
        comment, old = new[i], existing[j]
        body = comment.body
        # An edit cannot move a comment, so a one-click suggestion would hit the wrong lines
        if (old.get("line"), old.get("start_line")) != (comment.line, comment.start_line):
            body = body.replace("```suggestion", "```")
        if body != old.get("body"):
            updates.append((old["id"], body))

    return [c for i, c in enumerate(new) if i not in matched_new], updates
