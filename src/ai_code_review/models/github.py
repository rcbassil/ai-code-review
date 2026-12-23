"""GitHub PR review payload and result models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ai_code_review.models.diff import DiffSide

ReviewEvent = Literal["APPROVE", "REQUEST_CHANGES", "COMMENT"]


class InlineCommentPayload(BaseModel):
    """Payload matching GitHub's Create a Review inline comment schema."""

    path: str
    line: int = Field(ge=1)
    side: DiffSide = "RIGHT"
    body: str
    start_line: int | None = Field(default=None, ge=1)
    start_side: DiffSide | None = None


class ReviewPayload(BaseModel):
    """Full pull request review submission payload."""

    commit_id: str | None = None
    event: ReviewEvent = "COMMENT"
    body: str
    comments: list[InlineCommentPayload] = Field(default_factory=list)


class PostedReviewResult(BaseModel):
    """Result returned after posting a review to GitHub."""

    posted: bool
    review_id: int | None = None
    html_url: str | None = None
    inline_comments_count: int = 0
    updated_comments_count: int = 0
    removed_comments_count: int = 0
    hidden_reviews_count: int = 0
    warning: str | None = None
    summary_only_findings_count: int = 0
    error: str | None = None
