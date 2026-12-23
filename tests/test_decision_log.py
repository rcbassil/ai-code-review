"""Tests for the finding decision log."""

from __future__ import annotations

import logging
from pathlib import Path

from ai_code_review.config import ReviewConfig
from ai_code_review.context.diff_parser import parse_unified_diff
from ai_code_review.llm.mock import MockLLMClient
from ai_code_review.models.findings import FilterDecision, FilterDecisionType, FilterReport
from ai_code_review.pipeline.orchestrator import ReviewPipeline

DIFF = "diff --git a/a.py b/a.py\n--- /dev/null\n+++ b/a.py\n@@ -0,0 +1 @@\n+secret_value = 1\n"


class DroppingClient(MockLLMClient):
    async def structured_completion(self, **kwargs):
        result, calls = await super().structured_completion(**kwargs)
        if isinstance(result, FilterReport):
            result.decisions = [
                FilterDecision(
                    finding_id=d.finding_id,
                    decision=FilterDecisionType.DROP,
                    rationale="Speculative.\n::error::injected",
                )
                for d in result.decisions
            ]
        return result, calls


async def _run(tmp_path: Path):
    cfg = ReviewConfig()
    cfg.context.enable_semgrep = False
    cfg.context.enable_ctags = False
    pipeline = ReviewPipeline(cfg, llm_client=DroppingClient())
    return await pipeline.run(tmp_path, parse_unified_diff(DIFF))


async def test_dropped_findings_keep_their_reason(tmp_path: Path) -> None:
    result = await _run(tmp_path)

    assert not result.final_findings
    assert result.filter_decisions
    assert all(d.outcome == "drop" and d.rule == "filter_agent" for d in result.filter_decisions)
    assert result.filter_decisions[0].reason.startswith("Speculative.")


async def test_info_log_has_no_free_text(tmp_path: Path, caplog) -> None:
    caplog.set_level(logging.INFO, logger="ai_code_review")
    await _run(tmp_path)

    assert "[found]" in caplog.text and "[filter]" in caplog.text
    assert "Speculative" not in caplog.text
    assert "secret_value" not in caplog.text


async def test_debug_log_keeps_model_text_on_one_line(tmp_path: Path, caplog) -> None:
    caplog.set_level(logging.DEBUG, logger="ai_code_review")
    await _run(tmp_path)

    assert "Speculative. ::error::injected" in caplog.text
    assert not any(line.lstrip().startswith("::") for line in caplog.text.splitlines())
