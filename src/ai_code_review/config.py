"""Configuration models and loader for ai-code-review."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from ai_code_review.models.findings import Severity


class AgentModelsConfig(BaseModel):
    """Per-agent LiteLLM model routing configuration."""

    default: str = "anthropic/claude-sonnet-5-5"
    logic: str | None = None
    performance: str | None = None
    security: str | None = None
    architectural: str | None = None
    filter: str | None = None
    fallbacks: list[str] = Field(default_factory=list)

    def model_for(self, agent_key: str) -> str:
        specific = getattr(self, agent_key, None)
        return specific or self.default


class LiteLLMConfig(BaseModel):
    """LiteLLM execution settings."""

    api_base: str | None = None
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=16384, ge=256)
    timeout_seconds: float = Field(default=90.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0, le=6)
    json_repair_attempts: int = Field(default=1, ge=0, le=3)
    drop_params: bool = True
    mock_mode: bool = False
    max_concurrency: int = Field(default=4, ge=1, le=32)


class ContextConfig(BaseModel):
    """Settings for Semgrep, Tree-sitter, Universal Ctags, and NetworkX context building."""

    enable_semgrep: bool = True
    semgrep_configs: list[str] = Field(default_factory=lambda: ["p/default"])
    semgrep_timeout_seconds: int = Field(default=60, ge=5)
    enable_tree_sitter: bool = True
    enable_ctags: bool = True
    ctags_timeout_seconds: int = Field(default=30, ge=5)
    enable_graph: bool = True
    graph_max_hops: int = Field(default=2, ge=1, le=5)
    parallelize_analyzers: bool = True
    expand_neighbor_files: bool = True
    max_neighbor_files: int = Field(default=40, ge=0, le=200)
    max_context_chars_per_agent: int = Field(default=28_000, ge=4_000)
    max_ctags_entries: int = Field(default=5_000, ge=100)
    max_diff_batches: int = Field(default=20, ge=1, le=200)
    ignore_dirs: list[str] = Field(
        default_factory=lambda: [
            ".git",
            ".venv",
            "venv",
            "node_modules",
            "__pycache__",
            "dist",
            "build",
            ".pytest_cache",
            ".ruff_cache",
            ".mypy_cache",
            "coverage",
        ]
    )


class DedupeConfig(BaseModel):
    """Deterministic deduplication settings."""

    enabled: bool = True
    line_tolerance: int = Field(default=3, ge=0, le=25)
    similarity_threshold: float = Field(default=0.45, ge=0.0, le=1.0)


class FilterConfig(BaseModel):
    """Final Filter & Critic Agent settings."""

    enabled: bool = True
    min_severity: Severity = Severity.LOW
    min_confidence: float = Field(default=0.55, ge=0.0, le=1.0)
    max_final_findings: int = Field(default=25, ge=1, le=200)


class GitHubConfig(BaseModel):
    """GitHub API review posting settings."""

    api_url: str = "https://api.github.com"
    token: str | None = None
    repository: str | None = None
    pr_number: int | None = None
    review_event: Literal["COMMENT", "APPROVE", "REQUEST_CHANGES"] = "COMMENT"
    include_out_of_diff_in_summary: bool = True
    # False leaves earlier reviews alone and always posts a new one
    update_existing_summary: bool = True
    # How a rerun treats the earlier review: replace it, or edit it in place
    rerun_mode: Literal["replace", "update"] = "replace"
    bot_login: str | None = None
    dry_run: bool = False
    request_timeout_seconds: float = 30.0


class ReviewConfig(BaseModel):
    """Root configuration model for an AI code review run."""

    # debug also logs titles, evidence and reasons, which can quote code
    log_level: Literal["info", "debug"] = "info"
    models: AgentModelsConfig = Field(default_factory=AgentModelsConfig)
    litellm: LiteLLMConfig = Field(default_factory=LiteLLMConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    dedupe: DedupeConfig = Field(default_factory=DedupeConfig)
    filter: FilterConfig = Field(default_factory=FilterConfig)
    github: GitHubConfig = Field(default_factory=GitHubConfig)
    ignored_file_patterns: list[str] = Field(
        default_factory=lambda: [
            "*.lock",
            "uv.lock",
            "package-lock.json",
            "yarn.lock",
            "pnpm-lock.yaml",
            "*.min.js",
            "*.min.css",
            "*.svg",
            "*.png",
            "*.jpg",
            "*.jpeg",
            "*.gif",
            "*.ico",
            "*.pdf",
            "*.snap",
        ]
    )


def load_config(config_path: str | Path | None = None) -> ReviewConfig:
    """Load ReviewConfig from optional YAML file plus standard environment variables."""
    raw: dict = {}
    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if loaded:
            raw = loaded

    config = ReviewConfig.model_validate(raw)

    # Environment variables; AI_REVIEW_MODEL, when non-empty, overrides the config file
    if env_model := os.getenv("AI_REVIEW_MODEL"):
        config.models.default = env_model
    env_level = os.getenv("AI_REVIEW_LOG_LEVEL", "").lower()
    if env_level in ("info", "debug"):
        config.log_level = env_level
    if env_api_base := os.getenv("AI_REVIEW_API_BASE"):
        config.litellm.api_base = env_api_base
    if not config.github.token:
        config.github.token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    if not config.github.repository:
        config.github.repository = os.getenv("GITHUB_REPOSITORY")
    if config.github.pr_number is None and (env_pr := os.getenv("GITHUB_PR_NUMBER")):
        with contextlib.suppress(ValueError):
            config.github.pr_number = int(env_pr)
    if env_api_url := os.getenv("GITHUB_API_URL"):
        config.github.api_url = env_api_url.rstrip("/")

    return config
