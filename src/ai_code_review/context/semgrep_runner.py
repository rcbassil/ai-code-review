"""Semgrep runner for static security and correctness analysis."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from ai_code_review.config import ContextConfig
from ai_code_review.models.context import SemgrepFinding


def _to_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str) and value:
        return [value]
    return []


def run_semgrep(
    repo_root: Path,
    target_paths: list[str],
    config: ContextConfig,
) -> tuple[list[SemgrepFinding], bool, float, str | None]:
    """Run Semgrep on changed files.

    Returns (findings, available, latency_ms, warning).
    """
    start = time.perf_counter()
    if not config.enable_semgrep:
        return [], False, 0.0, None

    semgrep_bin = shutil.which("semgrep")
    if not semgrep_bin:
        return (
            [],
            False,
            (time.perf_counter() - start) * 1000.0,
            ("semgrep binary not found on PATH; skipping Semgrep static analysis."),
        )

    existing_targets = [p for p in target_paths if (repo_root / p).is_file()]
    if not existing_targets:
        return [], True, (time.perf_counter() - start) * 1000.0, None

    cmd = [
        semgrep_bin,
        "scan",
        "--json",
        "--quiet",
        "--no-git-ignore",
    ]
    for cfg in config.semgrep_configs:
        cmd.extend(["--config", cfg])
    cmd.extend(existing_targets)

    # Isolate Semgrep settings/cache in a temp file so read-only HOME environments never crash
    env = os.environ.copy()
    env.setdefault("SEMGREP_SEND_METRICS", "off")
    warning: str | None = None
    findings: list[SemgrepFinding] = []

    try:
        with tempfile.TemporaryDirectory(prefix="ai_review_semgrep_") as tmpdir:
            env["SEMGREP_SETTINGS_FILE"] = str(Path(tmpdir) / "settings.yml")
            env["SEMGREP_VERSION_CACHE_PATH"] = str(Path(tmpdir) / "version")
            proc = subprocess.run(
                cmd,
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=config.semgrep_timeout_seconds,
                check=False,
            )

        if proc.stdout.strip():
            payload = json.loads(proc.stdout)
            for item in payload.get("results", []):
                extra = item.get("extra", {}) or {}
                metadata = extra.get("metadata", {}) or {}
                raw_path = str(item.get("path", "")).lstrip("./")
                start_line = int((item.get("start") or {}).get("line", 1))
                end_line = int((item.get("end") or {}).get("line", start_line))
                findings.append(
                    SemgrepFinding(
                        rule_id=str(item.get("check_id", "unknown")),
                        path=raw_path,
                        start_line=start_line,
                        end_line=end_line,
                        severity=str(extra.get("severity", "WARNING")),
                        message=str(extra.get("message", "")),
                        snippet=str(extra.get("lines", "")).strip(),
                        suggested_fix=extra.get("fix") or None,
                        category=metadata.get("category"),
                        cwe=_to_list(metadata.get("cwe")),
                        owasp=_to_list(metadata.get("owasp")),
                        confidence=metadata.get("confidence"),
                        references=_to_list(metadata.get("references")),
                    )
                )
            errors = payload.get("errors", [])
            if errors:
                warning = f"Semgrep reported {len(errors)} scan warning(s)/error(s)."
        elif proc.returncode not in (0, 1):
            stderr_msg = proc.stderr.strip()[:300]
            warning = f"Semgrep exited with code {proc.returncode}: {stderr_msg}"
    except subprocess.TimeoutExpired:
        warning = f"Semgrep timed out after {config.semgrep_timeout_seconds}s."
    except json.JSONDecodeError as exc:
        warning = f"Failed to parse Semgrep JSON output: {exc}"
    except Exception as exc:  # pragma: no cover - defensive fallback
        warning = f"Semgrep execution failed: {exc}"

    latency_ms = (time.perf_counter() - start) * 1000.0
    return findings, True, latency_ms, warning
