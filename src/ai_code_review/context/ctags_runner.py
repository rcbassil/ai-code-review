"""Universal Ctags runner for repository-wide symbol indexing."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

from ai_code_review.config import ContextConfig
from ai_code_review.models.context import CTagEntry


def _is_universal_ctags(ctags_bin: str) -> bool:
    try:
        proc = subprocess.run(
            [ctags_bin, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        combined = f"{proc.stdout}\n{proc.stderr}"
        return proc.returncode == 0 and "Universal Ctags" in combined
    except Exception:
        return False


def run_ctags(
    repo_root: Path,
    config: ContextConfig,
) -> tuple[list[CTagEntry], bool, float, str | None]:
    """Run Universal Ctags in JSON mode across the repository.

    Gracefully detects missing or BSD ctags and returns a warning instead of failing.
    Returns (entries, available, latency_ms, warning).
    """
    start = time.perf_counter()
    if not config.enable_ctags:
        return [], False, 0.0, None

    ctags_bin = shutil.which("universal-ctags") or shutil.which("ctags")
    if not ctags_bin:
        return (
            [],
            False,
            (time.perf_counter() - start) * 1000.0,
            (
                "Universal Ctags not found on PATH. Install with `brew install universal-ctags` "
                "or `apt-get install universal-ctags` for repo-wide symbol indexing."
            ),
        )

    if not _is_universal_ctags(ctags_bin):
        return (
            [],
            False,
            (time.perf_counter() - start) * 1000.0,
            (
                f"Found {ctags_bin}, but it is not Universal Ctags (likely BSD ctags). "
                "Install Universal Ctags (`brew install universal-ctags`) for JSON symbol indexing."
            ),
        )

    cmd = [
        ctags_bin,
        "-R",
        "--output-format=json",
        "--fields=+nKSStl",
        "--extras=+q",
        "-f",
        "-",
    ]
    for ignore in config.ignore_dirs:
        cmd.append(f"--exclude={ignore}")
    cmd.append(".")

    entries: list[CTagEntry] = []
    warning: str | None = None
    try:
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=config.ctags_timeout_seconds,
            check=False,
        )
        if proc.returncode != 0:
            warning = f"ctags exited with code {proc.returncode}: {proc.stderr.strip()[:250]}"

        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("_type") != "tag":
                continue
            path = str(obj.get("path", "")).lstrip("./")
            name = str(obj.get("name", ""))
            if not path or not name:
                continue
            entries.append(
                CTagEntry(
                    name=name,
                    path=path,
                    line=int(obj.get("line", 1)),
                    kind=str(obj.get("kind", "unknown")),
                    scope=obj.get("scope"),
                    scope_kind=obj.get("scopeKind"),
                    signature=obj.get("signature"),
                    language=obj.get("language"),
                    pattern=obj.get("pattern"),
                )
            )
            if len(entries) >= config.max_ctags_entries:
                break
    except subprocess.TimeoutExpired:
        warning = f"Universal Ctags timed out after {config.ctags_timeout_seconds}s."
    except Exception as exc:  # pragma: no cover - defensive fallback
        warning = f"Universal Ctags failed: {exc}"

    latency_ms = (time.perf_counter() - start) * 1000.0
    return entries, True, latency_ms, warning
