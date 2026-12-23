# Graph Aware Code Review

A modular, Python-based multi-agent AI code review component for GitHub pull requests (similar to Claude Code Review), managed with **`uv`**.

## What It Does

`ai-code-review` reviews a code change and reports the problems it finds. Point it at a GitHub pull request or a local git diff and it:

1. **Gathers context** about the change: static analysis hits on the changed files, the functions and classes the diff touches, and how they connect to the rest of the repository (callers, callees, imports).
2. **Runs four specialist LLM agents in parallel**, each looking for one kind of problem: logic bugs, performance, security, and architecture.
3. **Removes duplicates and noise**, first with deterministic rules and then with a final critic agent that drops false positives and nitpicks.
4. **Reports the results**. On a pull request, findings become inline comments, with one-click suggested fixes where possible, plus a summary with token, cost, and latency metrics. On a local diff, they are printed in the terminal and can be saved as JSON or Markdown.

You can run it as a CLI (`ai-review`) or as a GitHub Action, with any model that LiteLLM supports. By default it posts its review as a comment, so it neither approves a pull request nor blocks it.

## Demo

### Review summary and metrics

![Review summary with a metrics dashboard showing tokens, cost, wall time and the findings funnel](docs/demo1.png)

![Per-agent breakdown of model, latency, tokens, cost and findings, followed by context pipeline statistics](docs/demo2.png)

### Inline comments with suggested fixes

**Security:** SQL injection

![Inline comment flagging SQL injection, with a suggested parameterized query](docs/demo3.png)

**Architecture:** circular import

![Inline comment flagging a circular import found through the code graph, with a suggested change](docs/demo5.png)

## Architecture

![ai-code-review architecture: context pipeline, four parallel specialist agents, deduplication and filtering, and GitHub PR output](docs/architecture.drawio.svg)

The diagram source is [`docs/architecture.drawio`](docs/architecture.drawio).

<details>
<summary>Text version</summary>

```text
GitHub PR / Local Git Diff
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ Context Pipeline                                         │
│  • Semgrep         (static security & correctness hits)  │
│  • Tree-sitter     (AST symbols, calls, loops, imports)  │
│  • Universal Ctags (repo-wide symbol index)              │
│  • NetworkX        (call graph, blast radius, cycles)    │
└──────────────────────────┬───────────────────────────────┘
                           │ tailored context slices
        ┌──────────────────┼──────────────────┬───────────────────┐
        ▼                  ▼                  ▼                   ▼
  Logic Agent      Performance Agent    Security Agent    Architectural Agent
        └──────────────────┴──────────────────┴───────────────────┘
                           │ (parallel via asyncio.gather)
                           ▼
             Deterministic Deduplication
                           │ (line range + rule ID + fix + text similarity)
                           ▼
                Final Filter & Critic Agent
                           │ (drop noise, semantic merge, refine fixes)
                           ▼
      GitHub PR Inline Comments + Suggestion Blocks + Metrics Dashboard
```

</details>

## Context Sent to Each Agent

Each specialist agent receives a tailored, budgeted context slice built by [`ContextBuilder.slice_for_agent`](src/ai_code_review/context/builder.py) (along with PR title and description capped at `1,500` chars). Per-section truncation caps are derived from `context.max_context_chars_per_agent` (default `28,000` chars):

- **Diff (with line numbers):** `55%`
- **Semgrep static analysis:** `15%`
- **Tree-sitter AST context:** `15%`
- **Universal Ctags index:** `8%`
- **NetworkX code graph:** `12%`

| Agent | Diff | Semgrep | Tree-sitter AST | Universal Ctags | NetworkX Code Graph |
| --- | --- | --- | --- | --- | --- |
| **Logic Agent** (`logic_agent`) | Full numbered diff (up to budget) | **All** findings on changed files (up to 25) | Touched symbols with line spans, `async`, `complexity`, `max_loop_depth`, `AWAIT_IN_LOOP`, and **outgoing `calls`** (up to 12/symbol) | Symbols in changed files (up to 35) | Graph stats, **impacted callers**, **direct/transitive callees**, and **high-risk hotspots** |
| **Performance Agent** (`performance_agent`) | Full numbered diff (up to budget) | **Filtered to performance keywords** (`perf`, `complexity`, `loop`, `n+1`, `regex`, `redos`, `alloc`) | Touched symbols with loop/async flags plus **`perf cue`** (`loop_depth` and `calls` for symbols with loops or `await`-in-loop) | Symbols in changed files (up to 35) | Graph stats, **impacted callers**, **direct/transitive callees**, and **high-risk hotspots** |
| **Security Agent** (`security_agent`) | Full numbered diff (up to budget) | **Filtered to security hits** (CWE/OWASP metadata or security keywords; falls back to first 10 findings if none match) | Touched symbols with line spans, flags, and **outgoing `calls`** (up to 12/symbol) | Symbols in changed files (up to 35) | Graph stats, **impacted callers**, and **direct/transitive callees** (no hotspots/cycles/coupling) |
| **Architectural Agent** (`architectural_agent`) | Full numbered diff (up to budget) | **All** findings on changed files (up to 25) | Touched symbols (no per-symbol `calls` list) **plus file `imports`** for parsed files (changed + 1-hop neighbors, up to 15/file) | Changed-file symbols (up to 40) **plus cross-repo symbols** from other files (up to 40) | Graph stats, **impacted callers**, **high-risk hotspots**, **circular file dependencies**, **file coupling (`fan_in`/`fan_out`)**, and **top PageRank hubs** |
| **Filter & Critic Agent** (`filter_agent`) | Only diff hunks for files that have candidate findings (capped at `18,000` chars) | Summary count only (`Semgrep hits on PR: N`) | Not sent directly (findings carry their own evidence) | Not sent directly | Summary counts only (graph cycles & impacted callers) + all deduplicated candidate findings with `id`, location, severity, confidence, agents, comment, evidence, and suggested fix |

> **Note:** In `ContextBuilder`, Semgrep runs only on changed files, Tree-sitter runs on changed files + targeted 1-hop neighbors (`expand_neighbor_files`), and Universal Ctags indexes the repository (when installed).

## Key Features

- **4 parallel specialist agents**: Logic, Performance, Security, and Architectural agents run concurrently via `asyncio.gather`, once per diff batch.
- **Balanced accuracy & performance context pipeline**:
  - Runs **Semgrep**, **Tree-sitter**, and **Universal Ctags** concurrently via a thread pool (`parallelize_analyzers: true`).
  - Parses **changed files + targeted 1-hop neighbor files** (direct imports + candidate callers found via `rg`/bounded regex scan, capped by `max_neighbor_files`) with **Tree-sitter** so **NetworkX** catches real incoming callers, blast radius, and import cycles without paying the cost of parsing an entire monorepo.
  - Combines that with **Universal Ctags** for fast repo-wide symbol definitions and **NetworkX** centrality/coupling metrics.
- **Two-stage deduplication & filtering**:
  1. Zero-token deterministic deduplication (same file/side, nearby lines, shared Semgrep rule, identical suggested fix, or token/title similarity).
  2. AI **Filter & Critic Agent** that drops false positives/nitpicks, merges remaining semantic duplicates, validates suggested fixes, and explains each decision.
- **Pydantic v2 schemas everywhere**: Diff models, context models, findings, filter reports, GitHub payloads, config, and metrics.
- **LiteLLM routing**: Route all agents (or each agent individually!) to Anthropic, OpenAI, Google Gemini, AWS Bedrock, Azure, Ollama, or any LiteLLM-compatible provider with fallbacks, retries, and JSON schema repair retries.
- **Inline GitHub comments with suggested fixes**: Validates exact `path`, `line`, `side` (`RIGHT`/`LEFT`), and multi-line ranges against diff hunks; emits native GitHub ````suggestion` blocks; rolls out-of-diff findings into the review summary instead of failing with HTTP 422.
- **Full metrics & telemetry**: Per-call and per-agent tokens (prompt, completion, cached, reasoning), estimated USD cost (via `litellm.completion_cost`), latency, parallel speedup ratio, retries/errors, context build stats, and findings funnel.

## Prerequisites

- Python `>=3.12` and [`uv`](https://docs.astral.sh/uv/)
- Optional external analyzers (gracefully skipped with warnings if absent):
  - **Semgrep**: `brew install semgrep` or `pip install semgrep`
  - **Universal Ctags**: `brew install universal-ctags` (macOS) or `sudo apt-get install universal-ctags` (Ubuntu). Note that macOS ships BSD `/usr/bin/ctags`, which this tool automatically detects and warns about.

## Quickstart

```bash
uv sync
```

### Run locally (no API key required — mock mode)

```bash
uv run ai-review review-local --repo . --diff-file path/to/changes.diff --mock-llm
```

### Run locally against a real LLM via LiteLLM

```bash
export ANTHROPIC_API_KEY="your-key"
uv run ai-review review-local --repo . --base main --head HEAD --model anthropic/claude-sonnet-5-5 \
  --output-json review-report.json --output-markdown review-summary.md
```

### Run against a GitHub PR

```bash
export GITHUB_TOKEN="ghp_..."
export ANTHROPIC_API_KEY="your-key"
uv run ai-review review-pr --repo-slug owner/repo --pr 42 --repo-root . --config config.example.yaml
```

Add `--dry-run` to preview the generated inline comments and metrics dashboard without posting to GitHub.

### GitHub Actions (on every PR to `main`)

This repo includes a reusable composite action at [`action.yml`](action.yml) and a workflow at [`.github/workflows/ai-code-review.yml`](.github/workflows/ai-code-review.yml) that runs on every non-draft pull request targeting `main`.

Add this workflow to your repository as `.github/workflows/ai-code-review.yml`:

```yaml
name: Graph Aware Code Review

on:
  pull_request:
    branches: [main]
    types: [opened, synchronize, reopened, ready_for_review]

permissions:
  contents: read
  pull-requests: write

jobs:
  ai-review:
    if: >-
      github.event.pull_request.draft == false &&
      github.event.pull_request.head.repo.full_name == github.repository &&
      github.actor != 'dependabot[bot]'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - uses: rcbassil/ai-code-review@<version>
        with:
          repo-root: .
          model: ${{ vars.AI_REVIEW_MODEL }}
          github-token: ${{ secrets.GITHUB_TOKEN }}
          anthropic-api-key: ${{ secrets.ANTHROPIC_API_KEY }}
          openai-api-key: ${{ secrets.OPENAI_API_KEY }}
          gemini-api-key: ${{ secrets.GEMINI_API_KEY }}
```

Required secrets in the target repository (**Settings → Secrets and variables → Actions**):
- At least one LLM provider key matching your model (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or `GEMINI_API_KEY`).
- Optional variable `AI_REVIEW_MODEL` to override the default model without editing the workflow.

Model precedence: the `model` input (or `AI_REVIEW_MODEL`), then `models.default` in your config file, then the built-in default.

## Before you use it

- **Your code leaves your repository.** The diff, related symbol and file names, and static analysis results are sent to the model provider you configure. Check that this is allowed for your code.
- **You pay for the model calls.** Each run uses your provider key, and large diffs take more calls.
- **The action runs with your keys.** Replace `<version>` in the examples with a tag from the [releases page](https://github.com/rcbassil/ai-code-review/releases), so new versions reach you only when you change it. Tags can be moved, so pin a commit SHA if you need a guarantee.
- **AI reviews miss things and can be wrong.** Treat them as an addition to human review.

## API keys when sharing this action

The action holds no keys. It runs inside the calling repository's workflow and uses only the secrets that workflow passes in, so people who use it pay with their own keys and cannot read yours.

To protect the keys in your own repository:

- Keep the fork check in the job's `if:`. GitHub does not give secrets to `pull_request` runs from forks.
- Never switch the trigger to `pull_request_target` while checking out and running PR code.
- Run the reviewer from a trusted ref, not from the PR branch (see [the workflow](.github/workflows/ai-code-review.yml)).
- Anyone with **write** access can edit a workflow on a branch and read repository secrets. To prevent that, move the keys into an environment with required reviewers and add `environment:` to the job. Availability on private repositories depends on your GitHub plan.
- Set a spending limit on each provider key.

## Incomplete reviews

The run exits with code `1`, and the review is marked **incomplete**, if any agent fails or part of the diff was not reviewed. It also exits `1` if the review cannot be posted. An incomplete review never approves a pull request.

## Large diffs

The diff is split into batches that fit each agent's budget, and all four specialists review every batch. Cost and run time grow with the number of batches. `context.max_diff_batches` (default `20`) caps it, and anything beyond the cap is listed as not reviewed. `litellm.max_concurrency` (default `4`) limits parallel model calls.

## Reruns

`github.rerun_mode` controls what a later run does with the earlier review.

| Mode | Behavior |
| --- | --- |
| `replace` (default) | Posts a fresh review, then deletes the old inline comments and hides the old summaries as outdated. GitHub does not allow deleting a submitted review. |
| `update` | Edits the existing summary and matching inline comments, and posts only new findings. Comments for findings that no longer appear stay in place. |

To use `update`, pass a config file to the action with `config:` containing:

```yaml
github:
  rerun_mode: update
```

Safeguards in `replace` mode:

- The new review is posted before anything is removed.
- If the run is incomplete, nothing is removed, and only findings not already on the pull request are added.
- Comments with replies are kept.
- Only the bot's own comments carrying its hidden marker are deleted. Comments posted by versions without the marker must be removed by hand.
- A finding the model does not report again is removed, even if the problem is still there.

Set `github.update_existing_summary: false` to leave earlier reviews untouched and always post a new one.

## Logs

Every run logs one line per finding: what each agent found, what deduplication merged and by which rule, and whether the filter kept, merged or dropped it. The JSON report lists the same outcomes under `filter_decisions`.

```text
[found] 3f9a1c2b7d security_agent app/db.py:12 severity=critical confidence=0.95
[dedup] 8b21e0f4aa merged into 3f9a1c2b7d rule=identical_suggested_fix
[filter] 3f9a1c2b7d keep app/db.py:12 severity=critical rule=filter_agent
```

Decision logs need a release newer than the first one. For titles, evidence and the filter's reasons, set `log_level: debug` in your config file, or set the variable on the action step:

```yaml
      - uses: rcbassil/ai-code-review@<version>
        env:
          AI_REVIEW_LOG_LEVEL: debug
```

Debug logs can quote your code and describe unfixed vulnerabilities. In a public repository, others can read Actions logs. The JSON report, uploaded as a workflow artifact, includes this detail at either level.

## Development

```bash
uv run pytest
uv run ruff check src tests
```

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE).
