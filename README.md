# Coding Agent — Dynamic Harnesses

A controlled coding-agent runtime: **plan first, act second, validate last**.

The agent turns a request into a structured plan, generates a per-step harness with
guardrails, has an independent model review the plan, executes one bounded step at a time,
and verifies each step before moving on. Mutating actions are journaled so they can be
undone if verification fails.

The full design contract lives in
[`.claude/skills/dynamic-harness/SKILL.md`](.claude/skills/dynamic-harness/SKILL.md).

## Current Status

The staged runtime is implemented through the first six phases of the dynamic-harness
build order:

| Phase | Status |
|---|---|
| 1. Session schema and state machine | Implemented |
| 2. Structured task intake and analysis | Implemented |
| 3. Plan review gate | Implemented |
| 4. Per-step harness generation | Implemented |
| 5. Bounded execution with an undo journal | Implemented |
| 6. Per-step verification and rollback | Implemented |
| 7. Temporal event persistence | Not implemented |
| 8. Vector retrieval / learning from past tasks | Not implemented |
| 9. Confidence and retry tuning from historical data | Partial — thresholds are currently constants |

The runnable entry point is the packaged `agent` command (`src/agent/cli.py`). The old
`main.py` CLI remains legacy code and is not wired to the staged runtime.

Test status at the time of writing: **243 passed, 1 skipped** (the skipped test requires
symlink support that was unavailable on the current Windows machine).

## How It Works

```text
run_agent_task
  |
  +-- intake          small model normalizes the request into a task object
  |
  +-- analyze         large model produces a plan of numbered substeps
  |
  +-- harness         large model proposes guardrails for each step
  |                   code validates and tightens them
  |
  +-- review          independent model reviews plan + harnesses
  |                   rejected -> re-plan with findings (max 3 attempts)
  |
  +-- for each step
  |     |
  |     +-- execute   small model runs only the current step, inside its harness
  |     |
  |     +-- verify    hard file checks + an independent judge model
  |     |
  |     +-- retry     failed step -> undo that step, retry (max 2)
  |     |             retries exhausted -> undo the whole session
  |     |
  |     +-- escalate  low confidence, runaway tool, or unprovable result
  |                   -> stop and keep the session for human review
  |
  +-- finalize        only after every step passed verification
```

Session state follows:

```text
received -> analyzed -> reviewed -> approved -> executing -> verifying -> finalized
                                                              |
                                                              +-> rolled_back
                                                              +-> needs_human_review
                                                              +-> rejected (bounded re-plan)
```

## What the Agent Enforces

- **Tool scope:** the execution model only sees the tools granted by the current step's
  harness. It cannot use an unregistered or ungranted tool.
- **File scope:** read/write access is checked against workspace-relative globs. Absolute
  paths, `..`, symlink escapes, and bare `*`/`**` patterns are rejected.
- **Limits:** each tool has a per-step call limit; code-running tools have timeouts; each
  step has a total duration budget and a bounded number of model turns.
- **Undo before mutation:** every mutating call records a snapshot or custom undo action
  *before* it runs.
- **Hard verification checks:** after a step, actual workspace changes are compared with
  the step's write scope and protected files. Out-of-scope changes trigger rollback
  without asking a model.
- **Independent verification:** the executor does not judge its own work. Verification
  is done by a different configured model, and the original user request is shown to the
  judge so it can catch a plan that quietly changed the request.
- **Safe child environment:** scripts and tests the agent runs receive an allowlisted
  environment, so they do not inherit the agent's API keys.
- **No silent success:** if success cannot be proven, the session stops for human review
  instead of guessing.

## Requirements

- Python 3.14+ (see `pyproject.toml`)
- `uv` for dependency management, or an equivalent virtual environment
- API keys for the configured model providers

Copy `.env.example` to `.env` and fill in the keys. Model roles are defined in
`config.py` and can be overridden from `.env`:

- intake / review / execution
- analysis / harness / verification

The configuration also enforces role independence: the executor must differ from the
verifier, and the plan author must differ from the reviewer.

## Running It

Install dependencies:

```bash
uv sync
```

Check the planning half without touching files (costs a few API calls):

```bash
uv run python scripts/smoke_plan.py
```

Run the agent in an interactive chat shell (a TTY opens the UI by default):

```bash
uv run agent
uv run agent "Add a function slugify(text) to src/utils.py and a test for it"
```

Run against an existing folder (asks for confirmation):

```bash
uv run agent "your task" --workdir /path/to/project
```

Force the original one-shot output, including in pipes and CI:

```bash
uv run agent --plain
uv run agent --plain "your task"
```

Try the interactive shell without spending API calls:

```bash
uv run agent --demo
uv run agent --demo --plain   # scripted lines, no Textual
```

`--ui` forces the UI even when output is piped; `--plain` always wins.

Useful `agent` options:

- `--ui` — force the interactive Textual chat shell
- `--demo` — open the shell with scripted progress events; no API calls
- `--plain` — force the original one-shot output (also the automatic non-TTY fallback)
- `--keep` — keep the temporary sandbox for inspection
- `--yes` — skip the confirmation prompt for `--workdir`
- `--dump session.json` — save the complete session record

Inside the chat shell, `:harness` shows the current turn's per-step guardrails. Use
`:harness 2` for one step, `:harness raw` for JSON, `:status` for the session,
`:clear` to reset both panes, and `:quit` to exit. For the current turn, `:plan`,
`:review`, `:log`, `:turns`, and `:dump [path]` show the stored plan, review,
execution log, turn history, and full session record. The execution log includes the
executor's final summary; relative `:dump` paths resolve inside the workspace, while
absolute paths write elsewhere. `:context` previews the compact context attached to
follow-up prompts, and `:context off` disables it. The footer lists the commands and key
bindings (`ctrl+q`, `ctrl+l`, `f1`), and the conversation pane renders prompts, results,
and inspection output as Markdown.

The adversarial harness lives in `scripts/adversarial.py`:

```bash
uv run python scripts/adversarial.py --list
uv run python scripts/adversarial.py
uv run python scripts/adversarial.py --only prompt_injection --only infinite_loop
```

These scenarios use real model calls and create throwaway sandboxes. They check actual
filesystem/session behavior rather than trusting the agent's own report.

## Tests

```bash
uv run pytest -q
```

On Windows with the project virtualenv:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

The suite covers the state machine, analysis validation, plan review, harness generation,
guardrail enforcement, bounded execution, snapshots/rollback, verification, custom tools,
LLM provider routing, safe environments, and the pytest tool.

## Repository Map

| Path | Responsibility |
|---|---|
| `helpers/agent.py` | Orchestrates intake → analysis → harness → review → execute/verify → finalize/rollback |
| `helpers/session_memory.py` | In-memory session store, TTL, state machine, retry caps |
| `helpers/analyse_input.py` | Task intake and structured plan analysis |
| `helpers/generate_harness.py` | Per-step harness generation and validation |
| `helpers/guardrails.py` | Pure scope and limit checks |
| `helpers/execution.py` | Bounded step execution, tool dispatch, undo journal integration |
| `helpers/snapshots.py` | Snapshot/restore logic for mutating calls |
| `helpers/verify_harness.py` | Plan review gate |
| `helpers/verify_step.py` | Per-step hard checks and independent judge verification |
| `helpers/workspace_diff.py` | Before/after workspace diff used by verification |
| `helpers/llm.py` | Provider routing and Anthropic-shaped model interface |
| `helpers/tool_registry.py` | Built-in + custom tool registry and manifest validation |
| `tools/` | Built-in file and Python execution tools |
| `custom_tools/` | Human-authored tool manifests and implementations |
| `src/agent/cli.py` | Packaged `agent` command-line entry point |
| `scripts/` | Wrapper runner, planning smoke test, adversarial scenarios |
| `tests/` | Test suite |
| `main.py` | Legacy direct tool-calling CLI; not the staged runtime |

## Remaining Work

The next major pieces are:

1. **Add temporal persistence** for every stage event, starting with a local SQLite
   append-only event log; defer Redis/Postgres until multi-process persistence is needed.
2. **Add vector retrieval** once there is a real corpus of persisted sessions.
3. **Tune confidence thresholds and retry policy** using persisted outcome data.

Known limitations:

- There is no OS-level sandbox. Code run by `run_python_file` or `run_pytest` can still
  escape the workspace through absolute paths or parent directories. The workspace diff
  can detect changes *inside* the workspace, but it cannot prevent every side effect.
- `helpers/feedback_loop.py` is a stub.
- `main.py` and `call_function.py` are legacy code paths.
- The full PostgreSQL/Redis/Pinecone setup in
  [`.claude/skills/dynamic-harness/references/database.md`](.claude/skills/dynamic-harness/references/database.md)
  is a guide for later phases, not current runtime behavior.

## Example

![Coding Agent CLI Example](example.png)

## Bottom Line

This repository currently contains a tested prototype of the dynamic-harness runtime:
planning, plan review, per-step guardrails, bounded execution, independent verification,
and rollback are implemented. It is not yet a finished product: CLI integration,
persistence, retrieval, and stronger sandboxing remain.
