"""Command-line entry point for the staged coding agent.

    agent                              # demo task in a fresh throwaway sandbox
    agent "your task" --keep           # your own task, keep the sandbox to inspect
    agent "task" --workdir PATH        # run on a real folder (asks to confirm)
    agent "task" --dump session.json   # save everything the agent recorded
    agent                              # in a terminal: interactive chat, follow-up prompts
    agent --plain "task"               # force the one-shot output (also used for pipes/CI)
    agent --demo                       # scripted progress, no API calls

The agent can only touch files inside the working folder, within each step's harness. Use
the default sandbox first. Costs real API calls (about 3 planning calls + 2 per step + 1
verification per step).
"""
import argparse
import json
import logging
import os
import shutil
import sys
import tempfile

# The runtime (config.py, helpers/, tools/) lives at the repository root. An editable
# install points this file at src/agent/cli.py, so walking up two levels finds it.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import config  # noqa: E402  (loads .env)
from helpers.agent import run_agent_task  # noqa: E402
from helpers.llm import LLMError, ROLES, check_role_independence, make_client, missing_keys  # noqa: E402
from helpers.session_memory import SessionMemory  # noqa: E402

DEFAULT_PROMPT = (
    "Add a function slugify(text) to src/utils.py that lowercases text and replaces spaces "
    "with hyphens, and add a unit test for it in tests/test_utils.py."
)
SEED_FILES = {
    "README.md": "# Sandbox project\n",
    "src/utils.py": "def add(a, b):\n    return a + b\n",
    "tests/test_utils.py": "from src.utils import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n",
}


def seed(path):
    for rel, content in SEED_FILES.items():
        full = os.path.join(path, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)


def listing(path, show_content):
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames[:] = [d for d in dirnames if d not in {".git", "__pycache__", ".venv"}]
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, path)
            print(f"  {rel}")
            if show_content:
                with open(full, encoding="utf-8", errors="replace") as f:
                    print("    | " + f.read().rstrip().replace("\n", "\n    | "))


def _launch_ui(workspace, client, memory, initial_prompt, demo):
    """Lazy import so plain mode never pays for Textual."""
    from agent.tui.runner import run_ui

    return run_ui(
        workspace,
        client=client,
        memory=memory,
        demo=demo,
        initial_prompt=initial_prompt,
    )


def _report_result(result, memory, workdir, sandbox, dump):
    sid = result["session_id"]

    print("=" * 8, "RESULT", "=" * 8)
    print("status:", result["status"], "| session state:", memory.get_state(sid).value)
    if result.get("reason"):
        print("reason:", result["reason"])
    for step_id, info in (result.get("steps") or {}).items():
        verdict = info.get("verification") or {}
        print(f"step {step_id}: attempts={info['attempts']} verified={verdict.get('verified')} "
              f"next_action={verdict.get('next_action')} confidence={verdict.get('confidence')}")
        for finding in verdict.get("findings", []):
            print("   finding:", finding)

    print("\n" + "=" * 8, "WHAT THE EXECUTOR DID", "=" * 8)
    for step_id, log in (memory.get(f"session:{sid}:execution_log") or {}).items():
        print(f"step {step_id}: {log['status']} ({log['duration_seconds']}s, {log['violations']} blocked calls, "
              f"mode={log['validation_mode']})")
        for call in log["tool_calls"]:
            print(f"   {call['tool']} {json.dumps(call['args'])[:100]} -> {call['blocked'] or call['result'][:70]!r}")
        print("   changed:", log["changed_files"])

    print("\n" + "=" * 8, "WORKSPACE NOW", "=" * 8)
    listing(workdir, show_content=sandbox is not None)

    if dump:
        with open(dump, "w", encoding="utf-8") as f:
            json.dump(memory.get_session(sid), f, indent=2, default=str)
        print("\nfull session record written to", dump)


def _run_demo_plain(args):
    """Non-TTY demo: show the same scripted status lines without starting Textual."""
    from agent.tui.demo import demo_events, demo_result

    prompt = args.prompt or DEFAULT_PROMPT
    print(f"Workspace: {args.workdir or '(demo, nothing is written)'}\nTask: {prompt}\n")
    print("Demo mode: scripted progress, no API calls.\n")
    for event in demo_events():
        print(f"  [{event.status:5}] {event.message}")

    result = demo_result()
    print("\n" + "=" * 8, "RESULT", "=" * 8)
    print("status:", result["status"], "| session:", result["session_id"])
    for step_id, info in sorted(result["steps"].items()):
        verdict = info["verification"]
        print(f"step {step_id}: attempts={info['attempts']} verified={verdict['verified']} "
              f"next_action={verdict['next_action']} confidence={verdict['confidence']}")


def _is_interactive() -> bool:
    """True only when both ends are a real terminal (pipes and CI stay plain)."""
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (AttributeError, OSError):
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="agent",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("prompt", nargs="?", default=None,
                    help="task to run (default: the built-in slugify example)")
    ap.add_argument("--workdir", help="existing folder to work in (default: a new seeded sandbox)")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation for --workdir")
    ap.add_argument("--keep", action="store_true", help="keep the sandbox folder afterwards")
    ap.add_argument("--dump", help="write the full session record to this JSON file")
    ap.add_argument("--ui", action="store_true", help="open the interactive Textual chat UI")
    ap.add_argument("--plain", action="store_true", help="force the original one-shot plain output")
    ap.add_argument("--demo", action="store_true",
                    help="scripted progress for trying the UI; makes no API calls")
    args = ap.parse_args(argv)
    if args.ui and args.plain:
        ap.error("--ui and --plain cannot be used together")

    # TTY -> chat UI, pipes/CI -> the original plain one-shot output.
    # --ui forces the UI, --plain always wins.
    use_ui = _is_interactive()
    if args.ui:
        use_ui = True
    if args.plain:
        use_ui = False
    if args.demo and not use_ui:
        _run_demo_plain(args)
        return

    if not use_ui:
        logging.basicConfig(level=logging.WARNING, format="  [log] %(message)s")

    prompt = args.prompt or DEFAULT_PROMPT
    if not use_ui:
        print("Models:", {k: getattr(config, k) for k in ROLES})
    if not args.demo:
        check_role_independence()
        if missing_keys():
            sys.exit(f"Missing environment variables (set them in .env, see .env.example): "
                     f"{', '.join(missing_keys())}")

    sandbox = None
    if args.workdir:
        workdir = os.path.abspath(args.workdir)
        if not os.path.isdir(workdir):
            sys.exit(f"{workdir} is not a folder")
        if not args.yes and not args.demo and input(f"The agent may create/modify/delete files in:\n  {workdir}\nContinue? [y/N] ").strip().lower() != "y":
            sys.exit("aborted")
    else:
        workdir = sandbox = tempfile.mkdtemp(prefix="agent-sandbox-")
        seed(workdir)

    if use_ui:
        client = None if args.demo else make_client()
        try:
            _launch_ui(workdir, client, SessionMemory(), args.prompt, args.demo)
        except LLMError as e:
            sys.exit(f"API error: {e}")
    else:
        print(f"Workspace: {workdir}\nTask: {prompt}\n")
        memory = SessionMemory()
        try:
            result = run_agent_task(prompt, make_client(), workdir, memory=memory)
        except LLMError as e:  # only raised before a session exists
            sys.exit(f"API error: {e}")
        _report_result(result, memory, workdir, sandbox, args.dump)

    if sandbox and not args.keep:
        shutil.rmtree(sandbox, ignore_errors=True)
    elif sandbox:
        print("\nsandbox kept at", sandbox)


if __name__ == "__main__":
    main()
