"""Backwards-compatible wrapper around the real CLI.

    uv run python scripts/run_agent.py "your task"

The canonical command is now ``agent`` (see ``src/agent/cli.py``); this script remains so
existing documentation and habits keep working.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
