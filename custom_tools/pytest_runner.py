"""run_pytest custom tool (see run_pytest.json). Convention: first argument is working_dir, returns a string."""
import os
import subprocess
import sys

from config import resolve_path_in_workdir
from tools.safe_env import safe_env

DEFAULT_TIMEOUT = 60
TAIL_CHARS = 6000  # the summary and failures are at the end, so keep the tail


def run_pytest(working_dir, path=".", timeout_seconds=DEFAULT_TIMEOUT):
    """Run pytest on one test file or directory inside the workspace. Takes only a path, never options."""
    if not isinstance(path, str) or not path.strip() or path.startswith("-"):
        return 'Error: path must be a test file or directory inside the workspace (it cannot start with "-").'
    root, target = resolve_path_in_workdir(working_dir, path)
    root, target = os.path.realpath(root), os.path.realpath(target)
    try:
        inside = os.path.commonpath([root, target]) == root
    except ValueError:
        inside = False
    if not inside:
        return f'Error: "{path}" is not within the working directory.'
    if not os.path.exists(target):
        return f'Error: "{path}" does not exist.'

    # "--" ends option parsing, so the path can never be read as a pytest flag.
    cmd = [sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider",
           "--", os.path.relpath(target, root)]
    try:
        proc = subprocess.run(cmd, cwd=root, env=safe_env(), capture_output=True, text=True, timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        return f"Error: pytest timed out after {timeout_seconds}s and was killed."

    output = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0 and "No module named pytest" in output:
        return "Error: pytest is not installed in the agent's Python environment."
    if len(output) > TAIL_CHARS:
        output = "[...earlier output truncated]\n" + output[-TAIL_CHARS:]
    verdict = {0: "PASSED", 1: "TESTS FAILED", 2: "INTERRUPTED", 5: "NO TESTS COLLECTED"}.get(proc.returncode, "ERROR")
    return f"pytest exit code {proc.returncode} ({verdict})\n{output}"
