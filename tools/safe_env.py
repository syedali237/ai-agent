"""Environment for subprocesses that run code the model wrote (scripts, tests).

The agent process holds API keys in its environment. Code the model writes must never see them, so
child processes get an allowlist, not a copy of os.environ.
"""
import os
from typing import Dict

ALLOWED = {
    "PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "COMSPEC", "WINDIR",
    "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "LANG", "LC_ALL",
}


def safe_env() -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k.upper() in ALLOWED}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    return env
