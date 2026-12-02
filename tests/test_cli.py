"""Tests for the packaged ``agent`` command and its CLI surface."""
import os
import subprocess
import sys

import pytest


def _run(args, timeout=30):
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )


def test_module_help_exits_zero():
    result = _run([sys.executable, "-m", "agent", "--help"])

    assert result.returncode == 0, result.stderr
    assert "usage: agent" in result.stdout
    for flag in ("--workdir", "--yes", "--keep", "--dump"):
        assert flag in result.stdout


def test_console_script_agent_help():
    bindir = os.path.dirname(sys.executable)
    script = next(
        (p for p in (os.path.join(bindir, "agent"), os.path.join(bindir, "agent.exe")) if os.path.exists(p)),
        None,
    )
    if script is None:
        pytest.skip("the agent console script is not installed next to the current interpreter")

    result = _run([script, "--help"])

    assert result.returncode == 0, result.stderr
    assert "usage: agent" in result.stdout


def test_cli_main_help_raises_system_exit_zero():
    from agent.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["--help"])

    assert exc.value.code == 0


def test_cli_runs_the_staged_pipeline(tmp_path, monkeypatch):
    import agent.cli as cli

    calls = {}

    class _State:
        value = "finalized"

    class _Memory:
        def get_state(self, session_id):
            return _State()

        def get(self, key):
            return {}

        def get_session(self, session_id):
            return {}

    def fake_run_agent_task(prompt, client, working_dir, memory=None):
        calls.update(prompt=prompt, client=client, working_dir=working_dir, memory=memory)
        return {"session_id": "ses_test", "status": "finalized", "steps": {}}

    monkeypatch.setattr(cli, "run_agent_task", fake_run_agent_task)
    monkeypatch.setattr(cli, "make_client", lambda: "fake-client")
    monkeypatch.setattr(cli, "missing_keys", lambda: [])
    monkeypatch.setattr(cli, "check_role_independence", lambda: None)
    monkeypatch.setattr(cli, "SessionMemory", _Memory)

    cli.main(["add a feature", "--workdir", str(tmp_path), "--yes"])

    assert calls["prompt"] == "add a feature"
    assert calls["client"] == "fake-client"
    assert calls["working_dir"] == str(tmp_path)
    assert isinstance(calls["memory"], _Memory)

