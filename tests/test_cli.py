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
    for flag in ("--workdir", "--yes", "--keep", "--dump", "--ui", "--plain", "--demo"):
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

    monkeypatch.setattr(cli, "_is_interactive", lambda: False)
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


def test_demo_plain_needs_no_api_keys(capsys):
    import agent.cli as cli

    cli.main(["--demo", "--plain", "add slugify"])

    out = capsys.readouterr().out
    assert "scripted progress, no API calls" in out
    assert "Building harnesses + guardrails..." in out
    assert "Session finalized" in out
    assert "status: completed" in out


def test_ui_flag_launches_textual_with_the_real_client(tmp_path, monkeypatch):
    import agent.cli as cli

    launched = {}

    def fake_launch(workspace, client, memory, initial_prompt, demo):
        launched.update(workspace=workspace, client=client, memory=memory,
                        initial_prompt=initial_prompt, demo=demo)

    monkeypatch.setattr(cli, "_is_interactive", lambda: False)
    monkeypatch.setattr(cli, "_launch_ui", fake_launch)
    monkeypatch.setattr(cli, "make_client", lambda: "fake-client")
    monkeypatch.setattr(cli, "check_role_independence", lambda: None)
    monkeypatch.setattr(cli, "missing_keys", lambda: [])

    cli.main(["add a feature", "--ui", "--workdir", str(tmp_path), "--yes"])

    assert launched["workspace"] == str(tmp_path)
    assert launched["client"] == "fake-client"
    assert launched["initial_prompt"] == "add a feature"
    assert launched["demo"] is False


def test_demo_ui_skips_client_and_key_checks(tmp_path, monkeypatch):
    import agent.cli as cli

    launched = {}

    def fake_launch(workspace, client, memory, initial_prompt, demo):
        launched.update(workspace=workspace, client=client,
                        initial_prompt=initial_prompt, demo=demo)

    def fail(*args, **kwargs):
        raise AssertionError("demo mode must not need API keys")

    monkeypatch.setattr(cli, "_is_interactive", lambda: True)
    monkeypatch.setattr(cli, "_launch_ui", fake_launch)
    monkeypatch.setattr(cli, "make_client", fail)
    monkeypatch.setattr(cli, "check_role_independence", fail)
    monkeypatch.setattr(cli, "missing_keys", fail)

    cli.main(["--demo", "--workdir", str(tmp_path), "--yes"])

    assert launched["workspace"] == str(tmp_path)
    assert launched["client"] is None
    assert launched["initial_prompt"] is None
    assert launched["demo"] is True


def test_tty_defaults_to_the_ui(tmp_path, monkeypatch):
    import agent.cli as cli

    launched = {}

    def fake_launch(workspace, client, memory, initial_prompt, demo):
        launched.update(workspace=workspace, client=client,
                        initial_prompt=initial_prompt, demo=demo)

    monkeypatch.setattr(cli, "_is_interactive", lambda: True)
    monkeypatch.setattr(cli, "_launch_ui", fake_launch)
    monkeypatch.setattr(cli, "make_client", lambda: "fake-client")
    monkeypatch.setattr(cli, "check_role_independence", lambda: None)
    monkeypatch.setattr(cli, "missing_keys", lambda: [])

    cli.main(["add a feature", "--workdir", str(tmp_path), "--yes"])

    assert launched["workspace"] == str(tmp_path)
    assert launched["client"] == "fake-client"
    assert launched["initial_prompt"] == "add a feature"
    assert launched["demo"] is False


def test_plain_wins_over_a_tty(tmp_path, monkeypatch):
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
        calls["prompt"] = prompt
        return {"session_id": "ses_test", "status": "finalized", "steps": {}}

    def fail_launch(*args, **kwargs):
        raise AssertionError("--plain must not start the UI")

    monkeypatch.setattr(cli, "_is_interactive", lambda: True)
    monkeypatch.setattr(cli, "_launch_ui", fail_launch)
    monkeypatch.setattr(cli, "run_agent_task", fake_run_agent_task)
    monkeypatch.setattr(cli, "make_client", lambda: "fake-client")
    monkeypatch.setattr(cli, "check_role_independence", lambda: None)
    monkeypatch.setattr(cli, "missing_keys", lambda: [])
    monkeypatch.setattr(cli, "SessionMemory", _Memory)

    cli.main(["add a feature", "--plain", "--workdir", str(tmp_path), "--yes"])

    assert calls["prompt"] == "add a feature"


def test_non_tty_demo_falls_back_to_plain(capsys, monkeypatch):
    import agent.cli as cli

    def fail_launch(*args, **kwargs):
        raise AssertionError("a non-TTY demo run must stay plain")

    monkeypatch.setattr(cli, "_is_interactive", lambda: False)
    monkeypatch.setattr(cli, "_launch_ui", fail_launch)

    cli.main(["--demo", "add slugify"])

    out = capsys.readouterr().out
    assert "scripted progress, no API calls" in out


def test_ui_and_plain_together_is_an_error():
    import agent.cli as cli

    with pytest.raises(SystemExit) as exc:
        cli.main(["--ui", "--plain"])

    assert exc.value.code == 2

