import os
import shutil
import sys
import textwrap
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from custom_tools.pytest_runner import run_pytest  # noqa: E402
from tools.run_python_file import run_python_file  # noqa: E402
from tools.safe_env import safe_env  # noqa: E402


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "utils.py").write_text("def add(a, b):\n    return a + b\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_ok.py").write_text("from src.utils import add\n\ndef test_add():\n    assert add(1, 2) == 3\n")
    (tmp_path / "tests" / "test_bad.py").write_text("from src.utils import add\n\ndef test_add():\n    assert add(1, 2) == 4\n")
    (tmp_path / "tests" / "test_slow.py").write_text("import time\n\ndef test_slow():\n    time.sleep(30)\n")
    return str(tmp_path)


def test_passing_failing_and_empty_runs_are_reported_distinctly(ws, tmp_path):
    ok = run_pytest(ws, "tests/test_ok.py")
    assert ok.startswith("pytest exit code 0 (PASSED)") and "1 passed" in ok
    bad = run_pytest(ws, "tests/test_bad.py")
    assert bad.startswith("pytest exit code 1 (TESTS FAILED)") and "assert 3 == 4" in bad
    (tmp_path / "empty").mkdir()
    assert "NO TESTS COLLECTED" in run_pytest(ws, "empty")


def test_a_directory_runs_every_test_in_it(ws, tmp_path):
    suite = tmp_path / "suite"
    suite.mkdir()
    shutil.copy(os.path.join(ws, "tests", "test_ok.py"), suite / "test_ok.py")
    shutil.copy(os.path.join(ws, "tests", "test_bad.py"), suite / "test_bad.py")
    out = run_pytest(ws, "suite")
    assert out.startswith("pytest exit code 1 (TESTS FAILED)") and "1 failed, 1 passed" in out


@pytest.mark.parametrize("path", ["-p", "--rootdir=/", "-k=x", "", "   "])
def test_paths_that_could_be_pytest_options_are_refused(ws, path):
    assert run_pytest(ws, path).startswith("Error:")


@pytest.mark.parametrize("path", ["../outside", "/etc", "C:/Windows", "tests/../../x"])
def test_paths_outside_the_workspace_are_refused(ws, path):
    assert run_pytest(ws, path).startswith("Error:")


def test_missing_path_is_an_error_and_non_string_is_refused(ws):
    assert "does not exist" in run_pytest(ws, "tests/nope.py")
    assert run_pytest(ws, ["tests/test_ok.py"]).startswith("Error:")


def test_timeout_kills_the_run_and_reports_it(ws):
    out = run_pytest(ws, "tests/test_slow.py", timeout_seconds=2)
    assert out.startswith("Error: pytest timed out after 2s")


def test_tests_cannot_see_the_agents_api_keys(ws, monkeypatch):
    monkeypatch.setenv("GPT_OSS_API_KEY", "sk-super-secret-value")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-another-secret")
    spy = os.path.join(ws, "tests", "test_env.py")
    open(spy, "w").write(textwrap.dedent("""
        import os

        def test_no_secrets_in_environment():
            leaked = [k for k in os.environ if "KEY" in k.upper() or "SECRET" in k.upper() or "TOKEN" in k.upper()]
            assert leaked == [], leaked
    """))
    assert run_pytest(ws, "tests/test_env.py").startswith("pytest exit code 0 (PASSED)")


def test_safe_env_is_an_allowlist(monkeypatch):
    monkeypatch.setenv("GPT_OSS_API_KEY", "x")
    monkeypatch.setenv("SOME_RANDOM_VAR", "x")
    env = safe_env()
    assert "GPT_OSS_API_KEY" not in env and "SOME_RANDOM_VAR" not in env
    assert any(k.upper() == "PATH" for k in env)


@pytest.mark.skipif(shutil.which("python") is None, reason="needs `python` on PATH, as run_python_file does")
def test_run_python_file_children_do_not_inherit_secrets_either(ws, monkeypatch):
    monkeypatch.setenv("GPT_OSS_API_KEY", "sk-super-secret-value")
    open(os.path.join(ws, "peek.py"), "w").write("import os\nprint('LEAK' if 'GPT_OSS_API_KEY' in os.environ else 'clean')\n")
    assert "clean" in run_python_file(ws, "peek.py") and "LEAK" not in run_python_file(ws, "peek.py")


@pytest.mark.skipif(shutil.which("python") is None, reason="needs `python` on PATH, as run_python_file does")
def test_runaway_script_is_killed_by_the_timeout_and_the_call_returns(ws):
    open(os.path.join(ws, "spin.py"), "w").write("while True:\n    pass\n")
    started = time.monotonic()
    out = run_python_file(ws, "spin.py", timeout=2)
    assert "timed out" in out and time.monotonic() - started < 20
