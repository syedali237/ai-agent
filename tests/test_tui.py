"""Headless tests for the Textual shell, driven by the scripted demo events."""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.tui.app import AgentApp  # noqa: E402
from helpers.events import ProgressEvent  # noqa: E402
from helpers.session_memory import SessionMemory  # noqa: E402
from agent.tui.messages import ProgressMessage  # noqa: E402
from agent.tui.widgets import CommandFooter  # noqa: E402
from textual.widgets import Markdown  # noqa: E402
from tests.fake_llm import (  # noqa: E402
    APPROVE,
    HARNESS,
    INTAKE,
    MET,
    PLAN,
    UNMET,
    RoutingClient,
    exec_turns,
    seed_workspace,
)


def _run(scenario):
    asyncio.run(scenario())


def _pipeline_app(tmp_path, **roles):
    seed_workspace(tmp_path)
    client = RoutingClient(**roles)
    app = AgentApp(workspace=str(tmp_path), client=client, memory=SessionMemory(), demo=False)
    return app, client


async def _submit(pilot, app, prompt):
    app.prompt_input.value = prompt
    await pilot.press("enter")
    await pilot.pause()
    await app.workers.wait_for_complete()
    await pilot.pause()


async def _command(pilot, app, command):
    app.prompt_input.value = command
    await pilot.press("enter")
    await pilot.pause()


def test_demo_turn_updates_conversation_and_status(tmp_path):
    async def scenario():
        app = AgentApp(workspace=str(tmp_path), demo=True, demo_delay=0)
        async with app.run_test(size=(120, 40)) as pilot:
            app.prompt_input.value = "add slugify"
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            assert app.turn_running is False
            assert app.session_id == "ses_demo"
            assert app.last_result["status"] == "completed"
            assert "you › add slugify" in app.conversation.history
            assert any("Turn complete" in line for line in app.conversation.history)
            assert app.status_panel.stages[0] == "session_started"
            assert app.status_panel.stages[-1] == "session_finalized"
            assert "tool_blocked" in app.status_panel.stages
            assert app.status_panel.state == "completed"

    _run(scenario)


def test_second_turn_is_appended_to_the_same_transcript(tmp_path):
    async def scenario():
        app = AgentApp(workspace=str(tmp_path), demo=True, demo_delay=0)
        async with app.run_test(size=(120, 40)) as pilot:
            for prompt in ("first task", "second task"):
                app.prompt_input.value = prompt
                await pilot.press("enter")
                await pilot.pause()
                await app.workers.wait_for_complete()
                await pilot.pause()

            assert app.turn_count == 2
            assert "you › first task" in app.conversation.history
            assert "you › second task" in app.conversation.history
            assert app.status_panel.stages.count("session_finalized") == 2

    _run(scenario)


def test_initial_prompt_runs_without_typing(tmp_path):
    async def scenario():
        app = AgentApp(workspace=str(tmp_path), demo=True, initial_prompt="from the cli", demo_delay=0)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            assert "you › from the cli" in app.conversation.history
            assert app.last_result["status"] == "completed"

    _run(scenario)


def test_commands_help_status_and_clear(tmp_path):
    async def scenario():
        app = AgentApp(workspace=str(tmp_path), demo=True, demo_delay=0)
        async with app.run_test(size=(120, 40)) as pilot:
            app.prompt_input.value = ":help"
            await pilot.press("enter")
            await pilot.pause()
            assert any(":status" in line for line in app.conversation.history)

            app.prompt_input.value = ":status"
            await pilot.press("enter")
            await pilot.pause()
            assert any(str(tmp_path) in line for line in app.conversation.history)

            app.prompt_input.value = ":clear"
            await pilot.press("enter")
            await pilot.pause()
            assert app.status_panel.history == []
            assert app.conversation.history == [
                "· Cleared. Workspace and session history are unchanged."
            ]

    _run(scenario)


def test_narrow_terminal_stacks_the_panes(tmp_path):
    async def scenario():
        app = AgentApp(workspace=str(tmp_path), demo=True, demo_delay=0)
        async with app.run_test(size=(70, 30)) as pilot:
            await pilot.pause()
            assert app.screen.has_class("narrow")

    _run(scenario)


def test_harness_command_before_any_turn(tmp_path):
    async def scenario():
        app = AgentApp(workspace=str(tmp_path), demo=True, demo_delay=0)
        async with app.run_test(size=(120, 40)) as pilot:
            app.prompt_input.value = ":harness"
            await pilot.press("enter")
            await pilot.pause()
            assert any("No session yet" in line for line in app.conversation.history)

    _run(scenario)


def test_harness_command_shows_the_generated_harnesses(tmp_path):
    async def scenario():
        app = AgentApp(workspace=str(tmp_path), demo=True, demo_delay=0)
        async with app.run_test(size=(120, 50)) as pilot:
            app.prompt_input.value = "add slugify"
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            app.prompt_input.value = ":harness"
            await pilot.press("enter")
            await pilot.pause()

            output = "\n".join(app.conversation.history)
            assert "Harnesses ready — type :harness to inspect them." in output
            assert "harness · 2 step(s)" in output
            assert "step 1 · Add slugify() to src/utils.py" in output
            assert "step 2 · Add tests for slugify()" in output
            assert "get_files_info" in output
            assert "no-write" in output
            assert "slugify" in output

    _run(scenario)


def test_harness_command_filters_to_one_step(tmp_path):
    async def scenario():
        app = AgentApp(workspace=str(tmp_path), demo=True, demo_delay=0)
        async with app.run_test(size=(120, 50)) as pilot:
            app.prompt_input.value = "add slugify"
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            app.prompt_input.value = ":harness 2"
            await pilot.press("enter")
            await pilot.pause()

            start = max(
                index for index, line in enumerate(app.conversation.history)
                if line.startswith("── harness")
            )
            block = "\n".join(app.conversation.history[start:])
            assert "step 2 · Add tests for slugify()" in block
            assert "step 1 ·" not in block

    _run(scenario)


def test_harness_raw_prints_json(tmp_path):
    async def scenario():
        app = AgentApp(workspace=str(tmp_path), demo=True, demo_delay=0)
        async with app.run_test(size=(120, 50)) as pilot:
            app.prompt_input.value = "add slugify"
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            app.prompt_input.value = ":harness raw"
            await pilot.press("enter")
            await pilot.pause()

            output = "\n".join(app.conversation.history)
            assert '"step_id": 1' in output
            assert '"guardrails"' in output

    _run(scenario)


def test_footer_lists_commands_and_keys(tmp_path):
    async def scenario():
        app = AgentApp(workspace=str(tmp_path), demo=True, demo_delay=0)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            footer = app.query_one("#footer", CommandFooter)
            for text in (":help", ":status", ":harness", ":clear", ":quit"):
                assert text in footer.text_content
            assert "ctrl+q" in footer.text_content
            assert "f1 help" in footer.text_content

    _run(scenario)


def test_f1_opens_help(tmp_path):
    async def scenario():
        app = AgentApp(workspace=str(tmp_path), demo=True, demo_delay=0)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("f1")
            await pilot.pause()
            assert any(":harness" in line for line in app.conversation.history)
            sources = "\n".join(widget.source for widget in app.query(Markdown))
            assert "&lt;step&gt;" in sources

    _run(scenario)


def test_results_and_harnesses_render_as_markdown(tmp_path):
    async def scenario():
        app = AgentApp(workspace=str(tmp_path), demo=True, demo_delay=0)
        async with app.run_test(size=(120, 50)) as pilot:
            app.prompt_input.value = "add slugify"
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            app.prompt_input.value = ":harness"
            await pilot.press("enter")
            await pilot.pause()

            sources = "\n".join(widget.source for widget in app.query(Markdown))
            assert "### ✓ Turn complete" in sources
            assert "#### step 1 · Add slugify() to src/utils.py" in sources
            assert "**tools:**" in sources

    _run(scenario)


def test_harness_raw_renders_a_json_code_block(tmp_path):
    async def scenario():
        app = AgentApp(workspace=str(tmp_path), demo=True, demo_delay=0)
        async with app.run_test(size=(120, 50)) as pilot:
            app.prompt_input.value = "add slugify"
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            app.prompt_input.value = ":harness raw"
            await pilot.press("enter")
            await pilot.pause()

            sources = "\n".join(widget.source for widget in app.query(Markdown))
            assert "```json" in sources
            assert '"step_id": 1' in sources

    _run(scenario)


def test_progress_message_reaches_the_status_panel(tmp_path):
    async def scenario():
        app = AgentApp(workspace=str(tmp_path), demo=True, demo_delay=0)
        async with app.run_test(size=(120, 40)) as pilot:
            app.post_message(ProgressMessage(ProgressEvent(
                "harness_started", "Building harnesses + guardrails...", "start", session_id="ses_x",
            )))
            await pilot.pause()

            assert app.status_panel.history[-1].stage == "harness_started"
            assert app.status_panel.session_id == "ses_x"
            assert app.session_id == "ses_x"
            assert app.status_panel.state == "working"

    _run(scenario)


def test_real_pipeline_completed_turn_renders(tmp_path):
    async def scenario():
        app, client = _pipeline_app(
            tmp_path,
            intake=[INTAKE], analysis=[PLAN], harness=[HARNESS], review=[APPROVE],
            execution=exec_turns("new", 1), verify=[MET],
        )
        async with app.run_test(size=(120, 50)) as pilot:
            await _submit(pilot, app, "fix src/a.py")

            assert app.last_result["status"] == "completed"
            assert app.turns[-1].status == "completed"
            assert app.turns[-1].changed_files == ["src/a.py"]
            assert (tmp_path / "src" / "a.py").read_text() == "new"
            assert "you › fix src/a.py" in app.conversation.history
            assert any("Turn complete" in line for line in app.conversation.history)
            assert app.status_panel.state == "completed"
            assert "session_finalized" in app.status_panel.stages
            assert client.seen.count("execution") == 2  # tool_use turn + final text turn

    _run(scenario)


def test_real_pipeline_retry_then_success_is_visible(tmp_path):
    async def scenario():
        app, _ = _pipeline_app(
            tmp_path,
            intake=[INTAKE], analysis=[PLAN], harness=[HARNESS], review=[APPROVE],
            execution=exec_turns("bad", 1) + exec_turns("good", 2), verify=[UNMET, MET],
        )
        async with app.run_test(size=(120, 50)) as pilot:
            await _submit(pilot, app, "fix src/a.py")

            assert app.last_result["status"] == "completed"
            assert app.last_result["steps"][1]["attempts"] == 2
            assert (tmp_path / "src" / "a.py").read_text() == "good"
            output = "\n".join(app.conversation.history)
            assert "attempts 2" in output
            assert "step_retrying" in app.status_panel.stages

    _run(scenario)


def test_real_pipeline_rollback_reports_reach_the_conversation(tmp_path):
    async def scenario():
        app, _ = _pipeline_app(
            tmp_path,
            intake=[INTAKE], analysis=[PLAN], harness=[HARNESS], review=[APPROVE],
            execution=exec_turns("v1", 1) + exec_turns("v2", 2) + exec_turns("v3", 3),
            verify=[UNMET, UNMET, UNMET],
        )
        async with app.run_test(size=(120, 50)) as pilot:
            await _submit(pilot, app, "fix src/a.py")

            assert app.last_result["status"] == "rolled_back"
            assert (tmp_path / "src" / "a.py").read_text() == "old"
            output = "\n".join(app.conversation.history)
            assert "Turn rolled back" in output
            assert "rollback" in output
            assert "write_file" in output
            assert app.status_panel.state == "rolled_back"
            assert "criterion not met" in app.status_panel.detail

    _run(scenario)


def test_real_pipeline_human_review_reason_is_visible(tmp_path):
    async def scenario():
        app, _ = _pipeline_app(
            tmp_path,
            intake=[{**INTAKE, "confidence_score": 0.2}],
        )
        async with app.run_test(size=(120, 50)) as pilot:
            await _submit(pilot, app, "unclear request")

            assert app.last_result["status"] == "needs_human_review"
            output = "\n".join(app.conversation.history)
            assert "Needs human review" in output
            assert "below" in output
            assert app.status_panel.state == "needs_human_review"
            assert "confidence" in app.status_panel.detail

    _run(scenario)


def test_follow_up_turn_injects_prior_context(tmp_path):
    async def scenario():
        app, client = _pipeline_app(
            tmp_path,
            intake=[INTAKE, INTAKE], analysis=[PLAN, PLAN], harness=[HARNESS, HARNESS],
            review=[APPROVE, APPROVE], verify=[MET, MET],
            execution=exec_turns("first", 1) + exec_turns("second", 2),
        )
        async with app.run_test(size=(120, 50)) as pilot:
            await _submit(pilot, app, "first task")
            await _submit(pilot, app, "second task")

            assert [turn.status for turn in app.turns] == ["completed", "completed"]
            assert (tmp_path / "src" / "a.py").read_text() == "second"
            second_intake = [prompt for role, prompt in client.prompts if role == "intake"][1]
            assert "Previous turns in this workspace:" in second_intake
            assert "first task" in second_intake
            assert "second task" in second_intake

            await _command(pilot, app, ":turns")
            output = "\n".join(app.conversation.history)
            assert "turns · 2" in output
            assert "1. first task · completed" in output
            assert "2. second task · completed" in output

            await _command(pilot, app, ":context")
            output = "\n".join(app.conversation.history)
            assert "context · on" in output
            assert "Previous turns in this workspace:" in output

    _run(scenario)


def test_context_can_be_turned_off(tmp_path):
    async def scenario():
        app, client = _pipeline_app(
            tmp_path,
            intake=[INTAKE, INTAKE], analysis=[PLAN, PLAN], harness=[HARNESS, HARNESS],
            review=[APPROVE, APPROVE], verify=[MET, MET],
            execution=exec_turns("first", 1) + exec_turns("second", 2),
        )
        async with app.run_test(size=(120, 50)) as pilot:
            await _submit(pilot, app, "first task")
            await _command(pilot, app, ":context off")
            await _submit(pilot, app, "second task")

            assert app.include_context is False
            second_intake = [prompt for role, prompt in client.prompts if role == "intake"][1]
            assert "Previous turns" not in second_intake
            assert "second task" in second_intake

    _run(scenario)


def test_inspection_commands_show_plan_review_and_log(tmp_path):
    async def scenario():
        app, _ = _pipeline_app(
            tmp_path,
            intake=[INTAKE], analysis=[PLAN], harness=[HARNESS], review=[APPROVE],
            execution=exec_turns("new", 1), verify=[MET],
        )
        async with app.run_test(size=(120, 50)) as pilot:
            await _submit(pilot, app, "fix src/a.py")

            await _command(pilot, app, ":plan")
            output = "\n".join(app.conversation.history)
            assert "plan · v1" in output or "── plan v1 ──" in output
            assert "edit src/a.py" in output

            await _command(pilot, app, ":review")
            output = "\n".join(app.conversation.history)
            assert "plan review · approved" in output
            assert "plan confidence" in output

            await _command(pilot, app, ":log")
            output = "\n".join(app.conversation.history)
            assert "execution log · 1 step(s)" in output
            assert "write_file" in output
            assert "changed" in output
            assert "final       wrote new" in output

    _run(scenario)


def test_dump_writes_the_session_record(tmp_path):
    async def scenario():
        app, _ = _pipeline_app(
            tmp_path,
            intake=[INTAKE], analysis=[PLAN], harness=[HARNESS], review=[APPROVE],
            execution=exec_turns("new", 1), verify=[MET],
        )
        async with app.run_test(size=(120, 50)) as pilot:
            await _submit(pilot, app, "fix src/a.py")
            sid = app.session_id

            await _command(pilot, app, ":dump session.json")
            target = tmp_path / "session.json"
            assert target.exists()
            record = json.loads(target.read_text(encoding="utf-8"))
            assert f"session:{sid}:harness" in record

            await _command(pilot, app, ":dump")
            sources = "\n".join(widget.source for widget in app.query(Markdown))
            assert "```json" in sources
            assert f"session:{sid}:harness" in sources

    _run(scenario)
