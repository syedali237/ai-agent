"""End-to-end agent loop with a scripted model. Replies are routed by which stage is calling."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from helpers.agent import run_agent_task  # noqa: E402
from helpers.events import RecordingEmitter  # noqa: E402
from helpers.session_memory import SessionMemory, SessionState  # noqa: E402
from tests.fake_llm import (  # noqa: E402
    APPROVE,
    HARNESS,
    INTAKE,
    MET,
    PLAN,
    REG,
    REJECT,
    UNMET,
    RoutingClient,
    exec_turns,
    text,
)


@pytest.fixture
def wd(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("old")
    return str(tmp_path)


def test_full_pipeline_completes_and_cleans_up(wd):
    client = RoutingClient(intake=[INTAKE], analysis=[PLAN], harness=[HARNESS], review=[APPROVE],
                           execution=exec_turns("new"), verify=[MET])
    memory = SessionMemory()
    result = run_agent_task("fix a.py", client, wd, REG, memory)
    assert result["status"] == "completed"
    assert open(os.path.join(wd, "src", "a.py")).read() == "new"
    assert memory.get_state(result["session_id"]) is SessionState.FINALIZED
    assert memory.get(f"session:{result['session_id']}:snapshot_root") is None
    # each stage ran in order, execution before its verification
    assert client.seen == ["intake", "analysis", "harness", "review", "execution", "execution", "verify"]


def test_failed_verification_retries_with_feedback_then_succeeds(wd):
    client = RoutingClient(intake=[INTAKE], analysis=[PLAN], harness=[HARNESS], review=[APPROVE],
                           execution=exec_turns("bad", 1) + exec_turns("good", 2), verify=[UNMET, MET])
    result = run_agent_task("fix a.py", client, wd, REG)
    assert result["status"] == "completed" and result["steps"][1]["attempts"] == 2
    assert open(os.path.join(wd, "src", "a.py")).read() == "good"


def test_retry_prompt_carries_failure_and_previous_attempt_was_undone(wd):
    seen_prompts = []
    client = RoutingClient(intake=[INTAKE], analysis=[PLAN], harness=[HARNESS], review=[APPROVE],
                           execution=exec_turns("bad", 1) + [[text("gave up")]], verify=[UNMET, UNMET, UNMET])
    original_create = client.create

    def spy(**kw):
        if "tools" in kw:
            seen_prompts.append((kw["messages"][0]["content"], open(os.path.join(wd, "src", "a.py")).read()))
        return original_create(**kw)

    client.create = spy
    client.messages = client
    # second attempt only asks to look; third has nothing left, so the loop ends in rollback anyway
    client.roles["execution"] += [[text("still nothing")], [text("still nothing")]]
    run_agent_task("fix a.py", client, wd, REG)
    retry_prompt, file_at_retry = seen_prompts[2]  # first call of attempt 2
    assert "PREVIOUS ATTEMPT" in retry_prompt and "criterion not met" in retry_prompt
    assert file_at_retry == "old"  # attempt 1's write was rolled back before the retry


def test_retries_exhausted_rolls_back_everything(wd):
    turns = exec_turns("v1", 1) + exec_turns("v2", 2) + exec_turns("v3", 3)
    client = RoutingClient(intake=[INTAKE], analysis=[PLAN], harness=[HARNESS], review=[APPROVE],
                           execution=turns, verify=[UNMET, UNMET, UNMET])
    memory = SessionMemory()
    result = run_agent_task("fix a.py", client, wd, REG, memory)
    assert result["status"] == "rolled_back" and result["steps"][1]["attempts"] == 3
    assert open(os.path.join(wd, "src", "a.py")).read() == "old"
    assert memory.get_state(result["session_id"]) is SessionState.ROLLED_BACK


def test_escalating_verdict_stops_without_undoing(wd):
    unsure = {**MET, "confidence": 0.2}
    client = RoutingClient(intake=[INTAKE], analysis=[PLAN], harness=[HARNESS], review=[APPROVE],
                           execution=exec_turns("new"), verify=[unsure])
    memory = SessionMemory()
    result = run_agent_task("fix a.py", client, wd, REG, memory)
    assert result["status"] == "needs_human_review" and result["pending_journal_entries"] == 1
    assert open(os.path.join(wd, "src", "a.py")).read() == "new"  # left in place for the human to inspect
    assert memory.get_state(result["session_id"]) is SessionState.NEEDS_HUMAN_REVIEW


def test_plan_rejected_three_times_never_executes(wd):
    client = RoutingClient(intake=[INTAKE], analysis=[PLAN, PLAN, PLAN], harness=[HARNESS] * 3,
                           review=[REJECT] * 3, execution=[], verify=[])
    result = run_agent_task("fix a.py", client, wd, REG)
    assert result["status"] == "needs_human_review"
    assert "execution" not in client.seen
    assert open(os.path.join(wd, "src", "a.py")).read() == "old"


def test_plan_rejected_once_then_approved_runs(wd):
    client = RoutingClient(intake=[INTAKE], analysis=[PLAN, PLAN], harness=[HARNESS] * 2,
                           review=[REJECT, APPROVE], execution=exec_turns("new"), verify=[MET])
    assert run_agent_task("fix a.py", client, wd, REG)["status"] == "completed"
    assert client.seen.count("analysis") == 2


def test_low_confidence_intake_never_reaches_execution(wd):
    client = RoutingClient(intake=[{**INTAKE, "confidence_score": 0.2}])
    assert run_agent_task("???", client, wd, REG)["status"] == "needs_human_review"
    assert client.seen == ["intake"]


BAD_HARNESS = {**HARNESS, "validation_checks": []}  # always rejected by the validator


def test_unbuildable_harness_triggers_a_replan_instead_of_giving_up(wd):
    client = RoutingClient(intake=[INTAKE], analysis=[PLAN, PLAN], harness=[BAD_HARNESS] * 3 + [HARNESS],
                           review=[APPROVE], execution=exec_turns("new"), verify=[MET])
    result = run_agent_task("fix a.py", client, wd, REG)
    assert result["status"] == "completed"
    assert client.seen.count("analysis") == 2 and client.seen.count("harness") == 4


def test_harness_that_never_builds_ends_in_human_review_without_executing(wd):
    client = RoutingClient(intake=[INTAKE], analysis=[PLAN] * 3, harness=[BAD_HARNESS] * 9, review=[],
                           execution=[], verify=[])
    memory = SessionMemory()
    result = run_agent_task("fix a.py", client, wd, REG, memory)
    assert result["status"] == "needs_human_review" and "harness generation failed" in result["reason"]
    assert "execution" not in client.seen and "review" not in client.seen
    assert memory.get_state(result["session_id"]) is SessionState.NEEDS_HUMAN_REVIEW
    assert open(os.path.join(wd, "src", "a.py")).read() == "old"


def test_progress_events_for_successful_run(wd):
    emitter = RecordingEmitter()
    client = RoutingClient(intake=[INTAKE], analysis=[PLAN], harness=[HARNESS], review=[APPROVE],
                           execution=exec_turns("new"), verify=[MET])

    result = run_agent_task("fix a.py", client, wd, REG, emitter=emitter)

    assert result["status"] == "completed"
    assert emitter.stages == [
        "session_started",
        "intake_started", "intake_complete",
        "analysis_started", "analysis_complete",
        "harness_started", "harness_complete",
        "review_started", "plan_approved",
        "step_started", "step_executed", "verify_started", "step_verified",
        "session_finalizing", "session_finalized",
    ]


def test_progress_events_for_retry_then_success(wd):
    emitter = RecordingEmitter()
    client = RoutingClient(intake=[INTAKE], analysis=[PLAN], harness=[HARNESS], review=[APPROVE],
                           execution=exec_turns("bad", 1) + exec_turns("good", 2), verify=[UNMET, MET])

    result = run_agent_task("fix a.py", client, wd, REG, emitter=emitter)

    assert result["status"] == "completed"
    assert emitter.stages == [
        "session_started",
        "intake_started", "intake_complete",
        "analysis_started", "analysis_complete",
        "harness_started", "harness_complete",
        "review_started", "plan_approved",
        "step_started", "step_executed", "verify_started", "step_verification_failed",
        "step_retrying", "step_rollback",
        "step_started", "step_executed", "verify_started", "step_verified",
        "session_finalizing", "session_finalized",
    ]
    retrying = next(e for e in emitter.events if e.stage == "step_retrying")
    assert retrying.attempt == 2 and "2/3" in retrying.message


def test_progress_events_for_rollback(wd):
    emitter = RecordingEmitter()
    turns = exec_turns("v1", 1) + exec_turns("v2", 2) + exec_turns("v3", 3)
    client = RoutingClient(intake=[INTAKE], analysis=[PLAN], harness=[HARNESS], review=[APPROVE],
                           execution=turns, verify=[UNMET, UNMET, UNMET])

    result = run_agent_task("fix a.py", client, wd, REG, emitter=emitter)

    assert result["status"] == "rolled_back"
    assert emitter.stages[-2:] == ["session_rollback", "session_rolled_back"]
    assert "session_finalizing" not in emitter.stages
    assert emitter.stages.count("step_started") == 3
    assert emitter.stages.count("step_retrying") == 2


def test_progress_events_for_low_confidence_escalation(wd):
    emitter = RecordingEmitter()
    client = RoutingClient(intake=[{**INTAKE, "confidence_score": 0.2}])

    result = run_agent_task("???", client, wd, REG, emitter=emitter)

    assert result["status"] == "needs_human_review"
    assert emitter.stages == [
        "session_started",
        "intake_started", "intake_low_confidence", "analysis_failed",
        "human_review",
    ]


def test_progress_events_for_rejected_plan_then_replanning(wd):
    emitter = RecordingEmitter()
    client = RoutingClient(intake=[INTAKE], analysis=[PLAN, PLAN], harness=[HARNESS] * 2,
                           review=[REJECT, APPROVE], execution=exec_turns("new"), verify=[MET])

    result = run_agent_task("fix a.py", client, wd, REG, emitter=emitter)

    assert result["status"] == "completed"
    assert emitter.stages.count("harness_started") == 2
    assert "plan_rejected" in emitter.stages
    assert emitter.stages.index("plan_rejected") < emitter.stages.index("replanning")
    assert emitter.stages.index("replanning") < emitter.stages.index("plan_approved")
