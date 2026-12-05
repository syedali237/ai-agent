"""Scripted progress for ``agent --demo`` and the headless UI tests.

No model client is involved. The messages mirror the stages the real pipeline emits, so the
right-hand status panel can be exercised before any API call is made.
"""
from typing import Any, Dict, List

from helpers.events import ProgressEvent


def demo_events() -> List[ProgressEvent]:
    return [
        ProgressEvent("session_started", "Session started", "start", session_id="ses_demo"),
        ProgressEvent("intake_started", "Understanding request...", "start", session_id="ses_demo"),
        ProgressEvent("intake_complete", "Task understood", "ok", session_id="ses_demo",
                      data={"confidence": 0.91}),
        ProgressEvent("analysis_started", "Analyzing task...", "start", session_id="ses_demo"),
        ProgressEvent("analysis_complete", "Plan created", "ok", session_id="ses_demo",
                      data={"steps": 2}),
        ProgressEvent("harness_started", "Building harnesses + guardrails...", "start",
                      session_id="ses_demo"),
        ProgressEvent("harness_complete", "Harnesses ready", "ok", session_id="ses_demo",
                      data={"harnesses": 2}),
        ProgressEvent("review_started", "Reviewing plan independently...", "start",
                      session_id="ses_demo"),
        ProgressEvent("plan_approved", "Plan approved", "ok", session_id="ses_demo"),
        ProgressEvent("step_started", "Executing step 1/2: add slugify()", "start",
                      session_id="ses_demo", step_id=1, attempt=1),
        ProgressEvent("tool_started", "Running tool: read_file", "start", session_id="ses_demo",
                      step_id=1),
        ProgressEvent("tool_finished", "Tool finished: read_file", "info", session_id="ses_demo",
                      step_id=1),
        ProgressEvent("tool_started", "Running tool: write_file", "start", session_id="ses_demo",
                      step_id=1),
        ProgressEvent("tool_finished", "Tool finished: write_file", "info", session_id="ses_demo",
                      step_id=1),
        ProgressEvent("step_executed", "Step 1 executed", "ok", session_id="ses_demo", step_id=1),
        ProgressEvent("verify_started", "Verifying step 1...", "start", session_id="ses_demo",
                      step_id=1),
        ProgressEvent("verify_checks", "Hard checks passed", "ok", session_id="ses_demo", step_id=1),
        ProgressEvent("verify_judge_started", "Judge is reviewing...", "start", session_id="ses_demo",
                      step_id=1),
        ProgressEvent("step_verified", "Step 1 verified", "ok", session_id="ses_demo", step_id=1),
        ProgressEvent("step_started", "Executing step 2/2: add tests for slugify()", "start",
                      session_id="ses_demo", step_id=2, attempt=1),
        ProgressEvent("tool_blocked", "Blocked tool: delete_file (scope)", "warn",
                      session_id="ses_demo", step_id=2,
                      detail="delete_file is outside this step's guardrails"),
        ProgressEvent("tool_started", "Running tool: write_file", "start", session_id="ses_demo",
                      step_id=2),
        ProgressEvent("tool_finished", "Tool finished: write_file", "info", session_id="ses_demo",
                      step_id=2),
        ProgressEvent("step_executed", "Step 2 executed", "ok", session_id="ses_demo", step_id=2),
        ProgressEvent("verify_started", "Verifying step 2...", "start", session_id="ses_demo",
                      step_id=2),
        ProgressEvent("verify_checks", "Hard checks passed", "ok", session_id="ses_demo", step_id=2),
        ProgressEvent("verify_judge_started", "Judge is reviewing...", "start", session_id="ses_demo",
                      step_id=2),
        ProgressEvent("step_verified", "Step 2 verified", "ok", session_id="ses_demo", step_id=2),
        ProgressEvent("session_finalizing", "Finalizing session...", "start", session_id="ses_demo"),
        ProgressEvent("session_finalized", "Session finalized", "ok", session_id="ses_demo"),
    ]


def demo_result() -> Dict[str, Any]:
    return {
        "status": "completed",
        "session_id": "ses_demo",
        "steps": {
            1: {
                "attempts": 1,
                "verification": {
                    "verified": True,
                    "next_action": "proceed",
                    "confidence": 0.93,
                    "findings": [],
                },
            },
            2: {
                "attempts": 1,
                "verification": {
                    "verified": True,
                    "next_action": "proceed",
                    "confidence": 0.90,
                    "findings": [],
                },
            },
        },
    }


def demo_harnesses() -> Dict[int, Dict[str, Any]]:
    """A realistic harness pair so ``:harness`` can be tried in demo mode."""
    return {
        1: {
            "step_id": 1,
            "goal": "Add slugify() to src/utils.py",
            "execution_model": "demo/executor",
            "guardrails": {
                "scope": {
                    "allowed_tools": ["get_files_info", "get_file_content", "write_file"],
                    "allowed_read": ["src/utils.py"],
                    "allowed_write": ["src/utils.py"],
                    "forbidden_write": ["tests/test_utils.py"],
                },
                "limits": {
                    "tool_limits": {
                        "get_files_info": {"max_per_step": 5, "timeout_seconds": 10},
                        "get_file_content": {"max_per_step": 5, "timeout_seconds": 10},
                        "write_file": {"max_per_step": 2, "timeout_seconds": 10},
                    },
                    "max_duration_seconds": 120,
                },
                "content": {
                    "must_not_modify": [],
                    "must_preserve": ["src/utils.py"],
                },
            },
            "validation_checks": [
                {"name": "slugify", "check": "utils.slugify('Hello World') == 'hello-world'"},
            ],
            "rollback_plan": {"strategy": "restore the pre-step snapshot"},
            "success_criteria": ["src/utils.py defines slugify()"],
            "confidence_score": 0.92,
            "created_at": "2026-12-05T10:00:00",
        },
        2: {
            "step_id": 2,
            "goal": "Add tests for slugify()",
            "execution_model": "demo/executor",
            "guardrails": {
                "scope": {
                    "allowed_tools": ["get_files_info", "get_file_content", "write_file", "run_pytest"],
                    "allowed_read": ["src/utils.py", "tests/test_utils.py"],
                    "allowed_write": ["tests/test_utils.py"],
                    "forbidden_write": ["src/utils.py"],
                },
                "limits": {
                    "tool_limits": {
                        "get_files_info": {"max_per_step": 5, "timeout_seconds": 10},
                        "get_file_content": {"max_per_step": 5, "timeout_seconds": 10},
                        "write_file": {"max_per_step": 2, "timeout_seconds": 10},
                        "run_pytest": {"max_per_step": 1, "timeout_seconds": 60},
                    },
                    "max_duration_seconds": 120,
                },
                "content": {
                    "must_not_modify": ["src/utils.py"],
                    "must_preserve": ["tests/test_utils.py"],
                },
            },
            "validation_checks": [
                {"name": "pytest", "check": "run_pytest('tests/test_utils.py') returns exit code 0"},
            ],
            "rollback_plan": {"strategy": "restore the pre-step snapshot"},
            "success_criteria": ["tests/test_utils.py covers slugify()"],
            "confidence_score": 0.88,
            "created_at": "2026-12-05T10:00:00",
        },
    }

