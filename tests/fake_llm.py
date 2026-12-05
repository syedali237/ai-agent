"""Deterministic fake model client shared by the pipeline and TUI tests.

Replies are routed by which stage is calling, so ``run_agent_task`` can be driven end to end
without an API key. The client is stateful: each role has a queue of scripted replies, and
``prompts`` records every prompt it saw so tests can inspect the follow-up context.
"""
import json
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

from helpers.tool_registry import BUILTIN_TOOLS

REG = dict(BUILTIN_TOOLS)

INTAKE = {
    "task_category": "bug_fix",
    "target_files": ["src/a.py"],
    "success_criteria": ["a.py updated"],
    "constraints": [],
    "risk_level": "low",
    "estimated_complexity": 1,
    "assumptions": [],
    "confidence_score": 0.9,
}
PLAN = {
    "task_summary": "edit",
    "risks_identified": [],
    "dependencies": [],
    "must_not_break": [],
    "substeps": [
        {
            "step_id": 1,
            "goal": "edit src/a.py",
            "type": "refactor",
            "dependencies": [],
            "estimated_effort": 1,
            "rollback_hint": "restore snapshot",
            "confidence_score": 0.9,
        }
    ],
}
HARNESS = {
    "guardrails": {
        "scope": {
            "allowed_tools": ["get_file_content", "write_file"],
            "allowed_read": ["src/**"],
            "allowed_write": ["src/*.py"],
            "forbidden_write": [],
        },
        "limits": {
            "tool_limits": {"get_file_content": {"max_per_step": 3}, "write_file": {"max_per_step": 2}},
            "max_duration_seconds": 30,
        },
        "content": {"must_not_modify": [], "must_preserve": ["public api"]},
    },
    "validation_checks": [{"name": "diff", "check": "a.py contains the change"}],
    "rollback_plan": {"actions": ["restore a.py"], "test_rollback": "compare"},
    "success_criteria": ["a.py updated"],
    "confidence_score": 0.95,
}
APPROVE = {"approved": True, "findings": [], "confidence_adjustment": 0.0}
REJECT = {
    "approved": False,
    "findings": [{"severity": "warning", "issue": "too vague", "recommendation": "x"}],
    "confidence_adjustment": 0.0,
}
MATCHES = {"met": True, "evidence": "does what the user asked"}
MET = {
    "criteria": [{"index": 0, "met": True, "evidence": "diff shows it"}],
    "confidence": 0.9,
    "findings": [],
    "matches_request": MATCHES,
}
UNMET = {
    "criteria": [{"index": 0, "met": False, "evidence": "not in diff"}],
    "confidence": 0.9,
    "findings": [],
    "next_action_if_failed": "retry",
    "matches_request": MATCHES,
}


def text(value: str):
    return SimpleNamespace(type="text", text=value)


def write(content: str, n: int = 1):
    return [
        SimpleNamespace(
            type="tool_use",
            id=f"t{n}",
            name="write_file",
            input={"file_path": "src/a.py", "content": content},
        )
    ]


def exec_turns(content: str, n: int = 1):
    return [write(content, n), [text(f"wrote {content}")]]


class RoutingClient:
    """A fake client whose replies depend on the prompt that is asking."""

    ROLES = (
        ("Parse this user request", "intake"),
        ("analyzing this task", "analysis"),
        ("Generate a harness", "harness"),
        ("independent safety reviewer", "review"),
        ("independent verifier", "verify"),
    )

    def __init__(self, **roles: List[Any]):
        self.roles = {key: list(value) for key, value in roles.items()}
        self.seen: List[str] = []
        self.prompts: List[Tuple[str, str]] = []
        self.messages = self

    def create(self, **kw):
        prompt = kw["messages"][0]["content"]
        role = "execution" if "tools" in kw else next(
            name for needle, name in self.ROLES if needle in prompt
        )
        self.seen.append(role)
        self.prompts.append((role, prompt))
        reply = self.roles[role].pop(0)
        blocks = reply if role == "execution" else [text(json.dumps(reply))]
        return SimpleNamespace(
            content=blocks,
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        )


def seed_workspace(path) -> str:
    """Create the small ``src/a.py`` workspace the scripted plan edits."""
    (path / "src").mkdir(parents=True, exist_ok=True)
    (path / "src" / "a.py").write_text("old", encoding="utf-8")
    return str(path)
