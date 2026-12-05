"""The staged agent loop: intake -> analyze -> harness -> review -> (execute -> verify) per step -> finalize.

Policy implemented here (see .claude/skills/dynamic-harness/SKILL.md):
  - plan rejected: re-analyze with the reviewer's findings, max MAX_PLAN_ATTEMPTS, then human review
  - step fails (execution failed/blocked, or verification says retry): undo that step, retry up to
    MAX_STEP_RETRIES with the failure as feedback; then undo the whole session
  - verification says rollback: undo the whole session. If anything cannot be undone -> human review
  - verification says escalate / runaway tool / low confidence: stop, change nothing more, human review
  - FINALIZED only after the last step passed verification

Progress events are emitted through an optional ProgressEmitter. The default NullEmitter keeps
existing callers and tests unchanged; a UI can subscribe without the pipeline importing it.
"""
import logging
from dataclasses import asdict
from typing import Any, Dict, Optional

from helpers.analyse_input import AnalysisError, analyze_task, run_analysis
from helpers.events import NullEmitter, ProgressEmitter, ProgressEvent
from helpers.execution import cleanup_session, execute_step, rollback_journal
from helpers.generate_harness import run_harness_generation
from helpers.llm import LLMError, check_role_independence
from helpers.session_memory import MAX_PLAN_ATTEMPTS, MAX_STEP_RETRIES, SessionMemory, SessionState
from helpers.tool_registry import ToolSpec, load_registry
from helpers.verify_harness import review_gate
from helpers.verify_step import verify_step

log = logging.getLogger(__name__)


def _event(emitter: ProgressEmitter, stage: str, message: str, status: str = "info", **kwargs) -> None:
    emitter.emit(ProgressEvent(stage=stage, message=message, status=status, **kwargs))


def _short(text: str, limit: int = 120) -> str:
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _human_review(emitter: ProgressEmitter, sid: str, reason: str) -> None:
    _event(emitter, "human_review", f"Needs human review: {_short(reason)}", "error",
           session_id=sid, detail=reason)


def _escalate(memory: SessionMemory, sid: str, reason: str, *, emitter: Optional[ProgressEmitter] = None,
              **extra) -> Dict[str, Any]:
    """Stop for a human. Deliberately does NOT undo anything: the snapshots and journal are kept."""
    emitter = emitter or NullEmitter()
    memory.transition(sid, SessionState.NEEDS_HUMAN_REVIEW)
    log.warning("session %s needs human review: %s", sid, reason)
    _human_review(emitter, sid, reason)
    return {"status": "needs_human_review", "session_id": sid, "reason": reason,
            "pending_journal_entries": len(memory.get(f"session:{sid}:journal") or []), **extra}


def _rollback_all(task, memory: SessionMemory, working_dir: str, reason: str, *,
                  emitter: Optional[ProgressEmitter] = None, **extra) -> Dict[str, Any]:
    emitter = emitter or NullEmitter()
    sid = task.session_id
    _event(emitter, "session_rollback", "Rolling back session...", "start", session_id=sid, detail=reason)
    reports = rollback_journal(task, memory, working_dir)
    if all(r["ok"] for r in reports):
        memory.transition(sid, SessionState.ROLLED_BACK)
        cleanup_session(memory, sid)
        log.warning("session %s rolled back: %s", sid, reason)
        _event(emitter, "session_rolled_back", "Session rolled back", "warn", session_id=sid, detail=reason)
        return {"status": "rolled_back", "session_id": sid, "reason": reason, "rollback": reports, **extra}
    memory.transition(sid, SessionState.NEEDS_HUMAN_REVIEW)  # something could not be undone
    full_reason = f"{reason}; rollback incomplete: " + "; ".join(r["detail"] for r in reports if not r["ok"])
    _human_review(emitter, sid, full_reason)
    return {"status": "needs_human_review", "session_id": sid, "rollback": reports, **extra,
            "reason": full_reason}


def run_agent_task(user_prompt: str, client, working_dir: str, registry: Optional[Dict[str, ToolSpec]] = None,
                   memory: Optional[SessionMemory] = None,
                   emitter: Optional[ProgressEmitter] = None) -> Dict[str, Any]:
    check_role_independence()  # misconfiguration raises here, before anything runs
    emitter = emitter or NullEmitter()
    memory = memory if memory is not None else SessionMemory()
    registry = registry if registry is not None else load_registry()
    sid = memory.start_session(user_prompt)
    _event(emitter, "session_started", "Session started", "start", session_id=sid)
    try:
        return _run_session(sid, user_prompt, client, working_dir, registry, memory, emitter)
    except LLMError as e:  # provider down, bad key, malformed reply: stop and keep state for a human
        return _escalate(memory, sid, f"model API error: {e}", emitter=emitter)


def _run_session(sid: str, user_prompt: str, client, working_dir: str, registry: Dict[str, ToolSpec],
                 memory: SessionMemory, emitter: ProgressEmitter) -> Dict[str, Any]:
    # Stages 1-2: intake + analysis
    analysis = run_analysis(user_prompt, sid, memory, client, emitter=emitter)
    if analysis["status"] != "analyzed":
        _human_review(emitter, sid, analysis["reason"])
        return {"status": "needs_human_review", "session_id": sid, "reason": analysis["reason"]}
    task, plan = analysis["task"], analysis["plan"]

    # Stages 3-4: harness generation + plan review, re-planning on rejection
    findings = None
    last_reason = None
    for _ in range(MAX_PLAN_ATTEMPTS):
        if findings:
            _event(emitter, "replanning", "Re-planning after review findings...", "info", session_id=sid)
            try:
                plan = analyze_task(task, memory, client, review_findings=findings)
            except (AnalysisError, ValueError) as e:
                return _escalate(memory, sid, f"re-analysis failed: {e}", emitter=emitter)
        _event(emitter, "harness_started", "Building harnesses + guardrails...", "start", session_id=sid)
        generated = run_harness_generation(task, plan, memory, client, registry, review_findings=findings,
                                           escalate=False)
        if generated["status"] == "failed":
            # A harness that cannot be built usually means the plan is inconsistent (e.g. a read-only step
            # that needs to write), so re-plan with that as feedback instead of stopping at once.
            last_reason = generated["reason"]
            _event(emitter, "harness_failed", "Harness generation failed", "warn", session_id=sid,
                   detail=last_reason)
            findings = [{"severity": "critical", "issue": last_reason, "recommendation":
                         "Re-plan so each step's type fits what it must do (only code_addition, refactor and "
                         "testing steps may write files) and use as few steps as the task needs."}]
            continue
        _event(emitter, "harness_complete", "Harnesses ready", "ok", session_id=sid,
               data={"harnesses": len(generated["harnesses"]), "steps": len(plan["substeps"])})
        _event(emitter, "review_started", "Reviewing plan independently...", "start", session_id=sid)
        gate = review_gate(task, plan, memory, client, {s: asdict(h) for s, h in generated["harnesses"].items()})
        if gate["status"] == "approved":
            _event(emitter, "plan_approved", "Plan approved", "ok", session_id=sid)
            break
        if gate["status"] == "needs_human_review":
            _human_review(emitter, sid, gate["reason"])
            return {"status": "needs_human_review", "session_id": sid, "reason": gate["reason"]}
        findings = gate["review"]["findings"]
        _event(emitter, "plan_rejected", "Plan rejected — re-planning", "warn", session_id=sid,
               data={"findings": findings})
        memory.transition(sid, SessionState.ANALYZED)
    else:
        return _escalate(memory, sid, last_reason or "plan was never approved", emitter=emitter)

    # Stages 5-6: execute and verify one step at a time
    steps: Dict[int, Dict[str, Any]] = {}
    total_steps = len(plan["substeps"])
    for step in plan["substeps"]:
        step_id = step["step_id"]
        goal = step.get("goal", "")
        feedback: Optional[str] = None
        steps[step_id] = {"attempts": 0}
        for attempt in range(MAX_STEP_RETRIES + 1):
            steps[step_id]["attempts"] = attempt + 1
            _event(emitter, "step_started", f"Executing step {step_id}/{total_steps}: {goal}", "start",
                   session_id=sid, step_id=step_id, attempt=attempt + 1,
                   data={"total_steps": total_steps})
            run = execute_step(step_id, task, memory, client, working_dir, registry, feedback)

            if run["status"] in ("blocked_low_confidence", "blocked_dependency"):
                _event(emitter, "step_blocked", f"Step {step_id} blocked", "error", session_id=sid,
                       step_id=step_id, detail=run["reason"])
                return _escalate(memory, sid, run["reason"], emitter=emitter, failed_step=step_id, steps=steps)
            if run.get("possible_runaway_tool"):
                _event(emitter, "step_blocked", f"Step {step_id} blocked: tool may still be running", "error",
                       session_id=sid, step_id=step_id, detail=run["reason"])
                return _escalate(memory, sid, run["reason"], emitter=emitter, failed_step=step_id, steps=steps)

            if run["status"] == "completed":
                _event(emitter, "step_executed", f"Step {step_id} executed", "ok", session_id=sid,
                       step_id=step_id, attempt=attempt + 1)
                _event(emitter, "verify_started", f"Verifying step {step_id}...", "start", session_id=sid,
                       step_id=step_id, attempt=attempt + 1)
                verdict = verify_step(step_id, task, memory, client, working_dir, registry)
                steps[step_id]["verification"] = verdict
                action = verdict["next_action"]
                if action == "proceed":
                    _event(emitter, "step_verified", f"Step {step_id} verified", "ok", session_id=sid,
                           step_id=step_id, attempt=attempt + 1)
                    break
                _event(emitter, "step_verification_failed", f"Step {step_id} verification failed", "warn",
                       session_id=sid, step_id=step_id, attempt=attempt + 1,
                       detail="; ".join(verdict["findings"]) or "verification failed")
                feedback = "; ".join(verdict["findings"]) or "verification failed"
            else:
                _event(emitter, "step_failed", f"Step {step_id} failed", "warn", session_id=sid,
                       step_id=step_id, attempt=attempt + 1, detail=run["reason"])
                action = "retry"
                feedback = f"execution {run['status']}: {run['reason']}"

            if action == "escalate":
                return _escalate(memory, sid, feedback, emitter=emitter, failed_step=step_id, steps=steps)
            if action == "retry" and attempt < MAX_STEP_RETRIES:
                _event(emitter, "step_retrying",
                       f"Retrying step {step_id} (attempt {attempt + 2}/{MAX_STEP_RETRIES + 1})...",
                       "warn", session_id=sid, step_id=step_id, attempt=attempt + 2)
                _event(emitter, "step_rollback", f"Undoing step {step_id}...", "start", session_id=sid,
                       step_id=step_id)
                undone = rollback_journal(task, memory, working_dir, step_id)  # clean slate for the retry
                if not all(r["ok"] for r in undone):
                    return _escalate(memory, sid, "cannot cleanly undo the failed attempt: "
                                     + "; ".join(r["detail"] for r in undone if not r["ok"]),
                                     emitter=emitter, failed_step=step_id, steps=steps)
                continue
            return _rollback_all(task, memory, working_dir, feedback, emitter=emitter,
                                 failed_step=step_id, steps=steps)

    _event(emitter, "session_finalizing", "Finalizing session...", "start", session_id=sid)
    memory.transition(sid, SessionState.FINALIZED)  # only reachable after the last step verified
    cleanup_session(memory, sid)
    _event(emitter, "session_finalized", "Session finalized", "ok", session_id=sid)
    return {"status": "completed", "session_id": sid, "steps": steps}
