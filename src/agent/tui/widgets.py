"""Widgets for the two panes: a markdown transcript on the left, live status on the right."""
import json
from typing import Any, Dict, List, Optional

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.widgets import Markdown, RichLog, Static

from helpers.events import ProgressEvent

STATUS_ICONS = {"start": "▸", "info": "·", "ok": "✓", "warn": "⚠", "error": "✗"}
STATUS_STYLES = {
    "start": "cyan",
    "info": "dim",
    "ok": "green",
    "warn": "yellow",
    "error": "bold red",
}


def status_line(event: ProgressEvent) -> Text:
    icon = STATUS_ICONS.get(event.status, "·")
    style = STATUS_STYLES.get(event.status, "")
    line = Text()
    line.append(f"{icon} ", style=style)
    line.append(event.message, style=style if event.status in ("warn", "error") else "")
    if event.step_id is not None:
        line.append(f"   step {event.step_id}", style="dim")
    if event.attempt is not None and event.attempt > 1:
        line.append(f" · attempt {event.attempt}", style="dim")
    return line


def _short_path(path: str, limit: int = 38) -> str:
    if len(path) <= limit:
        return path
    return "…" + path[-(limit - 1):]


def _short_id(session_id: Optional[str]) -> str:
    if not session_id:
        return "—"
    return session_id if len(session_id) <= 18 else session_id[:17] + "…"


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _fmt_list(value: Any) -> str:
    if not value:
        return "(none)"
    if isinstance(value, dict):
        return ", ".join(f"{k}: {v}" for k, v in value.items()) or "(none)"
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(item) for item in value) or "(none)"
    return str(value)


def _fmt_limits(limits: Dict[str, Any]) -> str:
    parts = []
    for tool, config in (limits.get("tool_limits") or {}).items():
        parts.append(
            f"{tool} ≤{config.get('max_per_step', '?')}/"
            f"{config.get('timeout_seconds', '?')}s"
        )
    if limits.get("max_duration_seconds") is not None:
        parts.append(f"total ≤{limits['max_duration_seconds']}s")
    return " · ".join(parts) or "(none)"


def _fmt_mapping(value: Any) -> str:
    if isinstance(value, dict):
        return " · ".join(f"{key}: {item}" for key, item in value.items()) or "(none)"
    return str(value) if value else "(none)"


def _md_safe(text: Any) -> str:
    """Escape angle brackets so Markdown does not treat text like ``<step>`` as HTML."""
    return str(text).replace("<", "&lt;").replace(">", "&gt;")


class ConversationLog(VerticalScroll):
    """Markdown-rendered transcript of prompts, results, and inspection output.

    Each logical message is mounted as its own ``Markdown`` widget, so headings, lists, and
    fenced code blocks render properly instead of as plain text. ``history`` keeps the plain
    transcript used by tests and by debugging helpers.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.history: List[str] = []

    def _emit(self, markdown: str, history: List[str], css_class: str = "") -> None:
        self.history.extend(history)
        classes = f"message {css_class}".strip()
        self.mount(Markdown(markdown, classes=classes))
        self.call_after_refresh(self.scroll_end, animate=False)

    def add_user(self, prompt: str) -> None:
        self._emit(f"**you ›** {_md_safe(prompt)}", [f"you › {prompt}"], "user")

    def add_system(self, message: str) -> None:
        self._emit(f"*{_md_safe(message)}*", [f"· {message}"], "system")

    def add_error(self, message: str) -> None:
        self._emit(f"**✗ {_md_safe(message)}**", [f"✗ {message}"], "error")

    def add_result(self, result: Dict[str, Any]) -> None:
        status = result.get("status", "unknown")
        reason = result.get("reason")
        session_id = result.get("session_id")

        if status == "completed":
            title = "✓ Turn complete"
        elif status == "rolled_back":
            title = "⚠ Turn rolled back"
        elif status == "needs_human_review":
            title = "! Needs human review"
        else:
            title = f"• Turn finished: {status}"

        history = [title + (f"   {session_id}" if session_id else "")]
        lines = [f"### {title}"]
        if session_id:
            lines.extend(["", f"`{session_id}`"])
        if reason:
            lines.extend(["", f"**Reason:** {_md_safe(reason)}"])
            history.append(f"  {reason}")

        failed_step = result.get("failed_step")
        if failed_step is not None:
            lines.append("")
            lines.append(f"**Failed at step:** {failed_step}")
            history.append(f"  failed at step {failed_step}")
        pending = result.get("pending_journal_entries")
        if pending:
            lines.append("")
            lines.append(
                f"**Pending journal entries:** {pending} — left in place for a human to inspect."
            )
            history.append(f"  pending journal entries: {pending}")

        steps = result.get("steps") or {}
        if steps:
            lines.append("")
            for step_id, info in sorted(steps.items(), key=lambda item: _as_int(item[0])):
                verdict = info.get("verification") or {}
                text = (
                    f"step {step_id} · attempts {info.get('attempts', '?')}"
                    f" · verified {verdict.get('verified')}"
                    f" · {verdict.get('next_action', '—')}"
                    f" · confidence {verdict.get('confidence', '—')}"
                )
                lines.append(f"- {text}")
                history.append(f"  {text}")
                for finding in verdict.get("findings") or []:
                    lines.append(f"  - {_md_safe(finding)}")
                    history.append(f"    {finding}")

        rollback = result.get("rollback") or []
        if rollback:
            lines.extend(["", "#### Rollback"])
            history.append("  rollback:")
            for report in rollback:
                outcome = "ok" if report.get("ok") else "FAILED"
                strategy = report.get("strategy") or "no snapshot"
                text = (
                    f"seq {report.get('seq', '?')} · {report.get('tool', '?')}"
                    f" · {strategy} · {outcome}"
                )
                detail = report.get("detail")
                if detail:
                    text += f" — {detail}"
                lines.append(f"- {_md_safe(text)}")
                history.append(f"    {text}")

        self._emit("\n".join(lines), history, "result")

    def add_plan(self, record: Dict[str, Any]) -> None:
        """Render the stored analysis plan (``session:{id}:plan``)."""
        analysis = record.get("analysis") if isinstance(record.get("analysis"), dict) else record
        version = record.get("version")
        title = "### plan" + (f" · v{version}" if version else "")
        lines = [title]
        history = [f"── plan{f' v{version}' if version else ''} ──"]

        summary = analysis.get("task_summary")
        if summary:
            lines.extend(["", f"**Summary:** {_md_safe(summary)}"])
            history.append(f"  summary     {summary}")
        for label, key in (
            ("Risks", "risks_identified"),
            ("Dependencies", "dependencies"),
            ("Must not break", "must_not_break"),
        ):
            value = analysis.get(key)
            if value:
                lines.append(f"- **{label}:** {_md_safe(_fmt_list(value))}")
                history.append(f"  {label.lower():<11}{_fmt_list(value)}")

        substeps = analysis.get("substeps") or []
        if substeps:
            lines.append("\n#### steps")
            for step in substeps:
                step_id = step.get("step_id", "?")
                goal = step.get("goal", "")
                meta = " · ".join(
                    str(part)
                    for part in (
                        step.get("type"),
                        f"effort {step.get('estimated_effort')}"
                        if step.get("estimated_effort") is not None else None,
                        f"confidence {step.get('confidence_score')}"
                        if step.get("confidence_score") is not None else None,
                    )
                    if part
                )
                lines.append(f"- **step {step_id}** · {_md_safe(goal)}")
                if meta:
                    lines.append(f"  - {_md_safe(meta)}")
                if step.get("rollback_hint"):
                    lines.append(f"  - rollback: {_md_safe(step['rollback_hint'])}")
                history.append(f"step {step_id} · {goal}")

        self._emit("\n".join(lines), history, "plan")

    def add_review(self, review: Dict[str, Any]) -> None:
        """Render the stored independent plan review (``session:{id}:review``)."""
        approved = review.get("final_approved", review.get("approved"))
        title = "### plan review · " + ("approved" if approved else "not approved")
        lines = [title]
        history = [f"── plan review · {'approved' if approved else 'not approved'} ──"]

        def kv(label: str, value: Any) -> None:
            lines.append(f"- **{label}:** {_md_safe(value)}")
            history.append(f"  {label:<11}{value}")

        kv("model says", review.get("approved"))
        kv("final", review.get("final_approved"))
        kv("plan confidence", review.get("plan_confidence"))
        kv("adjustment", review.get("confidence_adjustment"))
        findings = review.get("findings") or []
        if findings:
            lines.append("\n#### findings")
            for finding in findings:
                severity = finding.get("severity", "info") if isinstance(finding, dict) else "info"
                issue = finding.get("issue", "") if isinstance(finding, dict) else str(finding)
                recommendation = finding.get("recommendation", "") if isinstance(finding, dict) else ""
                text = f"**{severity}** · {_md_safe(issue)}"
                if recommendation:
                    text += f" → {_md_safe(recommendation)}"
                lines.append(f"- {text}")
                history.append(f"  {severity}: {issue}")
        else:
            lines.extend(["", "_No findings._"])
            history.append("  findings    (none)")

        self._emit("\n".join(lines), history, "review")

    def add_execution_log(self, logs: Dict[Any, Dict[str, Any]]) -> None:
        """Render what the executor did for each step (``session:{id}:execution_log``)."""
        if not logs:
            self.add_system("No execution log yet.")
            return
        lines = [f"### execution log · {len(logs)} step(s)"]
        history = [f"── execution log · {len(logs)} step(s) ──"]
        for step_id, log in sorted(logs.items(), key=lambda item: _as_int(item[0])):
            log = log or {}
            lines.extend([
                "",
                f"#### step {step_id} · {log.get('status', '?')} · {log.get('duration_seconds', '?')}s",
            ])
            history.append(f"step {step_id} · {log.get('status', '?')}")
            changed = log.get("changed_files") or {}
            if isinstance(changed, dict):
                changed_text = _fmt_mapping(changed)
            else:
                changed_text = _fmt_list(changed)
            lines.append(
                f"- mode {log.get('validation_mode', '?')} · "
                f"violations {log.get('violations', '?')} · "
                f"tokens {log.get('input_tokens', '?')}/{log.get('output_tokens', '?')}"
            )
            lines.append(f"- changed: {_md_safe(changed_text)}")
            history.append(f"  changed     {changed_text}")
            if log.get("reason"):
                lines.append(f"- reason: {_md_safe(log['reason'])}")
                history.append(f"  reason      {log['reason']}")
            final_text = " ".join(str(log.get("final_text") or "").split())
            if final_text:
                if len(final_text) > 240:
                    final_text = final_text[:239] + "…"
                lines.append(f"- final: {_md_safe(final_text)}")
                history.append(f"  final       {final_text}")
            calls = log.get("tool_calls") or []
            if calls:
                lines.append("- calls:")
                for call in calls:
                    outcome = call.get("blocked") or call.get("result") or ""
                    outcome = " ".join(str(outcome).split())
                    if len(outcome) > 140:
                        outcome = outcome[:139] + "…"
                    label = f"{call.get('tool', '?')} {json.dumps(call.get('args', {}), default=str)}"
                    if len(label) > 140:
                        label = label[:139] + "…"
                    lines.append(f"  - `{_md_safe(label)}` → {_md_safe(outcome)}")
                    history.append(f"    {label} -> {outcome}")
            else:
                lines.append("- calls: (none)")
        self._emit("\n".join(lines), history, "log")

    def add_turns(self, turns: List[Any]) -> None:
        """Render the chat's own per-turn records."""
        if not turns:
            self.add_system("No turns yet.")
            return
        lines = [f"### turns · {len(turns)}"]
        history = [f"── turns · {len(turns)} ──"]
        for turn in turns:
            label = " ".join(str(turn.prompt).split())
            if len(label) > 80:
                label = label[:79] + "…"
            lines.append(f"- **{turn.index}.** {_md_safe(label)}")
            detail = f"  - {turn.status}"
            if turn.session_id:
                detail += f" · `{turn.session_id}`"
            if turn.changed_files:
                detail += f" · changed {', '.join(turn.changed_files)}"
            lines.append(detail)
            history.append(f"{turn.index}. {label} · {turn.status}")
        self._emit("\n".join(lines), history, "turns")

    def add_context(self, context: str, enabled: bool) -> None:
        """Show what a follow-up prompt will carry from earlier turns."""
        state = "on" if enabled else "off"
        if not context:
            self.add_system(f"Context injection is {state}; there are no prior turns yet.")
            return
        lines = [f"### context · {state}", "```text", context, "```"]
        history = [f"── context · {state} ──", context]
        self._emit("\n".join(lines), history, "context")

    def add_harnesses(
        self, harnesses: Dict[Any, Dict[str, Any]], only_step: Optional[int] = None
    ) -> int:
        """Print a readable harness summary and return how many steps were shown."""
        entries = []
        for key, harness in (harnesses or {}).items():
            step_id = _as_int(harness.get("step_id", key))
            if only_step is not None and step_id != only_step:
                continue
            entries.append((step_id, harness))
        entries.sort(key=lambda item: item[0])
        if not entries:
            return 0

        history = [f"── harness · {len(entries)} step(s) ──"]
        lines = [f"### harness · {len(entries)} step(s)"]

        def kv(label: str, value: Any) -> None:
            lines.append(f"- **{label}:** {_md_safe(value)}")
            history.append(f"  {label:<11}{value}")

        for step_id, harness in entries:
            goal = harness.get("goal", "")
            lines.extend(["", f"#### step {step_id} · {_md_safe(goal)}"])
            history.append(f"step {step_id} · {goal}")

            guardrails = harness.get("guardrails") or {}
            scope = guardrails.get("scope") or {}
            limits = guardrails.get("limits") or {}
            content = guardrails.get("content") or {}

            kv("model", harness.get("execution_model", "—"))
            kv("confidence", harness.get("confidence_score", "—"))
            kv("tools", _fmt_list(scope.get("allowed_tools")))
            kv("read", _fmt_list(scope.get("allowed_read")))
            kv("write", _fmt_list(scope.get("allowed_write")))
            if scope.get("forbidden_write"):
                kv("no-write", _fmt_list(scope.get("forbidden_write")))
            kv("limits", _fmt_limits(limits))
            if content.get("must_not_modify"):
                kv("no-modify", _fmt_list(content.get("must_not_modify")))
            kv("preserve", _fmt_list(content.get("must_preserve")))

            checks = harness.get("validation_checks") or []
            formatted_checks = [
                f"{item.get('name', 'check')}: {item.get('check', '')}"
                if isinstance(item, dict) else str(item)
                for item in checks
            ]
            kv("checks", "; ".join(formatted_checks) or "(none)")
            kv("rollback", _fmt_mapping(harness.get("rollback_plan")))
            kv("success", _fmt_list(harness.get("success_criteria")))

        self._emit("\n".join(lines), history, "harness")
        return len(entries)

    def add_raw(self, payload: Any) -> None:
        text = json.dumps(payload, indent=2, default=str)
        self._emit(f"```json\n{text}\n```", [text], "raw")

    def clear_history(self) -> None:
        self.history.clear()
        self.remove_children()


class CommandFooter(Static):
    """A one-line cheat sheet pinned to the bottom of the screen."""

    COMMANDS = (
        ":help", ":status", ":harness", ":plan", ":review", ":log", ":turns",
        ":context", ":dump", ":clear", ":quit",
    )
    KEYS = "ctrl+q quit · ctrl+l clear · f1 help"

    def __init__(self, **kwargs: Any) -> None:
        line = Text(no_wrap=True, overflow="ellipsis")
        line.append(" commands ", style="bold")
        for index, command in enumerate(self.COMMANDS):
            if index:
                line.append(" · ", style="dim")
            line.append(command, style="cyan")
        line.append("   keys ", style="bold")
        line.append(self.KEYS, style="dim")
        super().__init__(line, **kwargs)
        self.text_content = line.plain


class StatusPanel(Vertical):
    """Fixed session header plus a scrolling log of pipeline events."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.header_view = Static(id="status-header")
        self.log_view = RichLog(id="status-log", wrap=True, markup=False, min_width=1)
        self.history: List[ProgressEvent] = []
        self.workspace = ""
        self.state = "idle"
        self.session_id: Optional[str] = None
        self.detail = ""

    def compose(self) -> ComposeResult:
        yield self.header_view
        yield self.log_view

    def on_mount(self) -> None:
        self.refresh_header()

    def set_workspace(self, workspace: str) -> None:
        self.workspace = workspace
        self.refresh_header()

    def set_state(self, state: str, session_id: Optional[str] = None,
                  detail: Optional[str] = None) -> None:
        self.state = state
        if session_id:
            self.session_id = session_id
        if detail is not None:
            self.detail = detail
        self.refresh_header()

    def refresh_header(self) -> None:
        state_style = {
            "idle": "dim",
            "working": "bold cyan",
            "completed": "bold green",
            "finalized": "bold green",
            "rolled_back": "bold yellow",
            "needs_human_review": "bold yellow",
            "error": "bold red",
        }.get(self.state, "bold")

        header = Text(no_wrap=True, overflow="ellipsis")
        header.append("AGENT STATUS\n", style="bold")
        header.append("state     ", style="dim")
        header.append(self.state.replace("_", " "), style=state_style)
        header.append("\nsession   ", style="dim")
        header.append(_short_id(self.session_id))
        header.append("\nworkspace ", style="dim")
        header.append(_short_path(self.workspace) if self.workspace else "—")
        if self.detail:
            header.append("\nreason    ", style="dim")
            header.append(_short_path(self.detail, limit=46))
        self.header_view.update(header)

    def begin_turn(self, index: int, prompt: str) -> None:
        label = " ".join(prompt.split())
        if len(label) > 46:
            label = label[:45] + "…"
        self.detail = ""
        self.refresh_header()
        self.log_view.write(Text(f"── turn {index} · {label} ──", style="dim"))
        self.log_view.scroll_end(animate=False)

    def add(self, event: ProgressEvent) -> None:
        self.history.append(event)
        if event.session_id:
            self.session_id = event.session_id
        if event.stage == "human_review":
            self.state = "needs_human_review"
            self.detail = event.detail or event.message
        elif event.stage == "session_rolled_back":
            self.state = "rolled_back"
            self.detail = event.detail or event.message
        elif event.stage == "session_finalized":
            self.state = "finalized"
        elif event.stage != "log":
            self.state = "working"
        self.log_view.write(status_line(event))
        self.log_view.scroll_end(animate=False)
        self.refresh_header()

    @property
    def stages(self) -> List[str]:
        return [event.stage for event in self.history]

    def clear_history(self) -> None:
        self.history.clear()
        self.detail = ""
        self.log_view.clear()
