"""Widgets for the two panes: conversation on the left, live status on the right."""
import json
from typing import Any, Dict, List, Optional

from rich.pretty import Pretty
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import RichLog, Static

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


class ConversationLog(RichLog):
    """Transcript of user prompts and turn results."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(wrap=True, markup=False, min_width=1, **kwargs)
        self.history: List[str] = []

    def add_user(self, prompt: str) -> None:
        self.history.append(f"you › {prompt}")
        line = Text()
        line.append("you › ", style="bold cyan")
        line.append(prompt)
        self.write(line)

    def add_system(self, message: str) -> None:
        self.history.append(f"· {message}")
        self.write(Text(f"· {message}", style="dim"))

    def add_error(self, message: str) -> None:
        self.history.append(f"✗ {message}")
        self.write(Text(f"✗ {message}", style="bold red"))

    def add_result(self, result: Dict[str, Any]) -> None:
        status = result.get("status", "unknown")
        reason = result.get("reason")
        session_id = result.get("session_id")

        line = Text()
        if status == "completed":
            line.append("✓ Turn complete", style="bold green")
        elif status == "rolled_back":
            line.append("⚠ Turn rolled back", style="bold yellow")
        elif status == "needs_human_review":
            line.append("! Needs human review", style="bold yellow")
        else:
            line.append(f"• Turn finished: {status}", style="bold")
        if session_id:
            line.append(f"   {session_id}", style="dim")
        self.write(line)
        self.history.append(line.plain)

        if reason:
            self.write(Text(f"  {reason}", style="yellow"))
            self.history.append(f"  {reason}")

        for step_id, info in sorted((result.get("steps") or {}).items(), key=lambda item: int(item[0])):
            verdict = info.get("verification") or {}
            line = Text("  ")
            line.append(f"step {step_id}", style="bold")
            line.append(
                f" · attempts {info.get('attempts', '?')}"
                f" · verified {verdict.get('verified')}"
                f" · {verdict.get('next_action', '—')}"
                f" · confidence {verdict.get('confidence', '—')}",
                style="dim",
            )
            self.write(line)
            self.history.append(line.plain)
            for finding in verdict.get("findings") or []:
                self.write(Text(f"    {finding}", style="yellow"))
                self.history.append(f"    {finding}")

    def add_harnesses(self, harnesses: Dict[Any, Dict[str, Any]], only_step: Optional[int] = None) -> int:
        """Print a readable harness summary and return how many steps were shown."""
        entries = []
        for key, harness in (harnesses or {}).items():
            try:
                step_id = int(key)
            except (TypeError, ValueError):
                step_id = harness.get("step_id", key)
            if only_step is not None and step_id != only_step:
                continue
            entries.append((step_id, harness))
        entries.sort(key=lambda item: int(item[0]))
        if not entries:
            return 0

        def emit(line: Text) -> None:
            self.write(line)
            self.history.append(line.plain)

        def kv(label: str, value: Any, style: str = "") -> None:
            line = Text("  ")
            line.append(f"{label:<11}", style="dim")
            line.append(str(value), style=style)
            emit(line)

        header = Text()
        header.append(f"── harness · {len(entries)} step(s) ──", style="bold")
        emit(header)

        for step_id, harness in entries:
            line = Text()
            line.append(f"step {step_id}", style="bold cyan")
            line.append(f" · {harness.get('goal', '')}")
            emit(line)

            guardrails = harness.get("guardrails") or {}
            scope = guardrails.get("scope") or {}
            limits = guardrails.get("limits") or {}
            content = guardrails.get("content") or {}

            kv("model", harness.get("execution_model", "—"))
            kv("confidence", harness.get("confidence_score", "—"), "green")
            kv("tools", _fmt_list(scope.get("allowed_tools")))
            kv("read", _fmt_list(scope.get("allowed_read")))
            kv("write", _fmt_list(scope.get("allowed_write")))
            if scope.get("forbidden_write"):
                kv("no-write", _fmt_list(scope.get("forbidden_write")), "yellow")
            kv("limits", _fmt_limits(limits))
            if content.get("must_not_modify"):
                kv("no-modify", _fmt_list(content.get("must_not_modify")), "yellow")
            kv("preserve", _fmt_list(content.get("must_preserve")))

            checks = harness.get("validation_checks") or []
            formatted_checks = [
                f"{item.get('name', 'check')}: {item.get('check', '')}"
                if isinstance(item, dict) else str(item)
                for item in checks
            ]
            kv("checks", "; ".join(formatted_checks) or "(none)")

            rollback = harness.get("rollback_plan") or {}
            if isinstance(rollback, dict):
                rollback_text = " · ".join(f"{key}: {value}" for key, value in rollback.items())
            else:
                rollback_text = str(rollback)
            kv("rollback", rollback_text or "(none)")
            kv("success", _fmt_list(harness.get("success_criteria")))
            emit(Text(""))

        return len(entries)

    def add_raw(self, payload: Any) -> None:
        self.write(Pretty(payload, expand_all=True))
        self.history.append(json.dumps(payload, indent=2, default=str))

    def clear_history(self) -> None:
        self.history.clear()
        self.clear()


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

    def compose(self) -> ComposeResult:
        yield self.header_view
        yield self.log_view

    def on_mount(self) -> None:
        self.refresh_header()

    def set_workspace(self, workspace: str) -> None:
        self.workspace = workspace
        self.refresh_header()

    def set_state(self, state: str, session_id: Optional[str] = None) -> None:
        self.state = state
        if session_id:
            self.session_id = session_id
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
        self.header_view.update(header)

    def begin_turn(self, index: int, prompt: str) -> None:
        label = " ".join(prompt.split())
        if len(label) > 46:
            label = label[:45] + "…"
        self.log_view.write(Text(f"── turn {index} · {label} ──", style="dim"))
        self.log_view.scroll_end(animate=False)

    def add(self, event: ProgressEvent) -> None:
        self.history.append(event)
        if event.session_id:
            self.session_id = event.session_id
        if event.stage == "human_review":
            self.state = "needs_human_review"
        elif event.stage == "session_rolled_back":
            self.state = "rolled_back"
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
        self.log_view.clear()
