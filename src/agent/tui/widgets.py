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

        self._emit("\n".join(lines), history, "result")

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

    COMMANDS = (":help", ":status", ":harness", ":clear", ":quit")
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
