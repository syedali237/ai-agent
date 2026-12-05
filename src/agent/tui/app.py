"""The Textual application: a follow-up chat pane and a live pipeline status pane."""
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.widgets import Header, Input

from helpers.agent import run_agent_task
from helpers.events import CallbackEmitter, ProgressEvent
from helpers.session_memory import SessionMemory

from .demo import demo_events, demo_harnesses, demo_result
from .messages import AppLog, ProgressMessage, TurnCrashed, TurnFinished
from .session import Turn, collect_changed_files, compose_prompt, render_context
from .widgets import CommandFooter, ConversationLog, StatusPanel

log = logging.getLogger(__name__)


class _AppLogHandler(logging.Handler):
    """Send warnings/errors to the status pane instead of corrupting the TUI on stderr."""

    def __init__(self, app: "AgentApp") -> None:
        super().__init__()
        self.app = app

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.app.post_message(AppLog(record.levelno, self.format(record)))
        except Exception:  # the app may be shutting down
            pass


class AgentApp(App[None]):
    """Interactive chat over the existing staged pipeline.

    Each submitted prompt is one pipeline session in the shared workspace. The pipeline runs in
    a worker thread; every ProgressEvent is posted back to the UI thread and rendered in the
    right-hand panel.
    """

    TITLE = "coding-agent"
    SUB_TITLE = "staged terminal agent"
    CSS_PATH = "app.tcss"
    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit"),
        Binding("ctrl+l", "clear_conversation", "Clear"),
        Binding("f1", "show_help", "Help"),
    ]

    HELP_TEXT = (
        "Commands: :harness [<step>|raw] · :plan · :review · :log · :turns · "
        ":context [on|off] · :dump [path] · :status · :clear · :quit · "
        "keys: ctrl+q quit · ctrl+l clear · f1 help"
    )

    def __init__(
        self,
        workspace: str,
        client: Any = None,
        memory: Optional[SessionMemory] = None,
        demo: bool = False,
        initial_prompt: Optional[str] = None,
        demo_delay: float = 0.18,
    ) -> None:
        super().__init__()
        self.workspace = workspace
        self.client = client
        self.memory = memory if memory is not None else SessionMemory()
        self.demo = demo
        self.initial_prompt = initial_prompt
        self.demo_delay = demo_delay

        self.turn_running = False
        self.turn_count = 0
        self.turns: List[Turn] = []
        self.include_context = True
        self.session_id: Optional[str] = None
        self.last_result: Optional[Dict[str, Any]] = None
        self._log_handler: Optional[_AppLogHandler] = None
        self._harness_hinted_for_turn = 0

        self.conversation = ConversationLog(id="conversation")
        self.status_panel = StatusPanel(id="status")
        self.prompt_input = Input(placeholder="Describe a task, or :help", id="prompt")
        self.command_footer = CommandFooter(id="footer")

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Horizontal(id="body"):
            yield self.conversation
            yield self.status_panel
        yield self.prompt_input
        yield self.command_footer

    def on_mount(self) -> None:
        self.status_panel.set_workspace(self.workspace)

        if self.demo:
            self.conversation.add_system("Demo mode: scripted progress, no API calls.")
        else:
            self.conversation.add_system(f"Workspace: {self.workspace}")
        self.conversation.add_system("Type a task. Commands: :help, :status, :clear, :quit")

        self._install_log_handler()
        self._apply_layout(self.size.width)
        self.prompt_input.focus()

        if self.initial_prompt:
            self.call_after_refresh(self._start_prompt, self.initial_prompt)

    def on_unmount(self) -> None:
        if self._log_handler is not None:
            logging.getLogger().removeHandler(self._log_handler)
            self._log_handler = None

    def _install_log_handler(self) -> None:
        handler = _AppLogHandler(self)
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler.setLevel(logging.WARNING)
        root = logging.getLogger()
        if root.level > logging.WARNING or root.level == logging.NOTSET:
            root.setLevel(logging.WARNING)
        root.addHandler(handler)
        self._log_handler = handler

    def on_resize(self, event: events.Resize) -> None:
        self._apply_layout(event.size.width)

    def _apply_layout(self, width: int) -> None:
        if width < 96:
            self.screen.add_class("narrow")
        else:
            self.screen.remove_class("narrow")

    # ---------------------------------------------------------------- input

    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        self.prompt_input.value = ""
        if not text:
            self.prompt_input.focus()
            return
        if text.startswith(":"):
            self._run_command(text)
            return
        self._start_prompt(text)

    def _run_command(self, text: str) -> None:
        parts = text.split(maxsplit=1)
        command = parts[0].lower()
        argument = parts[1].strip() if len(parts) > 1 else ""
        if command in (":quit", ":q", ":exit"):
            self.exit()
            return
        if command == ":help":
            self.action_show_help()
        elif command == ":harness":
            self._show_harnesses(argument)
        elif command == ":plan":
            self._show_plan()
        elif command == ":review":
            self._show_review()
        elif command == ":log":
            self._show_log()
        elif command == ":turns":
            self.conversation.add_turns(self.turns)
        elif command == ":context":
            self._show_context(argument)
        elif command == ":dump":
            self._dump_session(argument)
        elif command == ":status":
            state = "running" if self.turn_running else self.status_panel.state
            context = "on" if self.include_context else "off"
            self.conversation.add_system(
                f"state {state} · turn {self.turn_count} · context {context} · "
                f"session {self.session_id or '—'} · workspace {self.workspace}"
            )
        elif command == ":clear":
            self.action_clear_conversation()
        else:
            self.conversation.add_system(f"Unknown command {command}. Try :help.")
        self.prompt_input.focus()

    def _session_value(self, suffix: str) -> Optional[Any]:
        if not self.session_id:
            return None
        return self.memory.get(f"session:{self.session_id}:{suffix}")

    def _show_plan(self) -> None:
        if not self.session_id:
            self.conversation.add_system("No session yet. Submit a task first.")
            return
        plan = self._session_value("plan")
        if not plan:
            self.conversation.add_system(f"No plan stored for {self.session_id}.")
            return
        self.conversation.add_plan(plan)

    def _show_review(self) -> None:
        if not self.session_id:
            self.conversation.add_system("No session yet. Submit a task first.")
            return
        review = self._session_value("review")
        if not review:
            self.conversation.add_system(f"No plan review stored for {self.session_id}.")
            return
        self.conversation.add_review(review)

    def _show_log(self) -> None:
        if not self.session_id:
            self.conversation.add_system("No session yet. Submit a task first.")
            return
        self.conversation.add_execution_log(self._session_value("execution_log") or {})

    def _dump_session(self, argument: str) -> None:
        if not self.session_id:
            self.conversation.add_system("No session yet. Submit a task first.")
            return
        record = self.memory.get_session(self.session_id)
        if not argument:
            self.conversation.add_raw(record)
            return
        # Relative paths stay inside the workspace, next to the code the record describes.
        # Use an absolute path to write somewhere else.
        target = argument if os.path.isabs(argument) else os.path.join(self.workspace, argument)
        try:
            parent = os.path.dirname(target)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(target, "w", encoding="utf-8") as handle:
                json.dump(record, handle, indent=2, default=str)
        except OSError as exc:
            self.conversation.add_error(f"Could not write {target}: {exc}")
            return
        self.conversation.add_system(f"Session record written to {target}")

    def _show_context(self, argument: str) -> None:
        choice = argument.strip().lower()
        if choice in ("on", "off"):
            self.include_context = choice == "on"
            self.conversation.add_system(
                f"Follow-up context injection is now {'on' if self.include_context else 'off'}."
            )
            return
        if choice:
            self.conversation.add_system("Usage: :context [on|off]")
            return
        completed = [turn for turn in self.turns if turn.status != "running"]
        self.conversation.add_context(render_context(completed), self.include_context)

    def _show_harnesses(self, argument: str) -> None:
        if not self.session_id:
            self.conversation.add_system(
                "No session yet. Submit a task and wait for 'Harnesses ready'."
            )
            return
        harnesses = self.memory.get(f"session:{self.session_id}:harness")
        if not harnesses:
            self.conversation.add_system(
                f"No harnesses for {self.session_id} yet. Wait for the status to show "
                "'Harnesses ready', or check that harness generation succeeded."
            )
            return
        if argument.lower() == "raw":
            self.conversation.add_raw(harnesses)
            return
        only_step = None
        if argument:
            try:
                only_step = int(argument)
            except ValueError:
                self.conversation.add_system("Usage: :harness [step-id|raw]")
                return
        shown = self.conversation.add_harnesses(harnesses, only_step)
        if not shown:
            self.conversation.add_system(f"No harness for step {only_step}.")

    def action_clear_conversation(self) -> None:
        self.conversation.clear_history()
        self.status_panel.clear_history()
        self.conversation.add_system("Cleared. Workspace and session history are unchanged.")

    def action_show_help(self) -> None:
        self.conversation.add_system(self.HELP_TEXT)
        self.prompt_input.focus()

    # ----------------------------------------------------------------- turns

    def _start_prompt(self, prompt: str) -> None:
        if self.turn_running:
            self.conversation.add_system("A turn is still running — wait for it to finish.")
            self.prompt_input.focus()
            return
        self.turn_running = True
        self.turn_count += 1
        self.session_id = None

        completed = [turn for turn in self.turns if turn.status != "running"]
        effective_prompt = compose_prompt(prompt, completed, self.include_context)
        self.turns.append(Turn(
            index=self.turn_count,
            prompt=prompt,
            session_id=None,
            status="running",
        ))

        self.conversation.add_user(prompt)
        self.status_panel.begin_turn(self.turn_count, prompt)
        self.status_panel.set_state("working")
        self._run_turn(prompt, effective_prompt)

    @work(thread=True, exclusive=True, group="turn", exit_on_error=False)
    def _run_turn(self, prompt: str, effective_prompt: str) -> None:
        try:
            if self.demo:
                result = self._run_demo()
            else:
                result = run_agent_task(
                    effective_prompt,
                    self.client,
                    self.workspace,
                    memory=self.memory,
                    emitter=CallbackEmitter(self._post_event),
                )
        except Exception as exc:  # never leave the UI stuck on "working"
            self.post_message(TurnCrashed(prompt, f"{type(exc).__name__}: {exc}"))
            return
        self.post_message(TurnFinished(result))

    def _run_demo(self) -> Dict[str, Any]:
        self.memory.set("session:ses_demo:harness", demo_harnesses())
        for event in demo_events():
            self._post_event(event)
            if self.demo_delay:
                time.sleep(self.demo_delay)
        return demo_result()

    def _post_event(self, event: ProgressEvent) -> None:
        try:
            self.post_message(ProgressMessage(event))
        except Exception:  # the app may be shutting down
            pass

    def on_progress_message(self, message: ProgressMessage) -> None:
        if message.event.session_id:
            self.session_id = message.event.session_id
        self.status_panel.add(message.event)
        if message.event.stage == "harness_complete" and self._harness_hinted_for_turn != self.turn_count:
            self._harness_hinted_for_turn = self.turn_count
            self.conversation.add_system("Harnesses ready — type :harness to inspect them.")

    def on_turn_finished(self, message: TurnFinished) -> None:
        self.turn_running = False
        self.last_result = message.result
        self.session_id = message.result.get("session_id") or self.session_id
        status = message.result.get("status", "idle")
        reason = message.result.get("reason")
        self.status_panel.set_state(status, self.session_id, detail=reason or "")
        self._record_turn(message.result)
        self.conversation.add_result(message.result)
        self.prompt_input.focus()

    def on_turn_crashed(self, message: TurnCrashed) -> None:
        self.turn_running = False
        self.status_panel.set_state("error", detail=message.error)
        if self.turns and self.turns[-1].status == "running":
            self.turns[-1].status = "error"
        self.conversation.add_error(message.error)
        self.prompt_input.focus()

    def _record_turn(self, result: Dict[str, Any]) -> None:
        if not self.turns:
            return
        turn = self.turns[-1]
        turn.session_id = result.get("session_id") or self.session_id
        turn.status = result.get("status", "unknown")
        turn.changed_files = collect_changed_files(self.memory, turn.session_id)
        turn.result = result

    def on_app_log(self, message: AppLog) -> None:
        status = "error" if message.level >= logging.ERROR else "warn"
        self.status_panel.add(ProgressEvent("log", message.text, status))
