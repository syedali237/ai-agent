"""UI-agnostic progress events for the staged agent.

The pipeline emits these events; a terminal UI (Textual, a plain log, a future web UI) only
subscribes to them. The helpers package must never import a UI framework.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, Optional, Protocol


@dataclass
class ProgressEvent:
    """One update from the pipeline.

    stage:   stable machine-readable name, e.g. "harness_started"
    message: human-readable line for the status pane
    status:  "start" | "info" | "ok" | "warn" | "error"
    """

    stage: str
    message: str
    status: str = "info"
    session_id: Optional[str] = None
    step_id: Optional[int] = None
    attempt: Optional[int] = None
    detail: Optional[str] = None
    data: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class ProgressEmitter(Protocol):
    def emit(self, event: ProgressEvent) -> None: ...


class NullEmitter:
    """Default emitter: keeps existing callers and tests unchanged."""

    def emit(self, event: ProgressEvent) -> None:
        pass


class CallbackEmitter:
    """Adapt any callable into an emitter."""

    def __init__(self, callback: Callable[[ProgressEvent], None]):
        self.callback = callback

    def emit(self, event: ProgressEvent) -> None:
        self.callback(event)


class RecordingEmitter:
    """Keep every event in order. Used by tests and by the plain CLI if desired."""

    def __init__(self) -> None:
        self.events = []

    def emit(self, event: ProgressEvent) -> None:
        self.events.append(event)

    @property
    def stages(self):
        return [event.stage for event in self.events]
