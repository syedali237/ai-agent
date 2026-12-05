"""Messages posted from the blocking pipeline thread back to the Textual UI thread."""
from typing import Any, Dict

from textual.message import Message

from helpers.events import ProgressEvent


class ProgressMessage(Message):
    """One ProgressEvent from the agent engine."""

    def __init__(self, event: ProgressEvent) -> None:
        super().__init__()
        self.event = event


class TurnFinished(Message):
    """The pipeline returned a result for the current prompt."""

    def __init__(self, result: Dict[str, Any]) -> None:
        super().__init__()
        self.result = result


class TurnCrashed(Message):
    """The pipeline raised before returning a result."""

    def __init__(self, prompt: str, error: str) -> None:
        super().__init__()
        self.prompt = prompt
        self.error = error


class AppLog(Message):
    """A logging record forwarded into the status panel instead of stderr."""

    def __init__(self, level: int, text: str) -> None:
        super().__init__()
        self.level = level
        self.text = text
