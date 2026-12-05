"""Unit tests for the UI-agnostic progress event layer."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from helpers.events import CallbackEmitter, NullEmitter, ProgressEvent, RecordingEmitter  # noqa: E402


def test_progress_event_defaults():
    event = ProgressEvent("analysis_started", "Analyzing task...")

    assert event.status == "info"
    assert event.session_id is None
    assert event.step_id is None
    assert event.attempt is None
    assert event.detail is None
    assert event.data == {}
    assert event.timestamp


def test_null_emitter_discards_events():
    NullEmitter().emit(ProgressEvent("anything", "ignored"))


def test_callback_emitter_forwards_events():
    seen = []
    emitter = CallbackEmitter(seen.append)

    event = ProgressEvent("step_started", "Executing step 1", "start", step_id=1)
    emitter.emit(event)

    assert seen == [event]


def test_recording_emitter_preserves_order_and_stages():
    emitter = RecordingEmitter()
    emitter.emit(ProgressEvent("session_started", "Session started"))
    emitter.emit(ProgressEvent("analysis_started", "Analyzing task..."))
    emitter.emit(ProgressEvent("session_finalized", "Session finalized", "ok"))

    assert emitter.stages == ["session_started", "analysis_started", "session_finalized"]
    assert [event.message for event in emitter.events] == [
        "Session started", "Analyzing task...", "Session finalized",
    ]
