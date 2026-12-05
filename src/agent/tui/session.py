"""Per-turn records and the compact context prepended to follow-up prompts."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

CONTEXT_TURN_LIMIT = 5


@dataclass
class Turn:
    """One submitted prompt and what the pipeline did with it."""

    index: int
    prompt: str
    session_id: Optional[str]
    status: str
    changed_files: List[str] = field(default_factory=list)
    result: Dict[str, Any] = field(default_factory=dict)


def render_context(turns: List[Turn], limit: int = CONTEXT_TURN_LIMIT) -> str:
    """Summarise the most recent turns so a follow-up prompt knows what is already done."""
    recent = turns[-limit:]
    if not recent:
        return ""

    lines = ["Previous turns in this workspace:"]
    for turn in recent:
        lines.append(f"- User: {turn.prompt}")
        detail = f"  Result: {turn.status}"
        if turn.changed_files:
            detail += f"; changed files: {', '.join(turn.changed_files)}"
        lines.append(detail)
    lines.append("")
    lines.append(
        "Treat completed turns as already done. Do not repeat work that already succeeded "
        "unless the current request asks you to change it. Failed or rolled-back turns are "
        "context only; do not repeat them unless the current request asks for it."
    )
    return "\n".join(lines)


def compose_prompt(prompt: str, turns: List[Turn], include_context: bool = True) -> str:
    """Prepend the turn history, then the actual request."""
    if not include_context:
        return prompt
    context = render_context(turns)
    if not context:
        return prompt
    return f"{context}\n\nCurrent request:\n{prompt}"


def collect_changed_files(memory, session_id: Optional[str]) -> List[str]:
    """Every file the executor reported changing in a session, across all steps."""
    if not session_id:
        return []
    logs = memory.get(f"session:{session_id}:execution_log") or {}
    files = set()
    for log in logs.values():
        changed = (log or {}).get("changed_files") or {}
        if isinstance(changed, dict):
            for key in ("created", "modified", "deleted"):
                files.update(changed.get(key) or [])
        elif isinstance(changed, (list, tuple, set)):
            files.update(changed)
    return sorted(files)
