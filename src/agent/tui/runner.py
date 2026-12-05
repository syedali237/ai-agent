"""Small launcher so the CLI can keep Textual imports optional."""
from typing import Any, Dict, Optional

from helpers.session_memory import SessionMemory


def run_ui(
    workspace: str,
    client: Any = None,
    memory: Optional[SessionMemory] = None,
    demo: bool = False,
    initial_prompt: Optional[str] = None,
    demo_delay: float = 0.18,
) -> Optional[Dict[str, Any]]:
    from .app import AgentApp

    app = AgentApp(
        workspace=workspace,
        client=client,
        memory=memory,
        demo=demo,
        initial_prompt=initial_prompt,
        demo_delay=demo_delay,
    )
    app.run()
    return app.last_result
