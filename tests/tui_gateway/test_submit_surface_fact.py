"""The in-process dispatcher (``dashboard.sessions: legacy``) tells plugins where a prompt was written."""

import threading
from typing import Any

from agent.turn_observer_lifecycle import turn_submission_facts
from run_agent import AIAgent
from tui_gateway import server


def test_each_turn_reads_the_surface_its_own_prompt_named(tmp_path, monkeypatch) -> None:
    """Each prompt waits in the queue and is then drained, so a value bound to the session instead of to the prompt
    would show. ``desktop``, ``tui`` and ``cli`` are not bound to a prompt here and read ``None``."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = AIAgent(model="fake-model", provider="custom", base_url="http://127.0.0.1:9/v1", api_key="sk-fake-e2e",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"])
    seen: list[tuple[str, str | None]] = []

    def run_conversation(message: str, **_kwargs: Any) -> dict[str, Any]:
        seen.append((message.rsplit("\n\n", 1)[-1], turn_submission_facts(agent)["submit_surface"]))
        return {"final_response": "ok", "messages": []}

    monkeypatch.setattr(agent, "run_conversation", run_conversation)
    session: dict[str, Any] = {
        "agent": agent, "session_key": "facts", "history": [], "history_lock": threading.Lock(), "history_version": 0,
        "running": False, "transport": None, "attached_images": []}
    monkeypatch.setitem(server._sessions, "facts-sid", session)

    def submit(text: str, **params: Any) -> None:
        session["running"] = True
        server._methods["prompt.submit"](text, {"session_id": "facts-sid", "text": text, "queued": True, **params})
        session["client_surface"] = "voice-live"  # a later submit from the call; not this prompt's
        session["running"] = False
        assert server._drain_queued_prompt(text, "facts-sid", session)
        session["_run_thread"].join(30)  # the turn has released the session, not only answered

    submit("spoken", surface="voice-live", voice_context="user: dummy words")
    submit("typed")
    submit("hud", surface="hud")
    submit("spoken in the hud", surface="voice-live", hud_origin=True)
    submit("window", surface="desktop")
    assert seen == [("spoken", "voice-live"), ("typed", None), ("hud", "hud"), ("spoken in the hud", "voice-live"),
                    ("window", None)]
