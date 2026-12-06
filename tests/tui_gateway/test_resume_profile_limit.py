"""A deferred resume uses the limit of the profile that owns its transcript."""

from pathlib import Path
from queue import Queue

import pytest

from agent.secret_scope import set_multiplex_active
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from tui_gateway import launch_profile_policy, server


@pytest.mark.parametrize(
    "launch_limit, profile_limit, omit_messages, restored_count",
    [
        (
            2,
            0,
            True,
            3,
        ),  # Desktop's model-only resume must allow the secondary profile's larger tip.
        (0, 2, True, None),  # A stricter secondary cap must still reject.
        (
            3,
            0,
            False,
            5,
        ),  # The tip fits either cap, but only the secondary allows the full lineage.
        (
            0,
            3,
            False,
            3,
        ),  # The secondary's cap keeps deferred display hydration on the tip.
    ],
)
def test_deferred_resume_uses_owning_profile_limit(
    tmp_path, monkeypatch, launch_limit, profile_limit, omit_messages, restored_count
):
    launch = tmp_path / ".hermes"
    secondary = launch / "profiles" / "work"
    secondary.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setattr(server, "_hermes_home", str(launch))
    monkeypatch.setattr(server, "_served_profile_homes", set())
    monkeypatch.setattr(launch_profile_policy, "_snapshot", None)
    monkeypatch.setattr(server, "_sessions", {})
    monkeypatch.setattr(server, "_enable_gateway_prompts", lambda: None)
    monkeypatch.setattr(server, "_schedule_session_cap_enforcement", lambda: None)
    monkeypatch.setattr(server, "_maybe_schedule_auto_continue", lambda *_: None)
    progress = Queue()

    def emit(kind, sid, payload):
        if kind == "session.resume_progress" and payload["status"] != "loading":
            progress.put((sid, payload))

    monkeypatch.setattr(server, "_emit", emit)
    monkeypatch.setattr(server, "_start_agent_build", lambda *_: None)

    for home, limit in ((launch, launch_limit), (secondary, profile_limit)):
        (home / "config.yaml").write_text(
            f"sessions:\n  max_resume_messages: {limit}\n", encoding="utf-8"
        )
        with open_persistence(profile_scope(home=home), eager=True) as store:
            store.sessions.create(NewSession(session_id="parent", source="desktop"))
            store.messages.append(
                "parent",
                NewMessage(role="user", content="earlier question", timestamp=100),
            )
            store.messages.append(
                "parent",
                NewMessage(role="assistant", content="earlier answer", timestamp=101),
            )
            store.sessions.end("parent", "compression")
            store.sessions.create(
                NewSession(
                    session_id="tip",
                    source="desktop",
                    parent_session_id="parent",
                    cwd=str(tmp_path),
                )
            )
            for i, role in enumerate(("user", "assistant", "user")):
                store.messages.append(
                    "tip",
                    NewMessage(role=role, content=f"recent {i}", timestamp=102 + i),
                )

    params = {
        "session_id": "tip",
        "source": "desktop",
        "defer_history": True,
        "omit_messages": omit_messages,
    }

    def resume(**profile):
        return server.handle_request(
            {
                "id": "resume",
                "method": "session.resume",
                "params": {**params, **profile},
            }
        )

    try:
        with open_persistence(profile_scope(home=launch), eager=True) as launch_store:
            monkeypatch.setattr(server, "_get_db", lambda: launch_store)
            if launch_limit == 2:
                assert resume()["error"]["code"] == 4130
            response = resume(profile="work")
            if restored_count is None:
                assert response["error"]["code"] == 4130
                assert "(3 messages; limit 2)" in response["error"]["message"]
            else:
                assert "result" in response, response
                assert progress.get(timeout=5) == (
                    response["result"]["session_id"],
                    {
                        "message_count": restored_count,
                        "phase": "history",
                        "status": "complete",
                    },
                )
    finally:
        set_multiplex_active(False)
