"""Which sessions the API server is running a turn in, for the session resources.

A client can follow a turn it started (the response stream, ``/v1/runs/{run_id}``), but the
session list had no way to say that *another* caller is working in a session: a second
client, or one agent messaging another through ``/api/sessions/{id}/chat``. ``GET
/api/sessions`` and ``GET /api/sessions/{id}`` therefore carry ``running``.

The answer is read from the agents the adapter already tracks for shutdown and for
``/v1/runs`` control, so there is no second set of counters to keep in step:

* ``_shutdown_interruptible_agents`` holds every agent inside ``_run_agent()``, from the
  moment it is built until the turn returns, fails or is cancelled;
* ``_active_run_agents`` holds the agents of ``/v1/runs``.

An agent's ``session_id`` follows a mid-turn rotation (compression), so the flag lands on
the id a client lists. A turn that is admitted but still waiting for its agent to be built
is not running yet; that window closes when the agent exists.

Only turns this API server runs are covered. Cron jobs, messaging platforms and the TUI
gateway run their agents elsewhere.
"""

from __future__ import annotations

from typing import Any, Iterable


def _agent_session_ids(agents: Iterable[Any]) -> set[str]:
    ids: set[str] = set()
    for agent in agents:
        session_id = getattr(agent, "session_id", None)
        if isinstance(session_id, str) and session_id:
            ids.add(session_id)
    return ids


def running_session_ids(adapter: Any) -> set[str]:
    """Ids of the sessions ``adapter`` has a turn in flight for, right now."""
    # list(): worker threads add and remove agents while the event loop reads.
    tracked = list(getattr(adapter, "_shutdown_interruptible_agents", {}).values())
    tracked += list(getattr(adapter, "_active_run_agents", {}).values())
    return _agent_session_ids(tracked)


def flag(adapter: Any, session: dict[str, Any]) -> dict[str, Any]:
    """``session`` (a client-safe session object) with its ``running`` flag set."""
    session["running"] = session.get("id") in running_session_ids(adapter)
    return session


def flag_all(adapter: Any, sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each of ``sessions`` with its ``running`` flag set, from one reading."""
    running = running_session_ids(adapter)
    for session in sessions:
        session["running"] = session.get("id") in running
    return sessions
