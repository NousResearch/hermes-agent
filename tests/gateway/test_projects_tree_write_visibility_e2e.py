"""Live write-visibility for ``projects.tree`` (t_2e52e27b acceptance receipt).

A real gateway daemon over the canonical WebSocket, the real profile store: poll
``projects.tree``, mutate via the canonical ``session.mutate`` sidebar write (the
exact path Vory's pin/archive buttons take), poll again INSIDE the cache TTL —
the response must already reflect the write, because the mutation busts the
profile's tree entries in the same request (hard requirement #2: "pin returns
success, next tree render shows the pin, or the user is fighting a ghost").

The tree payload itself carries no pinned field and no pin-first order (pins are
back-filled only on surfaces that ask for them), so the tree-VISIBLE effect of
the same sidebar seam is the archived flip — same operation, same commit, same
bust, observable ordering-independent content. The pin-specific behavior of this
seam is that it busts at all: ``sidebar`` is in ``_TREE_SHAPE_OPS`` whichever
field (pinned, archived, unread, hidden, title) the write flips.
"""
import asyncio
from pathlib import Path

import pytest

from tests.gateway.test_multiplex_cold_profile_sidebar_mutation import (
    desktop_ensure,
    multiplex_daemon,
)


async def _call(ws, request_id, method, params):
    import json as _json

    await ws.send(_json.dumps({"id": request_id, "method": method, "params": params}))
    while True:
        payload = _json.loads(await ws.recv())
        if payload.get("id") == request_id:
            return payload


def _tree_session_ids(payload: dict) -> set:
    return {s["id"] for p in payload["projects"]
            for s in (p.get("previewSessions") or [])
            + [s for r in p.get("repos") or [] for g in r.get("groups") or []
               for s in g.get("sessions") or []]}


def _seed(home: Path, session_id: str, cwd: str) -> None:
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, session_id, "cli", cwd=cwd)
        seed_messages(db, session_id, {"role": "user", "content": f"hello from {session_id}"})


def _revision(home: Path, session_id: str) -> int:
    import sqlite3

    with sqlite3.connect(f"file:{home / 'state.db'}?mode=ro", uri=True) as db:
        return db.execute("SELECT runtime_revision FROM sessions WHERE id = ?",
                          (session_id,)).fetchone()[0]


def test_sidebar_writes_are_visible_on_the_very_next_tree_poll(tmp_path):
    cwd = str(tmp_path / "repo")
    Path(cwd).mkdir()
    with multiplex_daemon(tmp_path) as (home, _descriptor, env):
        _seed(home, "gone-soon", cwd)

        async def scenario():
            from types import SimpleNamespace

            import websockets

            from hermes_cli.gateway_client import _session_ticket

            endpoint = desktop_ensure(env, home, "default")
            ticket = _session_ticket(Path(endpoint["profile_id"]),
                                     SimpleNamespace(**endpoint), purpose="interactive")
            url = endpoint["api_origin"].replace("http:", "ws:") + "/api/ws"
            async with websockets.connect(
                    url, subprotocols=["hermes-gateway-v1",
                                       "hermes-gateway-ticket." + ticket],
                    max_size=None) as ws:
                first = await _call(ws, 1, "projects.tree", {"session_limit": 50})
                assert "gone-soon" in _tree_session_ids(first["result"])

                archived = await _call(
                    ws, 2, "session.mutate",
                    {"session_id": "gone-soon", "operation": "sidebar", "request_id": "arch-1",
                     "expected_revision": _revision(home, "gone-soon"),
                     "payload": {"archived": True}})
                assert "error" not in archived, archived
                # Same request sequence, still inside the TTL: the bust (not the
                # signature, not the TTL) is what makes this response fresh.
                second = await _call(ws, 3, "projects.tree", {"session_limit": 50})

                unarchived = await _call(
                    ws, 4, "session.mutate",
                    {"session_id": "gone-soon", "operation": "sidebar", "request_id": "unarch-1",
                     "expected_revision": _revision(home, "gone-soon"),
                     "payload": {"archived": False}})
                assert "error" not in unarchived, unarchived
                third = await _call(ws, 5, "projects.tree", {"session_limit": 50})
                return (second["result"], third["result"])

        second, third = asyncio.run(scenario())
        assert "gone-soon" not in _tree_session_ids(second)  # archived left the tree
        assert "gone-soon" in _tree_session_ids(third)       # unarchive brought it back


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
