"""Secret scope for the dispatch tick's plugin hook under multiplex.

Regression for #151126: ``tick_once_for_board`` runs the tick through
``_to_thread_process_service`` in a fresh Context, so ``get_secret`` fails
closed inside an ``on_kanban_dispatch_tick`` subscriber unless the tick
installs the launch profile's scope — the same contract
``auto_decompose_tick`` already implements, and the one ``gateway/AGENTS.md``
states for every off-turn path.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from agent import secret_scope as ss
from gateway import kanban_watchers_dispatcher as kwd
from gateway.kanban_watchers_common import _to_thread_process_service
from hermes_cli import kanban_db as kb
from hermes_cli.plugins import get_plugin_manager


def _settings() -> kwd._DispatcherSettings:
    return kwd._DispatcherSettings(60.0, None, None, 2, 0, True, None, None)


def test_dispatch_tick_reads_launch_profile_secrets_under_multiplex(monkeypatch, tmp_path):
    """A tick's plugin hook resolves keys from the dispatching profile's .env."""
    (tmp_path / ".env").write_text("SOME_KEY=launch-profile-value\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(kwd, "_board_slugs", lambda _kb: ["default"])
    kb.init_db()

    manager = get_plugin_manager()
    saved = {name: list(callbacks) for name, callbacks in manager._hooks.items()}
    seen: dict[str, str | None] = {}

    def _read_secret_in_hook(**_kwargs):
        # A plugin's hook body: the credential exists only in the profile .env.
        seen["value"] = ss.get_secret("SOME_KEY")

    manager._hooks.setdefault("on_kanban_dispatch_tick", []).append(_read_secret_in_hook)
    dispatcher = kwd._KanbanDispatcher(kb, _settings())
    ss.set_multiplex_active(True)
    try:
        # Same hop the gateway uses: fresh Context, no inherited per-turn scope.
        asyncio.run(_to_thread_process_service(dispatcher.tick_once_for_board, "default"))
    finally:
        ss.set_multiplex_active(False)
        manager._hooks = saved

    assert seen.get("value") == "launch-profile-value", (
        "the dispatch tick hook ran without the profile scope: "
        f"read back {seen.get('value')!r}"
    )
    assert ss.current_secret_scope() is None


def test_tick_started_single_profile_survives_multiplex_activating_mid_dispatch(monkeypatch, tmp_path):
    """A second profile switches the gateway to fail-closed while a tick that began single-profile
    is still dispatching: the hook's read resolves the launch profile's key, never raises."""
    (tmp_path / ".env").write_text("SOME_KEY=launch-profile-value\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(kwd, "_board_slugs", lambda _kb: ["default"])
    kb.init_db()

    manager = get_plugin_manager()
    saved = {name: list(callbacks) for name, callbacks in manager._hooks.items()}
    seen: dict[str, object] = {}

    def _activate_then_read(**_kwargs):
        ss.set_multiplex_active(True)  # the transition lands mid-tick
        try:
            seen["value"] = ss.get_secret("SOME_KEY")
        except ss.UnscopedSecretError as exc:
            seen["value"] = exc

    manager._hooks.setdefault("on_kanban_dispatch_tick", []).append(_activate_then_read)
    dispatcher = kwd._KanbanDispatcher(kb, _settings())
    try:
        asyncio.run(_to_thread_process_service(dispatcher.tick_once_for_board, "default"))
    finally:
        ss.set_multiplex_active(False)
        manager._hooks = saved

    assert seen.get("value") == "launch-profile-value", seen.get("value")
    assert ss.current_secret_scope() is None


def test_gateway_tick_names_itself_on_its_claims_only(monkeypatch, tmp_path):
    """Regression for #171827: a worker lost before admission leaves only the claim to name its gateway."""
    import os

    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()

    def claim(conn, **_kwargs):
        task = kb.claim_task(conn, kb.create_task(conn, title="Count", assignee="author"))
        return next(e for e in kb.list_events(conn, task.id) if e.kind == "claimed").payload.get("gateway")

    monkeypatch.setattr(kbd, "dispatch_once", claim)
    assert kwd._KanbanDispatcher(kb, _settings()).tick_once_for_board("default") == kbd._process_fingerprint(os.getpid())
    with kbc.connect_closing() as conn:
        assert claim(conn) is None
