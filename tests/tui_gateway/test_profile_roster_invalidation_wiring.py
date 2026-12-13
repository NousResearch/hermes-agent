"""Production invalidation of the roster session-preview cache (t_bd031f52).

``profile_roster_cache.invalidate()`` shipped in #114 with zero production call
sites, so a session write stayed invisible on the Bots roster for up to the
recompute floor + the list TTL. These tests pin the WIRED seams — the paths
where THIS process activates, saves or mutates a profile's session store each
drop that profile's preview entry, so the very next ``profiles.list`` poll
recomputes even while the floor is still running (invalidate overrides floor).

Seams pinned through the server's dispatch table (handlers wrapped at registration
by ``profile_roster_cache.install_preview_invalidation``):
* ``session.resume`` (activation: retires queue rows, materializes/adopts rows);
* the create/branch family (``session.create`` / ``session.branch_stored`` /
  ``session.branch`` / ``session.branch_whole``): seeded children and branch rows persist
  IN-CALL (#93959), so the row the RPC just wrote must be the preview on the next poll;
* ``session.undo`` / ``session.compress`` / ``session.foreign.import`` (in-call store
  mutation of preview-visible content — truncation, compaction/rotation, imported rows;
  foreign.import registers late and self-wraps via ``wrap_preview_mutating``);
* the prompt-turn settle (save: every finished turn flushed messages/title);
* ``session.archive`` / ``session.delete`` (mutations that change what previews).
Completeness is test-enforced: every name in ``_PREVIEW_MUTATING_METHODS`` must carry the
wrapper in the live dispatch table.
Error responses must NOT invalidate (no stampede on rejected calls), and a
write that no seam observed stays floor-bound staleness — that is the bounded
contract, pinned in ``test_profile_roster_recompute_floor.py``.
"""
from __future__ import annotations

import importlib
import threading
import types
from unittest.mock import MagicMock, patch

import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tui_gateway import profile_roster_cache as cache

# Floor held far above the test duration: any fresh answer on the next poll can
# only have come from an invalidation, never from the floor expiring.
_FLOOR_S = 60.0


class _InlineThread:
    """Run the turn synchronously so the test observes the settle finally."""

    def __init__(self, target=None, daemon=None, args=(), kwargs=None, name=None):
        self._target = target
        self._args = args
        self._kwargs = kwargs or {}

    def start(self):
        if self._target is not None:
            self._target(*self._args, **self._kwargs)

    def is_alive(self):
        return False

    def join(self, timeout=None):
        return None


def _inline_spawn_context_thread(target, *, name, daemon=True, args=(), kwargs=None):
    """Stand-in for ``agent.memory_provider.spawn_context_thread`` returning an
    unstarted :class:`_InlineThread`.

    Scoped ON PURPOSE to the prompt-turn seam (``_start_session_work`` late-imports
    this function). The suite must NEVER patch the shared ``threading.Thread``:
    the first ``perf_telemetry.emit`` inside a turn body runs ``install()`` →
    ``QueueListener.start()``, and a global hijack ran the listener's infinite
    dequeue loop on the test's main thread — the hang that pinned this file to
    ``timeout`` wrappers (t_b38f0229). The inline body runs on the calling thread,
    so the real ``ctx_bound`` contextvars transfer is a no-op we can skip.
    """
    return _InlineThread(target=target, name=name, daemon=daemon, args=args, kwargs=kwargs)


def _stub_prompt_turn(mod, tmp_path, monkeypatch) -> None:
    """Run ``_run_prompt_submit``'s turn body on the calling thread: the prompt
    seam spawns inline, and the interactive plumbing goes away."""
    import agent.memory_provider as _memory_provider

    # Bind the MODULE OBJECT the SUT imports; never a dotted-string target. In a
    # fresh process the compat Finder (installed at sys.meta_path[0]) hands the
    # string form's import_module an alias object that the SUT's call-time
    # ``from agent.memory_provider import spawn_context_thread`` (session_lifecycle)
    # does not share — the write lands nowhere the SUT reads, the turn spawns a
    # REAL thread, and the assertions race its settle thread. It only "worked"
    # once an earlier test had warmed the alias: order luck, not hermeticity
    # (t_b38f0229 round-1 blocker; probe receipts on the card).
    monkeypatch.setattr(_memory_provider, "spawn_context_thread", _inline_spawn_context_thread)
    monkeypatch.setattr(mod, "_wire_callbacks", lambda sid: None)
    monkeypatch.setattr(mod, "_sync_agent_model_with_config", lambda sid, session: None)
    monkeypatch.setattr(mod, "_session_cwd", lambda session: str(tmp_path))
    monkeypatch.setattr(mod, "_register_session_cwd", lambda session: None)
    monkeypatch.setattr(mod, "_tts_stream_begin", lambda: None)
    monkeypatch.setattr(mod, "_sync_session_key_after_compress", lambda *a, **k: None)
    monkeypatch.setattr(mod, "_get_usage", lambda agent: {})
    monkeypatch.setattr(mod, "_emit", lambda event, sid, payload=None: None)


@pytest.fixture()
def gateway(tmp_path, monkeypatch):
    """The real server with HERMES_HOME in a tmp home holding one extra profile.

    Mirrors tests/tui_gateway/test_stranded_session_adoption.py's harness so
    session.resume runs for real (profile= + lazy=True registers a live record
    without building an agent).
    """
    from pathlib import Path as _P

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(_P, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "profiles" / "bob").mkdir(parents=True)

    with patch.dict("sys.modules", {
        "hermes_cli.env_loader": MagicMock(),
        "hermes_cli.banner": MagicMock(),
    }):
        mod = importlib.import_module("tui_gateway.server")

    methods = dict(mod._methods)
    default_db = open_persistence(profile_scope(home=home))
    mod._db = default_db
    # session.resume / _profile_home resolve profiles through hermes_cli.profiles
    monkeypatch.setattr(
        "hermes_cli.profiles.get_profile_dir",
        lambda name: str(home / "profiles" / name),
    )
    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", _FLOOR_S)
    # Hermetic telemetry knob: the deployed gateway env exports
    # HERMES_PERF_TELEMETRY=1 and every kanban worker shell inherits it, so
    # "offline" must be a fixture guarantee, not runner luck. (This env skew —
    # knob-off CI vs knob-on box — is exactly why the install() hang rotted.)
    # The guard test below flips the knob deliberately.
    import perf_telemetry

    monkeypatch.setattr(perf_telemetry, "ENABLED", False)
    cache.invalidate()

    yield mod, default_db, home

    cache.invalidate()
    mod._methods.clear()
    mod._methods.update(methods)
    mod._sessions.clear()
    __import__("tui_gateway.server_requests", fromlist=["x"]).reset_for_tests()
    mod._db = None
    default_db.close()


def _seed(profile_dir, session_id: str, title: str, text: str = "hello") -> None:
    with open_persistence(profile_scope(home=profile_dir)) as db:
        seed_session(db, session_id, "tui", title=title)
        seed_messages(db, session_id, {"role": "user", "content": text})


def _rows(mod) -> list[dict]:
    resp = mod._methods["profiles.list"](1, {"include_sessions": True})
    assert "result" in resp, f"profiles.list errored: {resp}"
    return resp["result"]["profiles"]


def _row(mod, name: str) -> dict:
    return next(p for p in _rows(mod) if p["name"] == name)


# ── activation: session.resume drops the target profile's entry ─────────


def test_resume_activation_shows_a_write_the_floor_would_hide(gateway):
    mod, _default_db, home = gateway
    bob = home / "profiles" / "bob"
    _seed(bob, "20261204_000001_a", "first chat")
    assert _row(mod, "bob")["last_session"]["title"] == "first chat"

    _seed(bob, "20261204_000002_b", "second chat")
    # Inside the floor the roster serves the stale preview...
    assert _row(mod, "bob")["last_session"]["title"] == "first chat"

    resp = mod._methods["session.resume"](2, {
        "session_id": "20261204_000001_a", "profile": "bob", "lazy": True})
    assert "result" in resp, f"lazy resume failed: {resp}"

    # ...and the activation seam overrode the floor: next poll reflects the write.
    assert _row(mod, "bob")["last_session"]["title"] == "second chat"


def test_resume_default_store_activation_shows_a_write_the_floor_would_hide(gateway):
    mod, _default_db, home = gateway
    _seed(home, "20261204_000003_c", "first default chat")
    default_row = _row(mod, "default")
    assert default_row["last_session"]["title"] == "first default chat"

    _seed(home, "20261204_000004_d", "second default chat")
    assert _row(mod, "default")["last_session"]["title"] == "first default chat"

    resp = mod._methods["session.resume"](2, {
        "session_id": "20261204_000003_c", "lazy": True})
    assert "result" in resp, f"lazy resume failed: {resp}"

    assert _row(mod, "default")["last_session"]["title"] == "second default chat"


def test_failed_resume_does_not_invalidate(gateway):
    """A rejected activation wrote nothing — dropping the entry would turn every
    4001 into a full store recompute. The stale preview must survive."""
    mod, _default_db, home = gateway
    bob = home / "profiles" / "bob"
    _seed(bob, "20261204_000005_e", "first chat")
    assert _row(mod, "bob")["last_session"]["title"] == "first chat"

    _seed(bob, "20261204_000006_f", "second chat")
    resp = mod._methods["session.resume"](2, {
        "session_id": "20261204_999999_zzz", "profile": "bob", "lazy": True})
    assert "error" in resp, f"expected 4001, got: {resp}"

    assert _row(mod, "bob")["last_session"]["title"] == "first chat"


# ── save: a finished prompt turn drops its store's entry ────────────────


def _turn_session(**extra) -> dict:
    return {
        "agent": types.SimpleNamespace(
            session_id="session-key",
            run_conversation=lambda *a, **k: {
                "final_response": "", "error": "provider 402: billing wall",
                "failed": True},
            clear_interrupt=lambda: None,
        ),
        "session_key": "20261204_000007_g",
        "history": [],
        "history_lock": threading.Lock(),
        "history_version": 0,
        "running": True,
        "attached_images": [],
        "image_counter": 0,
        "cols": 80,
        "slash_worker": None,
        "show_reasoning": False,
        "tool_progress_mode": "all",
        "inflight_turn": None,
        **extra,
    }


def test_finished_turn_shows_a_write_the_floor_would_hide(gateway, tmp_path, monkeypatch):
    """The store behind the session IS this gateway's launch store: the settle
    step of prompt.submit must invalidate it even though the floor is running."""
    mod, _default_db, home = gateway
    _stub_prompt_turn(mod, tmp_path, monkeypatch)

    _seed(home, "20261204_000007_g", "first default chat")
    assert _row(mod, "default")["last_session"]["title"] == "first default chat"

    _seed(home, "20261204_000008_h", "second default chat")
    assert _row(mod, "default")["last_session"]["title"] == "first default chat"

    mod._run_prompt_submit("rid", "sid-turn", _turn_session(), "do the thing")

    assert _row(mod, "default")["last_session"]["title"] == "second default chat"


def test_first_telemetry_emit_inside_the_turn_settles_instead_of_hanging(
        gateway, tmp_path, monkeypatch):
    """t_b38f0229 regression: the ADR-293 settle leg calls ``perf_telemetry.emit``
    INSIDE the turn body, and the very first emit runs ``install()`` →
    ``QueueListener.start()``. Under the old suite-wide ``threading.Thread``
    hijack, the listener's monitor loop ran on the test's main thread and never
    ended (solo runs needed a ``timeout`` wrapper to survive). With the inline
    shim scoped to the prompt seam, the listener gets a real daemon thread: the
    turn settles, the invalidation still lands, and install really happened
    (``_installed`` — without that assert this would pass vacuously if emit
    bailed). Knob and first-emit are FORCED so CI catches a reintroduction even
    though the Woodpecker env runs with the knob off.
    """
    import perf_telemetry

    mod, _default_db, home = gateway
    _stub_prompt_turn(mod, tmp_path, monkeypatch)
    monkeypatch.setattr(perf_telemetry, "ENABLED", True)
    monkeypatch.setattr(perf_telemetry, "_installed", False)
    monkeypatch.setattr(perf_telemetry, "_EMIT_FAILED", 0)

    _seed(home, "20261204_000007_g", "first default chat")
    _seed(home, "20261204_000008_h", "second default chat")

    mod._run_prompt_submit("rid", "sid-telemetry", _turn_session(), "do the thing")

    assert perf_telemetry._installed, "emit never reached install(): guard went vacuous"
    assert perf_telemetry._EMIT_FAILED == 0, "the settle-leg emit swallowed a failure"
    assert _row(mod, "default")["last_session"]["title"] == "second default chat"


# ── mutations: archive / delete change previews and must invalidate ─────


def test_archive_of_the_latest_session_clears_the_preview_next_poll(gateway):
    mod, _default_db, home = gateway
    bob = home / "profiles" / "bob"
    _seed(bob, "20261204_000009_i", "only chat")
    assert _row(mod, "bob")["last_session"]["title"] == "only chat"

    resp = mod._methods["session.archive"](2, {
        "session_id": "20261204_000009_i", "profile": "bob", "archived": True})
    assert "result" in resp, f"archive failed: {resp}"

    # list_sessions excludes archived rows: fresh means None, but the floor
    # would keep serving "only chat" without the wired invalidation.
    assert _row(mod, "bob")["last_session"] is None


def test_delete_of_the_latest_session_clears_the_preview_next_poll(gateway):
    mod, _default_db, home = gateway
    bob = home / "profiles" / "bob"
    _seed(bob, "20261204_000010_j", "doomed chat")
    assert _row(mod, "bob")["last_session"]["title"] == "doomed chat"

    resp = mod._methods["session.delete"](2, {
        "session_id": "20261204_000010_j", "profile": "bob"})
    assert "result" in resp, f"delete failed: {resp}"

    assert _row(mod, "bob")["last_session"] is None


# ── create/branch: the seeded child row persists IN-CALL and must preview ──


def test_branch_stored_shows_the_branch_row_the_floor_would_hide(gateway, monkeypatch):
    """``session.branch_stored`` seeds its child row synchronously (#93959: the
    renderer's post-create resume reads the DB), so the branch is the newest row
    the moment the RPC answers. Only the wired invalidation can beat the 60 s
    floor held by this fixture — round-2 blocker: this family was the frozenset's
    own completeness rule violated."""
    mod, _default_db, home = gateway
    # The lazy record must not spawn a real agent build on a 0.05 s timer.
    monkeypatch.setattr(mod, "_schedule_agent_build", lambda sid, delay=0.05: None)
    monkeypatch.setattr(mod, "_schedule_session_cap_enforcement", lambda: None)
    bob = home / "profiles" / "bob"
    _seed(bob, "20261204_000013_m", "parent chat", "the parent's last message")
    assert _row(mod, "bob")["last_session"]["id"] == "20261204_000013_m"

    resp = mod._methods["session.branch_stored"](2, {
        "parent_session_id": "20261204_000013_m", "profile": "bob", "source": "tui"})
    assert "result" in resp, f"branch_stored failed: {resp}"
    assert resp["result"]["messages_omitted"] is True

    # Newest-last-active puts the branch first; the floor would keep serving the
    # parent. The id, not a title, because the seed row's title is server-derived.
    last = _row(mod, "bob")["last_session"]
    assert last["id"] == resp["result"]["stored_session_id"]
    assert last["id"] != "20261204_000013_m"


# ── completeness: the frozenset's claim is test-enforced ─────────────────


def test_every_preview_mutating_rpc_is_wrapped_in_the_dispatch_table(gateway):
    """``_PREVIEW_MUTATING_METHODS`` states its own completeness rule; this pins
    it against the LIVE dispatch table. A name that does not exist, or one whose
    module registers after the install sweep and forgets to self-wrap
    (``session.foreign.import`` is exactly that module), fails here."""
    mod, _default_db, _home = gateway
    unwired = [name for name in cache._PREVIEW_MUTATING_METHODS
               if not getattr(mod._methods.get(name), "_previews_invalidated", False)]
    assert not unwired, f"preview-mutating RPCs not wrapped in server._methods: {sorted(unwired)}"


# ── the bounded-contract guard: an unwired write is NOT immediately visible ─


def test_unwired_write_stays_floor_bound(gateway):
    """A write that no production seam observed (here: a foreign writer touching
    the store out of band) must NOT become visible — that is the staleness the
    floor exists to bound, and a wiring that invalidated on every poll would
    erase it."""
    mod, _default_db, home = gateway
    bob = home / "profiles" / "bob"
    _seed(bob, "20261204_000011_k", "first chat")
    assert _row(mod, "bob")["last_session"]["title"] == "first chat"

    _seed(bob, "20261204_000012_l", "quiet foreign write")

    assert _row(mod, "bob")["last_session"]["title"] == "first chat"
    # And the entry is still merely cached, not poisoned: time proves it later.
    bob_key = str(home / "profiles" / "bob")
    assert bob_key in cache._SESSION_CACHE
    assert cache._SESSION_CACHE[bob_key][2] > 0  # (signature, fields, monotonic_ts)
