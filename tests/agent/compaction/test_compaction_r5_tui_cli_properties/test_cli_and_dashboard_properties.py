"""Classic CLI over a compression chain, the dashboard's sessions endpoints and bundle assets, and the
model-switch guard, driven through the real owners with generated inputs.

What runs for real (no ``unittest.mock``, no patched production function, no source reading):

* a session authority (``initialize_session_authority``) per example on its own loop thread, in a fresh Hermes
  home bound through ``set_hermes_home_override`` with a real ``config.yaml`` (what ``_load_gateway_config``
  reads); the classic CLI's ``GatewaySessionStore`` on a real ``GatewayConnection`` whose frames run through
  ``AuthorityConnection.dispatch``, and its real read-only ``state.db`` reader;
* ``HermesCLI`` (built with ``__new__`` like the prior-art suites): ``_get_status_bar_session_title``,
  ``/title`` (``_cmd_title``), ``_preload_resumed_session`` / ``_load_resumed_history_late``, and the owner's
  ``authorize`` receipt check (``restore_local_session``);
* the dashboard: ``hermes_cli.web_server.app`` under a ``TestClient`` with the session token
  (``/api/sessions/stats``, ``/api/sessions/bulk-delete``, ``DELETE /api/sessions/{id}`` admitted through a
  real ``SessionAuthority`` recorded on ``app.state``), and ``mount_spa`` on a fresh FastAPI app whose dist
  is chosen through ``app.state.web_dist`` (the per-request dist route production uses for the Webapp);
* ``merge_preflight_compression_warning`` / ``_estimate_tokens`` / ``enrich_model_switch_warnings_for_gateway``
  on a real ``ContextCompressor``, the real context-length resolver (its endpoint probe aims at the closed
  loopback port ``127.0.0.1:9`` and fails fast), a real gateway ``SessionStore`` transcript and the real
  ``gateway.run._load_gateway_config`` reading the home's ``config.yaml``.

Stand-ins, each at a boundary the property does not judge:

* ``_Runner`` / ``_IdleRunner`` are the gateway runner process object an authority boots on (session store,
  no adapters), as ``tests.fixtures.gateway_owner`` and the legacy dashboard test build it.
* ``_Screen.invalidate`` is the prompt_toolkit application's repaint request, and ``_terminal`` binds
  prompt_toolkit's output to a buffer (``create_app_session``): the terminal.
* ``_Host`` / ``_GatewayRunner`` carry only the agent and runner attributes the switch guard reads (the agent
  host and the gateway runner process).
* The resume property evicts the live owner entry from ``authority.sessions`` (what idle retirement does) so
  ``authorize`` must restore it from its stored receipt.

Legacy behaviours replaced: ``tests/hermes_cli/test_cli_title_follows_compression.py``,
``test_resume_compressed_gateway_id.py``, ``test_precompressed_assets.py``,
``test_web_server_sessions_compression.py`` and ``test_context_switch_guard.py`` (see each section).
"""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import io
import json
import tempfile
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st

from hermes_constants import reset_hermes_home_override, set_hermes_home_override

_FEW = settings(max_examples=4, deadline=None, phases=[Phase.explicit, Phase.reuse, Phase.generate],
                suppress_health_check=[HealthCheck.too_slow])
_FAST = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_SOME = settings(_FAST, max_examples=15)
_PROFILE_CONFIG = {"platform_toolsets": {"cli": []}, "model": "m"}


@contextlib.contextmanager
def _home(config: dict | None = None):
    """A fresh Hermes home per example, bound as this context's home, with *config* as its ``config.yaml``."""
    home = Path(tempfile.mkdtemp(prefix="hyp-r5a-home-"))
    if config is not None:
        (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")  # JSON is YAML
    token = set_hermes_home_override(str(home))
    try:
        yield home
    finally:
        reset_hermes_home_override(token)  # kept on disk: a log handler may still hold its logs/ dir


@contextlib.contextmanager
def _terminal():
    """prompt_toolkit's output bound to a buffer: what ``_cprint`` paints, as text."""
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.output.plain_text import PlainTextOutput

    buffer = io.StringIO()
    with create_app_session(output=PlainTextOutput(buffer)):
        yield buffer


# ── a gateway owner in this process ────────────────────────────────────────────────────────────────


class _Runner:
    """The gateway runner the authority boots on (see the module docstring)."""

    def __init__(self, store) -> None:
        self.session_store, self._session_db, self.adapters, self._draining = store, store.persistence, {}, False

    def _cached_agent_for(self, route):
        return None

    def _evict_cached_agent(self, route):
        return None

    def _adapter_for_source(self, source):
        return self.adapters.get(source.platform)

    def _adapters_for_profile(self, profile):
        return self.adapters


class _Socket:
    """One client socket: each request runs on the owner's loop through ``AuthorityConnection.dispatch``."""

    def __init__(self, connection, loop) -> None:
        self.connection, self.loop, self.events = connection, loop, asyncio.Queue()

    async def rpc(self, method, *, _timeout=None, **params):
        from hermes_cli.gateway_client import rpc_error
        frame = {"id": 1, "method": method, "params": params}
        reply = await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(self.connection.dispatch(frame), self.loop))
        if "error" in reply:
            raise rpc_error(reply["error"])
        return reply["result"]


class _Owner:
    """The profile at *home*'s gateway owner; ``client()`` is a classic CLI's store on its own connection."""

    def __init__(self, home: Path) -> None:
        from gateway.config import GatewayConfig
        from gateway.session import SessionStore
        from gateway.session_authority import initialize_session_authority
        self.home, self.profile = home, str(home)
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.store = SessionStore(home / "sessions", GatewayConfig())
        self.persistence = self.store.persistence
        self.sockets, self.clients = [], []
        self.authority = self.run(initialize_session_authority(_Runner(self.store), profile_id=self.profile,
                                                               instance_id="owner"))

    def run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(30)

    async def _open(self):
        from gateway.session_controls import AuthorityConnection
        self.sockets.append(_Socket(AuthorityConnection(self.authority, object(), {"user_id": "owner"}), self.loop))
        return self.sockets[-1]

    @asynccontextmanager
    async def _dial(self):
        yield await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(self._open(), self.loop))

    def client(self):
        from hermes_cli.gateway_connection import GatewayConnection
        from hermes_cli.gateway_session_store import GatewaySessionStore
        self.clients.append(GatewaySessionStore(GatewayConnection(connect=self._dial)))
        return self.clients[-1]

    def close(self) -> None:
        for client in self.clients:
            client.connection.close()
            client.close_reader()
        for socket in self.sockets:
            self.run(socket.connection.close())
        self.store.close_all_db_handles()
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)


@contextlib.contextmanager
def _owned_home():
    with _home(_PROFILE_CONFIG) as home:
        owner = _Owner(home)
        try:
            yield owner
        finally:
            owner.close()


def _opened_cli(store):
    """A classic CLI on its gateway store, holding the session the owner created for it."""
    from cli import HermesCLI
    cli = HermesCLI.__new__(HermesCLI)
    cli._session_db, cli._pending_title, cli._app = store, None, None
    cli.model, cli.agent, cli.session_start, cli.conversation_history = "m", None, datetime.now(), []
    cli.session_id = store.open_session(cli)
    return cli


def _compress(rows, parent: str, child: str) -> None:
    """Publish *child* as *parent*'s compression continuation under the compression lock, as a rotation does."""
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    history = [{"role": "user", "content": f"retained {child}"}, {"role": "assistant", "content": "history"}]
    assert rows.coordination.try_acquire_compression_lock(session_id=parent, holder="fixture")
    try:
        rows.lineage.publish_compression_child(parent, CompressionChild(session_id=child, source=rows.sessions.get(
            parent).source), [NewMessage.from_live(m) for m in history], compression_lock_holder="fixture")
    finally:
        rows.coordination.release_compression_lock(session_id=parent, holder="fixture")


class _Screen:
    """The prompt_toolkit application's repaint request (see the module docstring)."""

    def __init__(self) -> None:
        self.repainted = threading.Event()

    def invalidate(self) -> None:
        self.repainted.set()


# ── classic CLI: the session title follows the compression tip ─────────────────────────────────────

_TITLES = st.sampled_from(["weekly digest", "Q3 plan", "release notes", "bug bash"])


@_FEW
@given(depth=st.integers(min_value=0, max_value=3), title=_TITLES, rename=st.sampled_from(["renamed", "next up"]))
@example(depth=1, title="weekly digest", rename="renamed")
def test_status_bar_and_title_command_read_and_write_the_compression_tip(depth, title, rename):
    """The bar's first paint never waits for (or opens) state.db: it paints no title and the reader opens on a
    worker that asks for a repaint; from then on the bar and ``/title`` show the tip's title although the CLI
    keeps the creation id, and ``/title <name>`` renames the tip, never the root. Closing the reader (a snapshot
    restore) while state.db is being replaced keeps this session's last title and lends none to another one."""
    from persistence_assembly import profile_scope, store_location

    with _owned_home() as owner:
        rows = owner.persistence
        cli = _opened_cli(owner.client())
        root = tip = cli.session_id
        rows.sessions.set_title(root, title)
        for n in range(depth):
            child = f"seg-{n + 2}"
            _compress(rows, tip, child)
            rows.sessions.set_title(child, title)  # the rotation moves the name onto the live segment
            tip = child
        assert rows.sessions.get_title(tip) == title
        assert depth == 0 or rows.sessions.get_title(root) is None  # the precondition the CLI used to miss

        screen = _Screen()
        cli._app = screen
        assert cli._get_status_bar_session_title() == ""  # a synchronous read would already show the title
        assert screen.repainted.wait(30)
        reader = cli._session_db.persistence
        assert reader is not None and cli._get_status_bar_session_title() == title
        with _terminal() as shown:
            cli._cmd_title("/title")
        assert f"Title: {title}" in shown.getvalue() and cli.session_id == root

        with _terminal() as shown:
            cli._cmd_title(f"/title {rename}")
        assert (rows.sessions.get_title(tip), cli.session_id) == (rename, root)
        assert depth == 0 or rows.sessions.get_title(root) is None
        assert cli._get_status_bar_session_title() == rename
        assert cli._session_db.persistence is reader  # opened once, by the worker

        db = store_location(profile_scope(home=owner.home))
        moved = db.with_name("state.db.replacing")
        cli._session_db.close_reader()
        db.rename(moved)
        try:
            cli._status_bar_title_checked_at = 0.0
            assert cli._get_status_bar_session_title() == rename
            cli.session_id = "replacement"
            assert cli._get_status_bar_session_title() == ""
        finally:
            moved.rename(db)


# ── classic CLI: --resume of a compressed root addresses the receipt owner ─────────────────────────


def _resume_paths():
    from cli import HermesCLI
    return {"preload": HermesCLI._preload_resumed_session, "late": HermesCLI._load_resumed_history_late}


@_FEW
@given(compressions=st.integers(min_value=1, max_value=3), path=st.sampled_from(["preload", "late"]))
@example(compressions=2, path="preload")
@example(compressions=2, path="late")
def test_resume_of_a_compressed_root_reads_the_tip_and_addresses_the_receipt_owner(compressions, path):
    """Either resume path reads the transcript from the live tip segment but keeps addressing the gateway by
    the id it owns the creation receipt for: ``authorize`` (every turn, ``/undo``, ``/rollback``) restores that
    owner from its receipt, while the tip segment alone is still refused ``storage_unavailable``."""
    from rich.console import Console

    from cli import HermesCLI
    from gateway.session_contract import SessionActor, SessionRef
    from persistence.core.errors import AuthorityRefusal

    with _owned_home() as owner:
        rows = owner.persistence
        root = tip = _opened_cli(owner.client()).session_id
        live = owner.authority.sessions[root]
        for n in range(compressions):
            child = f"seg-{n + 2}"
            owner.store._record_gateway_session_peer(tip, live.route, live.source)
            _compress(rows, tip, child)
            owner.store._record_gateway_session_peer(child, live.route, live.source)
            tip = child

        store = owner.client()
        assert store.attach(root)["stored_session_id"] == root  # _ensure_gateway_session opens the target first
        cli = HermesCLI.__new__(HermesCLI)
        cli._resumed, cli._session_db, cli.session_id = True, store, root
        cli.session_start, cli.conversation_history, cli.tool_progress_mode = None, [], "off"
        cli.model, cli.provider, cli.console = "m", None, Console(file=io.StringIO())
        with contextlib.redirect_stderr(io.StringIO()):
            assert _resume_paths()[path](cli) is True
        assert [m["content"] for m in cli.conversation_history] == [f"retained {tip}", "history"]
        assert cli.session_id == root

        actor = SessionActor(live.source.user_id, owner.profile, frozenset({"session:read", "session:control"}),
                             "socket")
        owner.authority.sessions.pop(root)  # evicted: the next admission restores it from its receipt
        owner.authority.authorize(actor, SessionRef(owner.profile, cli.session_id), "session:control")
        assert root in owner.authority.sessions
        try:
            owner.authority.authorize(actor, SessionRef(owner.profile, tip), "session:control")
        except AuthorityRefusal as refused:
            assert refused.reason == "storage_unavailable"
        else:
            raise AssertionError("the tip segment has no receipt of its own")


# ── dashboard: bundle assets in the best coding the browser accepts ────────────────────────────────

_PLAIN = b"export const answer = 42;\n" * 400
_BR = b"brotli copy"  # not real Brotli: the server never looks inside a copy, it only labels it
_ASSETS: list = []


def _asset_client():
    """``mount_spa`` on a fresh app serving a dist with br/gz copies beside two assets and one without."""
    if not _ASSETS:
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from hermes_cli.web_server_dashboard import mount_spa
        dist = Path(tempfile.mkdtemp(prefix="hyp-r5a-dist-"))
        assets = dist / "assets"
        assets.mkdir()
        for name in ("app.js", "app.css"):
            (assets / name).write_bytes(_PLAIN)
            (assets / f"{name}.br").write_bytes(_BR)
            (assets / f"{name}.gz").write_bytes(gzip.compress(_PLAIN))
        (assets / "old.js").write_bytes(_PLAIN)
        app = FastAPI()
        app.state.web_dist = dist
        mount_spa(app)
        _ASSETS.append(TestClient(app))
    return _ASSETS[0]


def _get(path: str, **headers):
    with _asset_client().stream("GET", path, headers=headers) as response:
        return response, b"".join(response.iter_raw())


def _offered(accept: str) -> set[str]:
    """The codings *accept* offers with q > 0, parsed independently of the server (``x-`` aliases folded)."""
    offered = set()
    for item in accept.split(","):
        name, *params = [part.strip() for part in item.split(";")]
        q = 1.0
        for param in params:
            key, _, value = param.partition("=")
            if key.strip().lower() == "q":
                q = float(value)
        name = name.lower()
        if q > 0 and name:
            offered.add(name.removeprefix("x-"))
    return offered


def _expected_coding(accept: str) -> str | None:
    offered = _offered(accept)
    return next((coding for coding in ("br", "gzip") if coding in offered), None)


_CODING = st.sampled_from(["br", "gzip", "x-gzip", "zstd", "identity", "deflate", "*", "BR", "GZip", "compress"])
_Q = st.sampled_from([None, "0", "0.0", "0.000", "0.001", "0.5", "1", "1.0", "1.000"])
_WS = st.sampled_from(["", " ", "  "])
_ITEM = st.tuples(_CODING, _Q, _WS, _WS).map(lambda t: t[0] if t[1] is None else f"{t[0]}{t[2]};{t[3]}q={t[1]}")
_ACCEPT = st.tuples(st.lists(_ITEM, max_size=5), _WS).map(lambda t: f",{t[1]}".join(t[0]))
_FIXED = {"br": "br", "gzip": "gzip, deflate", None: "identity"}


@_SOME
@given(accept=_ACCEPT, asset=st.sampled_from(["app.js", "app.css"]), start=st.integers(0, 50),
       span=st.integers(0, 50))
@example(accept="gzip, deflate, br, zstd", asset="app.js", start=0, span=5)
@example(accept="gzip, deflate", asset="app.css", start=0, span=5)
@example(accept="br;q=0, gzip", asset="app.js", start=0, span=5)
@example(accept="identity", asset="app.css", start=0, span=5)
@example(accept="x-gzip ; q=0.5, BR;q=0.000", asset="app.js", start=3, span=0)
def test_an_asset_is_sent_in_the_best_coding_the_browser_accepts(accept, asset, start, span):
    """The copy of the best coding the browser accepts (br over gzip, q=0 excluded, any order, case or
    spacing) is sent with its own length, the asset's type and immutable caching; a script varies on
    Accept-Encoding whatever is sent and revalidates only against the same coding's ETag; a byte range is the
    plain file; a bundle built before copies existed is sent plain."""
    coding = _expected_coding(accept)
    response, body = _get(f"/assets/{asset}", **{"accept-encoding": accept})
    assert (response.status_code, response.headers.get("content-encoding")) == (200, coding)
    assert body == {"br": _BR, None: _PLAIN}.get(coding, body)
    assert coding != "gzip" or gzip.decompress(body) == _PLAIN
    assert int(response.headers["content-length"]) == len(body)
    assert response.headers["content-type"].startswith(
        "text/css" if asset == "app.css" else ("text/javascript", "application/javascript"))
    assert "immutable" in response.headers["cache-control"]
    if asset == "app.js" or coding is not None:
        assert response.headers["vary"] == "Accept-Encoding"

    ranged, part = _get(f"/assets/{asset}", range=f"bytes={start}-{start + span}", **{"accept-encoding": accept})
    if asset == "app.js":
        assert (ranged.status_code, part, "content-encoding" in ranged.headers) == (
            206, _PLAIN[start:start + span + 1], False)
        etag = response.headers["etag"]
        for other, header in _FIXED.items():
            revalidated, _ = _get("/assets/app.js", **{"accept-encoding": header, "if-none-match": etag})
            assert revalidated.status_code == (304 if other == coding else 200), (other, coding)
            assert revalidated.headers["vary"] == "Accept-Encoding"
    old, plain = _get("/assets/old.js", **{"accept-encoding": accept})
    assert (old.status_code, plain, "content-encoding" in old.headers) == (200, _PLAIN, False)


# ── dashboard: sessions stats and deletes against compression chains ───────────────────────────────

# One conversation: (chain links, archived, selected for bulk delete, ended standalone).
_CONVERSATION = st.tuples(st.integers(min_value=1, max_value=4), st.booleans(), st.booleans(), st.booleans())


def _seed_forest(conversations) -> list[list[str]]:
    """Each conversation as a chain root -> ... -> tip (every link but the tip ended ``compression``)."""
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope
    chains = []
    db = open_persistence(profile_scope())
    try:
        for n, (links, archived, _selected, ended) in enumerate(conversations):
            ids = [f"c{n}-l{i}" for i in range(links)]
            for i, sid in enumerate(ids):
                parent = ids[i - 1] if i else None
                db.sessions.create(NewSession(session_id=sid, source="tui", parent_session_id=parent))
                if i < links - 1:
                    db.sessions.end(sid, "compression")
            if links == 1 and ended:
                db.sessions.end(ids[0], "user_exit")
            if links == 1 and archived:
                db.sessions.set_archived(ids[0], True)
            chains.append(ids)
    finally:
        db.close()
    return chains


def _surviving(ids) -> set[str]:
    from persistence_assembly import open_persistence, profile_scope
    db = open_persistence(profile_scope())
    try:
        return {sid for sid in ids if db.sessions.get(sid) is not None}
    finally:
        db.close()


class _IdleRunner:
    """The gateway runner a dashboard-side owner reads: only whether it is draining."""

    _draining = False


def _dashboard():
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return app, client


@_FEW
@given(conversations=st.lists(_CONVERSATION, min_size=1, max_size=6), single=st.integers(min_value=0))
@example(conversations=[(4, False, False, False), (1, True, False, False), (1, False, False, False)], single=0)
@example(conversations=[(2, False, True, False), (3, False, True, False), (2, False, False, False),
                        (1, False, False, False)], single=2)
def test_sessions_stats_and_deletes_follow_the_collapsed_conversation_list(conversations, single):
    """The stats pair with the list, which collapses each compression chain to one row: total, active and
    archived count conversations, not chain links. Bulk-deleting the selected rows (each a chain tip) removes
    every link of those chains, reports the selected count and leaves every other conversation untouched;
    deleting one listed tip through the owner removes its whole chain too."""
    from gateway.session_authority import LiveSession, SessionAuthority
    from persistence_assembly import open_persistence, profile_scope

    app, client = _dashboard()
    with _home() as home:
        chains = _seed_forest(conversations)
        archived = sum(1 for links, arch, _s, _e in conversations if links == 1 and arch)
        stats = client.get("/api/sessions/stats").json()
        assert (stats["total"], stats["active_store"], stats["archived"]) == (
            len(chains), len(chains) - archived, archived), stats

        selected = [ids for ids, conv in zip(chains, conversations, strict=True) if conv[2]]
        kept = [ids for ids, conv in zip(chains, conversations, strict=True) if not conv[2]]
        response = client.post("/api/sessions/bulk-delete", json={"ids": [ids[-1] for ids in selected]})
        assert response.status_code == 200
        assert response.json() == {"ok": True, "deleted": len(selected), "skipped_active": []}
        every = [sid for ids in chains for sid in ids]
        assert _surviving(every) == {sid for ids in kept for sid in ids}
        if not kept:
            return

        target = kept[single % len(kept)]
        db = open_persistence(profile_scope())
        handle = open_persistence(profile_scope(home=home))
        authority = SessionAuthority(_IdleRunner(), profile_id=str(home), instance_id="owner",
                                     epoch=db.runtime.begin_epoch(instance_id="owner"), persistence=handle)
        authority.sessions[target[-1]] = LiveSession(None, "route")
        app.state.session_authority = authority  # the dashboard never opens a second writer: it admits via the owner
        try:
            snap = client.get(f"/api/sessions/{target[-1]}/mutation-snapshot").json()
            response = client.delete(f"/api/sessions/{target[-1]}", params={
                "request_id": "delete-chain", "expected_revision": snap["runtime_revision"],
                "expected_generation": snap["runtime_generation"]})
        finally:
            app.state._state.pop("session_authority", None)
            db.close()
            handle.close()
        assert response.status_code == 200, response.text
        assert response.json().get("ok") is True
        assert _surviving(every) == {sid for ids in kept if ids is not target for sid in ids}


# ── model switch: the preflight warning's window and size sources ──────────────────────────────────

_LOOPBACK = "http://127.0.0.1:9/v1"  # nothing listens: the real endpoint probe fails fast
_CUSTOM = [{"name": "qwen-token-plan", "base_url": _LOOPBACK,
            "models": {"qwen3.9-max-preview": {"context_length": 1_048_576}}}]


class _Host:
    """The agent attributes the switch guard reads, around a real compressor (see the module docstring)."""

    def __init__(self, compressor, *, custom_providers=None, session_prompt_tokens: int = 0) -> None:
        self.model, self.provider, self.context_compressor = "MiniMax-M3", "minimax", compressor
        self.compression_enabled, self.conversation_history = True, []
        self.base_url, self.api_key, self._custom_providers = "https://api.minimax.example/v1", "", custom_providers
        self._cached_system_prompt, self.tools = "", None
        self.session_prompt_tokens = session_prompt_tokens


def _compressor(context_length: int):
    from agent.compaction.context_compressor import ContextCompressor
    return ContextCompressor(model="big-model", threshold_percent=0.5, protect_first_n=3, protect_last_n=20,
                             quiet_mode=True, config_context_length=context_length)


def _switch(model: str, provider: str, **extra):
    from hermes_cli.model_switch import ModelSwitchResult
    return ModelSwitchResult(success=True, new_model=model, target_provider=provider, provider_changed=True,
                             api_key="k", base_url=_LOOPBACK, api_mode="chat_completions", provider_label=provider,
                             **extra)


def _transcript(turns: int, words: int) -> list[dict]:
    return [{"role": ("user", "assistant")[i % 2], "content": f"turn {i} " + "word " * words} for i in range(turns)]


@_SOME
@given(words=st.integers(min_value=3_500, max_value=8_000), source=st.sampled_from(["kwarg", "snapshot", "none"]))
@example(words=5_000, source="kwarg")
@example(words=5_000, source="snapshot")
@example(words=5_000, source="none")
def test_custom_provider_context_length_suppresses_a_false_shrink_warning(words, source):
    """Switching onto a custom endpoint that declares a 1,048,576 window (passed in, or the agent's own
    ``custom_providers`` snapshot) never warns a ~100k-300k session; with neither, the probe fails and the
    catalog's smaller ``qwen`` window warns of the shrink, never quoting the unused custom window."""
    from hermes_cli.context_switch_guard import _estimate_tokens, merge_preflight_compression_warning

    with _home():
        compressor = _compressor(1_000_000)
        agent = _Host(compressor, custom_providers=_CUSTOM if source == "snapshot" else None)
        messages = _transcript(30, words)
        estimate = _estimate_tokens(agent, messages)
        result = _switch("qwen3.9-max-preview", "qwen-token-plan", model_info=None)
        merge_preflight_compression_warning(result, agent=agent, messages=messages,
                                            custom_providers=_CUSTOM if source == "kwarg" else None)
    if source != "none":
        assert not result.warning_message
        return
    warning = result.warning_message or ""
    assert "preflight compression" in warning and "shrinks (1,000,000 → " in warning, warning
    assert f"~{estimate:,} tokens" in warning and "1,048,576" not in warning


@_FAST
@given(last=st.one_of(st.just(0), st.integers(min_value=1, max_value=900_000)),
       lifetime=st.integers(min_value=0, max_value=50_000_000), short=st.integers(min_value=0, max_value=24))
@example(last=0, lifetime=16_282_033, short=0)
def test_a_lifetime_prompt_counter_is_never_a_size_estimate(last, lifetime, short):
    """Without a history the guard's size is the last measured prompt, and with none measured it has no size at
    all: ``session_prompt_tokens`` sums every call and is never read as one. Once an exchange is present,
    its size depends on the messages, independent of either counter."""
    from agent.model_metadata import estimate_request_tokens_rough
    from hermes_cli.context_switch_guard import _estimate_tokens

    compressor = _compressor(200_000)
    compressor.last_prompt_tokens = last
    agent = _Host(compressor, session_prompt_tokens=lifetime)
    assert _estimate_tokens(agent, None) == (last or None)
    messages = _transcript(short, 10)
    expected = estimate_request_tokens_rough(messages) if short >= 2 else None
    assert _estimate_tokens(agent, messages) == expected


def test_short_history_warning_depends_on_tool_result_size():
    from hermes_cli.context_switch_guard import merge_preflight_compression_warning

    call = {"id": "sample", "type": "function", "function": {"name": "read", "arguments": "{}"}}
    with _home():
        agent = _Host(_compressor(200_000))
        for words, expected in [(1, False), (24_000, True)]:
            messages = [
                {"role": "user", "content": "Read the report."},
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "sample", "content": "word " * words},
                {"role": "assistant", "content": "Done."},
            ]
            result = _switch("small-model", "openrouter", model_info=None)
            merge_preflight_compression_warning(
                result, agent=agent, messages=messages, config_context_length=32_000,
                configured_model="small-model", configured_provider="openrouter", configured_base_url=_LOOPBACK)
            if expected:
                assert "may trigger preflight compression" in (result.warning_message or "")
            else:
                assert not result.warning_message


class _GatewayRunner:
    """The gateway runner attributes the enrichment reads (see the module docstring)."""

    def __init__(self, agent, store) -> None:
        self._agent_cache_lock, self._agent_cache = threading.Lock(), {"chat-key": (agent, None)}
        self._session_db, self.session_store = store.persistence, store


@_FEW
@given(turns=st.integers(min_value=0, max_value=40), words=st.integers(min_value=100, max_value=1_500))
@example(turns=40, words=1_500)
@example(turns=20, words=100)
def test_gateway_switch_warning_estimates_from_the_stored_transcript(turns, words):
    """A messaging chat's agent has no measured prompt before its first turn on the new model, so the warning
    sizes the chat from its stored transcript: it warns exactly when that transcript's estimate reaches the
    trigger of the configured 32,000 window, and quotes that estimate."""
    from gateway.config import GatewayConfig, Platform
    from gateway.run import _load_gateway_config
    from gateway.session import SessionSource, SessionStore
    from hermes_cli.context_switch_guard import _estimate_tokens, enrich_model_switch_warnings_for_gateway
    from persistence.conversation.messages import NewMessage

    config = {"model": {"default": "small-model", "provider": "openrouter", "base_url": _LOOPBACK,
                        "context_length": 32_000}}
    with _home(config) as home:
        store = SessionStore(home / "sessions", GatewayConfig())
        try:
            source = SessionSource(platform=Platform.TELEGRAM, chat_id="chat-1", user_id="u-1")
            session_id = store.get_or_create_session(source).session_id
            for message in _transcript(turns, words):
                store.persistence.messages.append(session_id, NewMessage.from_live(message))
            compressor = _compressor(200_000)
            agent = _Host(compressor)
            agent.base_url = ""
            assert not compressor.last_prompt_tokens
            stored = [m.as_openai_message() for m in store.persistence.messages.read_conversation(session_id)]
            estimate = _estimate_tokens(agent, stored)
            result = _switch("small-model", "openrouter", model_info=None)
            result.provider_changed = False
            enrich_model_switch_warnings_for_gateway(result, _GatewayRunner(agent, store), session_key="chat-key",
                                                     source=source, load_gateway_config=_load_gateway_config)
        finally:
            store.close_all_db_handles()
    warning = result.warning_message or ""
    if estimate is None or estimate < 0.5 * 32_000:
        assert not warning
    if estimate is not None and estimate >= 32_000:
        assert "preflight compression" in warning
    if warning:
        assert f"~{estimate:,} tokens" in warning and "allows 32,000 (auto-compress at ~" in warning
