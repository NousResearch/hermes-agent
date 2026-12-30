"""``hermes sessions repair-profiles``: the backward-looking half of the per-profile store model.

The forward-only fixes (#88734 store routing, the #88381 inheritance fence, #76423 topic labels,
#75198 voice keys) put NEW state in the right place; nothing settled what earlier releases left
crossed. One fixture carries all six kinds of crossing; the contracts are that a dry run mutates
nothing, that apply settles every repairable finding, and that a second apply finds nothing.
Part of #88715.
"""
from __future__ import annotations

import json
import sqlite3
from argparse import Namespace
from pathlib import Path

import pytest

from persistence.conversation.sessions import MAX_TITLE_LENGTH
from persistence.sqlite.admin import SQLiteProfileRepairAdmin
from persistence_assembly import open_persistence, open_profile_repair, profile_scope
from tests.fixtures.storage_holder import api_binding_key, policy_key
from tests.fixtures.storage_read import session_row, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session

ROOT_KEY = "agent:main:telegram:dm:100"
ACME_KEY = "agent:acme:telegram:dm:200"
BETA_KEY = "agent:beta:telegram:dm:300"
GHOST_KEY = "agent:ghost:telegram:dm:400"


@pytest.fixture
def homes(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    from hermes_cli.profiles import create_profile
    for name in ("acme", "beta"):
        create_profile(name, no_alias=True, no_skills=True)
    return {"default": root, "acme": root / "profiles" / "acme", "beta": root / "profiles" / "beta"}


def _store(home: Path):
    """A storage handle on the profile store at ``home``; the caller closes it."""
    return open_persistence(profile_scope(home=home))


def _session(store, sid: str, key: str, *, profile: str, parent=None, messages=2, chat_id=None,
             source="telegram", origin_json=None):
    seed_session(store, sid, source, session_key=key, chat_id=chat_id or key.rsplit(":", 1)[-1],
                 chat_type="dm", profile_name=profile, parent_session_id=parent, system_prompt="sys",
                 origin_json=origin_json)
    for i in range(messages):
        seed_messages(store, sid, {"role": "user" if i % 2 == 0 else "assistant", "content": f"{sid} m{i}"})


def _local_origin(chat_id: str, profile: str = "default") -> str:
    return json.dumps({"platform": "local", "chat_id": chat_id, "user_id": chat_id, "profile": profile})


def _receipt(sid: str, route: str, chat_id: str, profile: str = "default") -> str:
    return json.dumps({
        "session_id": sid,
        "route": route,
        "entry": {"session_id": sid, "session_key": route,
                  "origin": json.loads(_local_origin(chat_id, profile))},
        "policy": {"source": "local"},
    })


def _seed_crossings(homes):
    """Every defect the command knows, spread over the three stores."""
    root = _store(homes["default"])
    acme = _store(homes["acme"])
    beta = _store(homes["beta"])
    scope = str((homes["default"] / "sessions").resolve())

    # healthy controls — must survive untouched
    _session(root, "ok-root", ROOT_KEY, profile="default")
    _session(acme, "ok-acme", ACME_KEY, profile="acme")
    root.routing.upsert_routing_entry(ACME_KEY, json.dumps({"session_key": ACME_KEY, "session_id": "ok-acme"}), routing_scope=scope)

    # 1. label ≠ key namespace (row in the right store)
    _session(acme, "mislabelled", "agent:acme:telegram:dm:201", profile="default")
    # 2. wrong store: acme's key in the root store, with a compressed parent it points at (moves whole)
    _session(root, "stray-parent", "agent:acme:telegram:dm:202", profile="acme", messages=3)
    _session(root, "stray-child", "agent:acme:telegram:dm:202", profile="acme", parent="stray-parent")
    #    …and a legacy agent:main row inside acme's store (reported, not repaired by default)
    _session(acme, "legacy-main", "agent:main:telegram:dm:203", profile="default")
    #    …and a row keyed to a profile that does not exist
    _session(root, "ghost", GHOST_KEY, profile="ghost")
    # 3. parent crossing namespaces inside beta's store: beta's own child forked from an acme row
    #    (which is itself a wrong-store row and moves out — the child must not follow a pointer
    #    into another profile's store)
    _session(beta, "beta-parent", BETA_KEY, profile="beta")
    _session(beta, "acme-in-beta", "agent:acme:telegram:dm:204", profile="acme")
    _session(beta, "beta-child", "agent:beta:telegram:dm:301", profile="beta", parent="acme-in-beta")
    # 4. routing rows: beta's index row copied into beta's store (#66887) + a ghost row in the root
    beta.routing.upsert_routing_entry(BETA_KEY, json.dumps({"session_key": BETA_KEY, "session_id": "beta-parent"}), routing_scope=scope)
    root.routing.upsert_routing_entry(GHOST_KEY, json.dumps({"session_key": GHOST_KEY, "session_id": "ghost"}), routing_scope=scope)
    # 5. profile-less topic binding + voice-mode entry for a chat only acme's bot holds
    acme.routing.bind_topic(chat_id="200", thread_id="7", user_id="200", session_key=ACME_KEY,
                            session_id="ok-acme", profile_name="default")
    (homes["default"] / "gateway_voice_mode.json").write_text(json.dumps({
        "telegram:200": "all",        # acme's chat, unprefixed
        "telegram:100": "voice_only",  # the default bot's chat — legitimately unprefixed
    }))
    # 6. sessions.json mirror entry for the ghost namespace
    (homes["default"] / "sessions").mkdir(exist_ok=True)
    (homes["default"] / "sessions" / "sessions.json").write_text(json.dumps({
        "_README": "x", GHOST_KEY: {"session_key": GHOST_KEY, "session_id": "ghost"},
        ROOT_KEY: {"session_key": ROOT_KEY, "session_id": "ok-root"},
    }))
    for store in (root, acme, beta):
        store.close()


def _dump(path: Path) -> dict:
    """Every user table as sorted row tuples — the whole-file mutation oracle for the dry run."""
    conn = sqlite3.connect(path)
    try:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
            "AND name NOT LIKE '%_fts%' ORDER BY name")]
        return {t: sorted(map(repr, conn.execute(f"SELECT * FROM {t}").fetchall())) for t in tables}
    finally:
        conn.close()


def _run(**kw) -> int:
    from hermes_cli.sessions_cmd import cmd_sessions
    args = Namespace(sessions_action="repair-profiles", apply=False, json=False, yes=True, legacy_main="report")
    for k, v in kw.items():
        setattr(args, k, v)
    return cmd_sessions(args) or 0


def _report() -> dict:
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert _run(json=True) == 0
    return json.loads(buf.getvalue())


def test_dry_run_names_every_crossing_and_changes_nothing(homes, capsys):
    _seed_crossings(homes)
    before = {name: _dump(home / "state.db") for name, home in homes.items()}
    files_before = {p.name: p.read_text(encoding="utf-8-sig") for p in (homes["default"] / "gateway_voice_mode.json",
                                                    homes["default"] / "sessions" / "sessions.json")}

    report = _report()

    kinds = {(f["kind"], f["subject"]) for f in report["findings"]}
    assert {
        ("mislabelled", "mislabelled"),
        ("wrong_store", "stray-parent"), ("wrong_store", "stray-child"),
        ("legacy_main", "legacy-main"),
        ("unclaimed_namespace", "ghost"),
        ("wrong_store", "acme-in-beta"), ("crossed_parent", "beta-child"),
        ("routing_unclaimed", f"{GHOST_KEY} (scope {str((homes['default'] / 'sessions').resolve())!r})"),
        ("topic_profile_less", "chat 200 thread 7"),
        ("voice_profile_less", "telegram:200"),
        ("sessions_json_unclaimed", GHOST_KEY),
    } <= kinds
    # beta's own routing row: a standalone gateway's index lives in its own store; nothing recorded a
    # multiplexing verdict here, so it is NOT reported as stray.
    assert not any(f["kind"] == "routing_stray" for f in report["findings"])
    # the healthy controls and the default bot's own voice key are not findings
    assert not any(f["subject"] in {"ok-root", "ok-acme", "telegram:100", ROOT_KEY} for f in report["findings"])
    # the two report-only kinds say why
    by_kind = {f["kind"]: f for f in report["findings"]}
    assert by_kind["legacy_main"]["action"] is None and "--legacy-main" in by_kind["legacy_main"]["reason"]
    assert by_kind["unclaimed_namespace"]["action"] is None and "ghost" in by_kind["unclaimed_namespace"]["reason"]

    assert {name: _dump(home / "state.db") for name, home in homes.items()} == before
    assert {p.name: p.read_text(encoding="utf-8-sig") for p in (homes["default"] / "gateway_voice_mode.json",
                                            homes["default"] / "sessions" / "sessions.json")} == files_before


def test_apply_settles_every_repairable_crossing_and_is_idempotent(homes, monkeypatch, capsys):
    _seed_crossings(homes)
    snapshots = []
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot",
                        lambda store: snapshots.append(store.profile) or f"snap-{store.profile}")

    assert _run(apply=True) == 0
    assert set(snapshots) == {"default", "acme", "beta"}

    root = _store(homes["default"])
    acme = _store(homes["acme"])
    beta = _store(homes["beta"])
    try:
        # 1. relabelled from the key
        assert session_row(acme, "mislabelled")["profile_name"] == "acme"
        # 2. moved whole: parent link and every message intact in the target, gone from the source
        assert session_row(root, "stray-parent") is None and session_row(root, "stray-child") is None
        moved_child = session_row(acme, "stray-child")
        assert moved_child["profile_name"] == "acme" and moved_child["parent_session_id"] == "stray-parent"
        assert len(transcript_rows(acme, "stray-parent")) == 3 and len(transcript_rows(acme, "stray-child")) == 2
        assert session_row(acme, "stray-parent")["system_prompt"] == "sys"
        #    legacy agent:main row and the ghost row are left exactly as they were
        assert session_row(acme, "legacy-main")["session_key"] == "agent:main:telegram:dm:203"
        assert session_row(root, "ghost")["session_key"] == GHOST_KEY
        # 3. severed, own identity kept; the acme row it pointed at moved to acme's store
        child = session_row(beta, "beta-child")
        assert child["parent_session_id"] is None and child["profile_name"] == "beta"
        assert session_row(beta, "acme-in-beta") is None and session_row(acme, "acme-in-beta") is not None
        # 4. ghost routing row dropped, acme's healthy row kept, beta's own row kept (standalone)
        scope = str((homes["default"] / "sessions").resolve())
        assert set(root.routing.load_routing_entries(routing_scope=scope)) == {ACME_KEY}
        assert set(beta.routing.load_routing_entries(routing_scope=scope)) == {BETA_KEY}
        # 5. topic binding carries acme; voice key prefixed only for acme's chat
        assert acme.routing.get_topic_binding(chat_id="200", thread_id="7", profile_name="acme") is not None
        assert acme.routing.get_topic_binding(chat_id="200", thread_id="7", profile_name="default") is None
        voice = json.loads((homes["default"] / "gateway_voice_mode.json").read_text(encoding="utf-8-sig"))
        assert voice == {"acme:telegram:200": "all", "telegram:100": "voice_only"}
        # 6. ghost mirror entry dropped, the default's kept
        mirror = json.loads((homes["default"] / "sessions" / "sessions.json").read_text(encoding="utf-8-sig"))
        assert set(mirror) == {"_README", ROOT_KEY}
        # controls untouched
        assert session_row(root, "ok-root")["profile_name"] == "default"
        assert session_row(acme, "ok-acme")["profile_name"] == "acme"
    finally:
        for store in (root, acme, beta):
            store.close()

    # idempotent: only the two report-only findings remain, and nothing is repairable
    report = _report()
    assert {f["kind"] for f in report["findings"]} == {"legacy_main", "unclaimed_namespace"}
    assert report["repairable"] == 0


def test_apply_refuses_while_a_gateway_owns_a_store(homes, monkeypatch, capsys):
    _seed_crossings(homes)
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.live_gateway_homes",
                        lambda stores: [("default", 4242)])
    before = _dump(homes["default"] / "state.db")

    assert _run(apply=True) == 1

    assert "pid 4242" in capsys.readouterr().err
    assert _dump(homes["default"] / "state.db") == before


def test_legacy_main_rekey_adopts_a_standalone_gateways_history(homes, monkeypatch):
    """The #113884 incident: multiplexing switched on, every existing key of the named profile's own
    gateway stopped resolving. ``--legacy-main rekey`` gives them the namespace the multiplexer reads."""
    _seed_crossings(homes)
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot", lambda store: "snap")

    assert _run(apply=True, legacy_main="rekey") == 0

    acme = _store(homes["acme"])
    try:
        row = session_row(acme, "legacy-main")
        assert row["session_key"] == "agent:acme:telegram:dm:203" and row["profile_name"] == "acme"
    finally:
        acme.close()
    assert not any(f["kind"] == "legacy_main" for f in _report()["findings"])


def test_legacy_main_rekey_aligns_sessions_receipts_and_routing_atomically(homes):
    """A standalone gateway's ``agent:main:`` history is one identity spread over three tables.

    Rekeying only ``sessions`` leaves the receipt and the routing index naming the old route, so the
    next resume refuses. The fix must move the row, its ``state_meta`` receipt and every scoped
    ``gateway_routing`` row (including the entry JSON) in one transaction, and a second run must not
    append another namespace or rewrite anything.
    """
    sid, legacy_key = "legacy-local", "agent:main:local:dm:legacy-local"
    entry = _receipt(sid, legacy_key, "legacy-local")
    entry_json = json.dumps(json.loads(entry)["entry"])
    acme = _store(homes["acme"])
    try:
        _session(acme, sid, legacy_key, profile="default", source="local",
                 origin_json=_local_origin("legacy-local"))
        acme.state_meta.set(policy_key(sid), entry)
        for scope in ("", "standalone-scope"):
            acme.routing.upsert_routing_entry(legacy_key, entry_json, routing_scope=scope)
    finally:
        acme.close()
    assert open_profile_repair(profile_scope(home=homes["acme"]), read_only=False).rekey_legacy_main_sessions(
        [sid], "acme") == 1

    new_key = "agent:acme:local:dm:legacy-local"
    acme = _store(homes["acme"])
    try:
        row = session_row(acme, sid)
        assert (row["session_key"], row["profile_name"]) == (new_key, "acme")
        assert json.loads(row["origin_json"])["profile"] == "acme"
        receipt = json.loads(acme.state_meta.get(policy_key(sid)))
        assert receipt["route"] == new_key
        assert receipt["entry"]["session_key"] == new_key
        assert receipt["entry"]["origin"]["profile"] == "acme"
        for scope in ("", "standalone-scope"):
            routing = acme.routing.load_routing_entries(routing_scope=scope)
            assert set(routing) == {new_key}
            payload = json.loads(routing[new_key])
            assert payload["session_key"] == new_key and payload["origin"]["profile"] == "acme"
    finally:
        acme.close()

    before = _dump(homes["acme"] / "state.db")
    assert open_profile_repair(profile_scope(home=homes["acme"]), read_only=False).rekey_legacy_main_sessions(
        [sid], "acme") == 0
    assert _dump(homes["acme"] / "state.db") == before
    assert not any(f["kind"] == "legacy_main" for f in _report()["findings"])


def test_rerun_repair_aligns_receipts_an_older_rekey_left_behind(homes):
    """An older build's ``--legacy-main rekey`` rewrote only ``sessions.session_key`` and
    ``profile_name``: the row is on ``agent:acme:`` while its origin still says ``default`` and its
    receipt still routes ``agent:main:``. Resume reads past that, but a reset or compression rereads
    the stored receipt and the row origin, so rerunning the command must align both."""
    sid, legacy_key, new_key = "old-repaired", "agent:main:local:dm:old-repaired", "agent:acme:local:dm:old-repaired"
    acme = _store(homes["acme"])
    try:
        _session(acme, sid, new_key, profile="acme", source="local", origin_json=_local_origin(sid))
        acme.state_meta.set(policy_key(sid), _receipt(sid, legacy_key, sid))
    finally:
        acme.close()
    assert [f["subject"] for f in _report()["findings"] if f["kind"] == "stale_receipt"] == [sid]

    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert _run(apply=True, legacy_main="rekey", json=True) == 0
    assert json.loads(buf.getvalue())["applied"]["totals"].get("receipts_rekeyed") == 1

    acme = _store(homes["acme"])
    try:
        receipt = json.loads(acme.state_meta.get(policy_key(sid)))
        assert (receipt["route"], receipt["entry"]["session_key"]) == (new_key, new_key)
        assert receipt["entry"]["origin"]["profile"] == "acme"
        row = session_row(acme, sid)
        assert (row["session_key"], json.loads(row["origin_json"])["profile"]) == (new_key, "acme")
    finally:
        acme.close()
    assert not any(f["kind"] == "stale_receipt" for f in _report()["findings"])


def test_legacy_main_rekey_rewrites_api_binding_receipt(homes):
    """API resume must see the same route in the row, binding receipt and routing index."""
    sid, legacy_key = "legacy-api", "agent:main:api_server:dm:legacy-api"
    new_key = "agent:acme:api_server:dm:legacy-api"
    origin = {"platform": "api_server", "chat_id": sid, "user_id": sid, "profile": "default"}
    entry = {"session_id": sid, "session_key": legacy_key, "origin": origin}
    receipt = {"session_id": sid, "route": legacy_key, "entry": entry}
    acme = _store(homes["acme"])
    try:
        _session(acme, sid, legacy_key, profile="default", source="api_server",
                 chat_id=sid, origin_json=json.dumps(origin))
        acme.state_meta.set(api_binding_key(sid), json.dumps(receipt))
        acme.routing.upsert_routing_entry(legacy_key, json.dumps(entry), routing_scope="")
    finally:
        acme.close()

    assert open_profile_repair(profile_scope(home=homes["acme"]), read_only=False).rekey_legacy_main_sessions(
        [sid], "acme") == 1
    acme = _store(homes["acme"])
    try:
        row = session_row(acme, sid)
        assert (row["session_key"], row["profile_name"]) == (new_key, "acme")
        saved = json.loads(acme.state_meta.get(api_binding_key(sid)))
        assert saved["route"] == new_key
        assert saved["entry"]["session_key"] == new_key
        assert saved["entry"]["origin"]["profile"] == "acme"
        routing = acme.routing.load_routing_entries(routing_scope="")
        assert set(routing) == {new_key}
        assert json.loads(routing[new_key])["session_key"] == new_key
    finally:
        acme.close()

    assert open_profile_repair(profile_scope(home=homes["acme"]), read_only=False).rekey_legacy_main_sessions(
        [sid], "acme") == 0
    acme = _store(homes["acme"])
    try:
        assert json.loads(acme.state_meta.get(api_binding_key(sid))) == saved
    finally:
        acme.close()


def test_legacy_main_rekey_for_named_main_profile_is_idempotent(tmp_path, monkeypatch):
    """A profile literally named ``main`` must be marked ``agent:main~:``, never ``agent:main~~:``."""
    from hermes_cli.profiles import create_profile

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot", lambda store: "snap")
    create_profile("main", no_alias=True, no_skills=True)

    cases = (("main-local-1", "agent:main:local:dm:main-local-1", "main-local-1"),
             ("20261022_143447_custom", "agent:main:local:dm:local-f4b94d70f2379fd8f8d877267f2198c6",
              "local-f4b94d70f2379fd8f8d877267f2198c6"))
    main_home = root / "profiles" / "main"
    db = _store(main_home)
    try:
        for sid, legacy_key, chat_id in cases:
            entry = _receipt(sid, legacy_key, chat_id)
            _session(db, sid, legacy_key, profile="default", source="local", chat_id=chat_id,
                     origin_json=_local_origin(chat_id))
            db.state_meta.set(policy_key(sid), entry)
            db.routing.upsert_routing_entry(legacy_key, json.dumps(json.loads(entry)["entry"]), routing_scope="")
    finally:
        db.close()

    for _ in range(2):
        assert _run(apply=True, legacy_main="rekey") == 0
        db = _store(main_home)
        try:
            for sid, legacy_key, _chat_id in cases:
                new_key = "agent:main~" + legacy_key[len("agent:main"):]
                row = session_row(db, sid)
                assert (row["session_key"], row["profile_name"]) == (new_key, "main")
                receipt = json.loads(db.state_meta.get(policy_key(sid)))
                assert receipt["route"] == new_key and receipt["entry"]["session_key"] == new_key
                assert receipt["entry"]["origin"]["profile"] == "main"
            assert set(db.routing.load_routing_entries(routing_scope="")) == {
                "agent:main~" + k[len("agent:main"):] for _, k, _ in cases}
        finally:
            db.close()
        root_db = _store(root)
        try:
            assert root_db.routing.load_routing_entries(routing_scope="") == {}
        finally:
            root_db.close()
    assert not any(f["kind"] == "legacy_main" for f in _report()["findings"])


def test_report_mode_does_not_relabel_named_profile_legacy_chats(homes, monkeypatch):
    """Named-profile ``agent:main:*`` sessions (local or platform) must not be relabelled to default.

    Before an explicit ``--legacy-main`` decision, a legacy ``agent:main:*`` session labelled with
    its owning named profile would also match ``mislabelled`` (key namespace ``default`` != profile).
    Default ``--apply`` (``--legacy-main report``) must leave ``profile_name`` intact in named
    profile stores while still relabelling genuinely mislabelled rows in the default store.
    """
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot", lambda store: "snap")
    root = _store(homes["default"])
    acme = _store(homes["acme"])
    try:
        _session(acme, "local-chat", "agent:main:local:dm:local-chat", profile="acme", source="local",
                 chat_id="local-chat", origin_json=_local_origin("local-chat", "acme"))
        _session(acme, "tg-chat", "agent:main:telegram:dm:203", profile="acme", source="telegram")
        _session(root, "root-mislabelled", ROOT_KEY, profile="acme", source="telegram")
    finally:
        root.close()
        acme.close()

    report = _report()
    acme_findings = [(f["kind"], f["subject"]) for f in report["findings"] if f["store"] == "acme"]
    assert ("legacy_main", "local-chat") in acme_findings
    assert ("legacy_main", "tg-chat") in acme_findings
    assert not [f for f in report["findings"] if f["kind"] == "mislabelled" and f["store"] == "acme"]
    assert any(f["kind"] == "mislabelled" and f["subject"] == "root-mislabelled" for f in report["findings"])

    assert _run(apply=True) == 0
    root = _store(homes["default"])
    acme = _store(homes["acme"])
    try:
        assert session_row(acme, "local-chat")["profile_name"] == "acme"
        assert session_row(acme, "tg-chat")["profile_name"] == "acme"
        assert session_row(root, "root-mislabelled")["profile_name"] == "default"
    finally:
        root.close()
        acme.close()

    assert _run(apply=True, legacy_main="rekey") == 0
    acme = _store(homes["acme"])
    try:
        assert session_row(acme, "local-chat")["session_key"] == "agent:acme:local:dm:local-chat"
        assert session_row(acme, "tg-chat")["session_key"] == "agent:acme:telegram:dm:203"
        assert session_row(acme, "local-chat")["profile_name"] == "acme"
        assert session_row(acme, "tg-chat")["profile_name"] == "acme"
    finally:
        acme.close()


def test_multiplex_keeps_unscoped_local_routes_in_named_profile_store(homes, monkeypatch):
    """Under multiplexing, ``scope=''`` local/API routes belong to the named profile's own store."""
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot", lambda store: "snap")
    (homes["default"] / "config.yaml").write_text("gateway:\n  multiplex_profiles: true\n", encoding="utf-8")
    gw_scope = str((homes["acme"] / "sessions").resolve())
    sid, legacy_key = "acme-local", "agent:main:local:dm:acme-local"
    entry = _receipt(sid, legacy_key, sid, "acme")
    entry_json = json.dumps(json.loads(entry)["entry"])

    acme = _store(homes["acme"])
    try:
        _session(acme, sid, legacy_key, profile="acme", source="local", chat_id=sid,
                 origin_json=_local_origin(sid, "acme"))
        acme.state_meta.set(policy_key(sid), entry)
        acme.routing.upsert_routing_entry(legacy_key, entry_json, routing_scope="")
        acme.routing.upsert_routing_entry(
            ACME_KEY, json.dumps({"session_key": ACME_KEY, "session_id": "ok-acme"}), routing_scope=gw_scope)
    finally:
        acme.close()

    report = _report()
    strays = [f["subject"] for f in report["findings"] if f["kind"] == "routing_stray"]
    assert strays == [f"{ACME_KEY} (scope {gw_scope!r})"]

    assert _run(apply=True, legacy_main="rekey") == 0
    root = _store(homes["default"])
    acme = _store(homes["acme"])
    try:
        assert set(acme.routing.load_routing_entries(routing_scope="")) == {"agent:acme:local:dm:acme-local"}
        assert acme.routing.load_routing_entries(routing_scope=gw_scope) == {}
        assert root.routing.load_routing_entries(routing_scope="") == {}
        assert set(root.routing.load_routing_entries(routing_scope=gw_scope)) == {ACME_KEY}
    finally:
        root.close()
        acme.close()


def test_legacy_main_move_takes_the_unscoped_local_route_with_the_session(homes, monkeypatch):
    """``--legacy-main move`` hands a leaked default chat back to the default store; its un-scoped
    local route is the session's own routing entry and must follow it, not stay behind in acme."""
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot", lambda store: "snap")
    sid, legacy_key = "leaked-local", "agent:main:local:dm:leaked-local"
    entry = _receipt(sid, legacy_key, sid)
    acme = _store(homes["acme"])
    try:
        _session(acme, sid, legacy_key, profile="default", source="local", origin_json=_local_origin(sid))
        acme.state_meta.set(policy_key(sid), entry)
        acme.routing.upsert_routing_entry(legacy_key, json.dumps(json.loads(entry)["entry"]), routing_scope="")
    finally:
        acme.close()

    assert _run(apply=True, legacy_main="move") == 0

    root, acme = _store(homes["default"]), _store(homes["acme"])
    try:
        assert session_row(acme, sid) is None and session_row(root, sid)["session_key"] == legacy_key
        assert acme.routing.load_routing_entries(routing_scope="") == {}
        assert json.loads(root.routing.load_routing_entries(routing_scope="")[legacy_key])["session_id"] == sid
    finally:
        root.close()
        acme.close()


def test_standalone_profile_is_an_island_for_rekey_and_routing(tmp_path, monkeypatch):
    """``gateway.standalone: true`` keeps a profile's own agent:main history and routing index intact.

    The host may multiplex every other profile. This one still runs its own gateway, so rekeying its
    legacy namespace would break that gateway, and moving its routing rows to the host index would
    strand it. A neighbouring non-standalone profile is still repaired normally.
    """
    from hermes_cli.profiles import create_profile

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    (root / "config.yaml").write_text("gateway:\n  multiplex_profiles: true\n", encoding="utf-8")
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot", lambda store: "snap")
    for name in ("whatsapp", "acme"):
        create_profile(name, no_alias=True, no_skills=True)
    wa_home, acme_home = root / "profiles" / "whatsapp", root / "profiles" / "acme"
    (wa_home / "config.yaml").write_text("gateway:\n  standalone: true\n", encoding="utf-8")

    def seed(home, sid, key, scope):
        db = _store(home)
        try:
            entry = _receipt(sid, key, key.rsplit(":", 1)[-1])
            _session(db, sid, key, profile="default", source="local",
                     origin_json=_local_origin(key.rsplit(":", 1)[-1]))
            db.state_meta.set(policy_key(sid), entry)
            db.routing.upsert_routing_entry(key, json.dumps(json.loads(entry)["entry"]), routing_scope=scope)
        finally:
            db.close()

    seed(wa_home, "wa-local", "agent:main:local:dm:wa-local", "")
    seed(acme_home, "acme-local", "agent:main:local:dm:acme-local", "")

    wa_before = _dump(wa_home / "state.db")
    report = _report()
    assert not [f for f in report["findings"] if f["store"] == "whatsapp"]
    assert any(f["kind"] == "legacy_main" and f["store"] == "acme" for f in report["findings"])

    assert _run(apply=True, legacy_main="rekey") == 0
    assert _dump(wa_home / "state.db") == wa_before
    acme = _store(acme_home)
    try:
        assert session_row(acme, "acme-local")["session_key"] == "agent:acme:local:dm:acme-local"
    finally:
        acme.close()
    assert _run(apply=True, legacy_main="rekey") == 0
    assert _dump(wa_home / "state.db") == wa_before


def test_move_into_a_store_that_already_holds_the_title(homes, monkeypatch):
    """Titles are unique per store only. A stranded row whose title an unrelated session of the
    target profile already holds used to raise on the unique-title index, fail every row of the
    batch, and leave the rows copied before it in both stores, on every run. The clash is the
    FIRST row of the batch and its title is at the length cap, so the suffix must still fit."""
    title = "G" * MAX_TITLE_LENGTH
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot", lambda store: "snap")
    root = _store(homes["default"])
    acme = _store(homes["acme"])
    try:
        _session(root, "s-a", "agent:acme:telegram:dm:210", profile="acme")
        _session(root, "s-b", "agent:acme:telegram:dm:211", profile="acme", messages=3)
        _session(acme, "w-1", ACME_KEY, profile="acme")
        clash, other = "s-a", "s-b"
        root.sessions.set_title(clash, title)
        root.sessions.set_title(other, "Weekend plans")
        acme.sessions.set_title("w-1", title)
    finally:
        root.close()
        acme.close()

    assert _run(apply=True) == 0

    root = _store(homes["default"])
    acme = _store(homes["acme"])
    try:
        assert session_row(root, "s-a") is None and session_row(root, "s-b") is None
        assert len(transcript_rows(acme, "s-a")) == 2 and len(transcript_rows(acme, "s-b")) == 3
        assert session_row(acme, other)["title"] == "Weekend plans"
        # the resident row keeps the name, so resolving it by title still finds it
        assert session_row(acme, "w-1")["title"] == title
        assert acme.sessions.resolve_by_title(title) == "w-1"
        moved = session_row(acme, clash)["title"]
        assert moved not in (None, title) and len(moved) <= MAX_TITLE_LENGTH
    finally:
        root.close()
        acme.close()
    assert not any(f["kind"] == "wrong_store" for f in _report()["findings"])


def test_a_failing_row_moves_alone_and_its_lineage_waits_with_it(homes, monkeypatch, capsys):
    """One row that cannot move is that row's failure: an unrelated row of the same batch still
    moves, the batch is not re-run per finding, and the failed row's lineage stays linked so the
    next run moves it whole. The failure is at import (the shape a unique-index clash takes)."""
    stage = "import"
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot", lambda store: "snap")
    root = _store(homes["default"])
    try:
        _session(root, "gp", "agent:acme:telegram:dm:220", profile="acme")
        _session(root, "par", "agent:acme:telegram:dm:220", profile="acme", parent="gp")
        _session(root, "kid", "agent:acme:telegram:dm:220", profile="acme", parent="par")
        _session(root, "lone", "agent:acme:telegram:dm:221", profile="acme")
    finally:
        root.close()

    method = "import_moved_session" if stage == "import" else "delete_moved_session"
    real = getattr(SQLiteProfileRepairAdmin, method)
    calls = []

    def flaky(self, arg, **kw):
        sid = arg["session"]["id"] if stage == "import" else arg
        calls.append(sid)
        if sid == "par":
            raise sqlite3.OperationalError("disk I/O error")
        return real(self, arg, **kw)

    monkeypatch.setattr(SQLiteProfileRepairAdmin, method, flaky)
    assert _run(apply=True) == 1
    out = capsys.readouterr().out
    assert "wrong_store par: OperationalError: disk I/O error" in out
    assert sorted(calls) == sorted(set(calls)), "the batch was re-run for a later finding"

    root = _store(homes["default"])
    acme = _store(homes["acme"])
    try:
        assert session_row(root, "lone") is None and session_row(acme, "lone") is not None
        if stage == "import":
            assert "wrong_store kid:" in out
            # the child never lands parentless; the grandparent stays for the parent that points at it
            assert session_row(acme, "kid") is None and session_row(acme, "par") is None
            assert session_row(root, "kid")["parent_session_id"] == "par"
            assert session_row(root, "par")["parent_session_id"] == "gp"
    finally:
        root.close()
        acme.close()

    monkeypatch.setattr(SQLiteProfileRepairAdmin, method, real)
    assert _run(apply=True) == 0
    root = _store(homes["default"])
    acme = _store(homes["acme"])
    try:
        assert all(session_row(root, sid) is None for sid in ("gp", "par", "kid", "lone"))
        assert session_row(acme, "par")["parent_session_id"] == "gp"
        assert session_row(acme, "kid")["parent_session_id"] == "par"
    finally:
        root.close()
        acme.close()
    assert not any(f["kind"] == "wrong_store" for f in _report()["findings"])


def _admit(path: Path, sid: str, status: str) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "INSERT INTO session_admissions(admission_id,request_id,principal_id,target_session_id,lineage_json,"
            "payload_json,payload_digest,intent,status,outcome,owner_epoch,generation) "
            "VALUES(?,?,'p','" + sid + "','[]','{}','d','queue',?,?,1,1)",
            (f"adm-{sid}-{status}", f"req-{sid}", status, "completed" if status == "terminal" else None))
        conn.commit()
    finally:
        conn.close()


@pytest.mark.parametrize("status", ["terminal", "queued"])
def test_a_ledgered_stray_is_reported_never_copied(homes, monkeypatch, status):
    """``session_admissions``/``worker_executions`` reference ``sessions(id) ON DELETE RESTRICT``.
    The move used to copy such a row into the target and then fail the source delete on the FK,
    leaving the conversation in BOTH stores on every run. A row with ledger history (settled or
    live) is report-only, together with the stray lineage linked to it; unrelated strays move."""
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot", lambda store: "snap")
    root = _store(homes["default"])
    try:
        _session(root, "led", "agent:acme:telegram:dm:230", profile="acme")
        _session(root, "led-kid", "agent:acme:telegram:dm:230", profile="acme", parent="led")
        _session(root, "free", "agent:acme:telegram:dm:231", profile="acme")
    finally:
        root.close()
    _admit(homes["default"] / "state.db", "led", status)

    findings = {f["subject"]: f for f in _report()["findings"] if f["kind"] == "wrong_store"}
    assert findings["led"]["action"] is None and "admission" in findings["led"]["reason"]
    assert findings["led-kid"]["action"] is None and "led" in findings["led-kid"]["reason"]
    assert findings["free"]["action"] == "move to the acme store"

    assert _run(apply=True) == 0
    assert _run(apply=True) == 0
    root = _store(homes["default"])
    acme = _store(homes["acme"])
    try:
        for sid in ("led", "led-kid"):
            assert session_row(root, sid) is not None and session_row(acme, sid) is None, sid
        assert session_row(root, "led-kid")["parent_session_id"] == "led"
        assert session_row(root, "free") is None and len(transcript_rows(acme, "free")) == 2
    finally:
        root.close()
        acme.close()


def test_ledger_rows_that_appear_after_the_scan_still_block_the_copy(homes, monkeypatch):
    """The fence is re-checked at export: a scan that predates the row's first admission must
    not copy it (the source delete would then fail and strand a duplicate)."""
    from hermes_cli.sessions_repair_profiles import scan_stores
    root = _store(homes["default"])
    try:
        _session(root, "late", "agent:acme:telegram:dm:240", profile="acme")
    finally:
        root.close()
    plan, session = scan_stores(read_only=False)
    try:
        _admit(homes["default"] / "state.db", "late", "terminal")
        result = plan.apply(session, snapshot=lambda store: "snap")
    finally:
        session.close()
    assert [f["subject"] for f in result["failures"]] == ["late"]
    assert "admission/worker history" in result["failures"][0]["error"]
    root = _store(homes["default"])
    acme = _store(homes["acme"])
    try:
        assert session_row(root, "late") is not None and session_row(acme, "late") is None
    finally:
        root.close()
        acme.close()


@pytest.mark.parametrize("migrated", ["default", "acme"])
def test_a_stray_whose_owner_uses_the_other_store_is_reported_never_copied(homes, monkeypatch, capsys, migrated):
    """One profile on sqlite-v2, the other on the current store: a chat cannot be copied between them, and the report
    says so before anything is applied. What does not copy a chat is still repaired."""
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot", lambda store: "snap")
    (homes[migrated] / "config.yaml").write_text("persistence:\n  provider: sqlite-v2\n", encoding="utf-8")
    root, acme = _store(homes["default"]), _store(homes["acme"])
    try:
        _session(root, "stray", ACME_KEY, profile="default")
        acme.routing.upsert_routing_entry(ROOT_KEY, json.dumps({"session_id": "r"}), routing_scope="gw")
    finally:
        root.close()
        acme.close()

    [finding] = [f for f in _report()["findings"] if f["subject"] == "stray"]
    assert finding["kind"] == "wrong_store" and finding["action"] is None
    assert "sqlite-v2" in finding["reason"] and "migrate-store" in finding["reason"]
    assert _run(apply=True) == 0
    root, acme = _store(homes["default"]), _store(homes["acme"])
    try:
        assert len(transcript_rows(root, "stray")) == 2 and session_row(acme, "stray") is None
    finally:
        root.close()
        acme.close()
    assert [f["subject"] for f in _report()["findings"]] == ["stray"]


@pytest.mark.parametrize("migrated", ["default", "acme"])
def test_legacy_main_move_keeps_unscoped_route_when_providers_differ(homes, monkeypatch, migrated):
    """When ``--legacy-main move`` leaves a chat in place because the two profiles use different
    storage providers, its unscoped local route must stay beside that chat instead of moving alone."""
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot", lambda store: "snap")
    (homes[migrated] / "config.yaml").write_text("persistence:\n  provider: sqlite-v2\n", encoding="utf-8")
    legacy_key = "agent:main:local:dm:900"
    root, acme = _store(homes["default"]), _store(homes["acme"])
    try:
        _session(acme, "legacy-local", legacy_key, profile="default", source="local")
        acme.routing.upsert_routing_entry(
            legacy_key, json.dumps({"session_key": legacy_key, "session_id": "legacy-local"}), routing_scope="")
    finally:
        root.close()
        acme.close()

    assert _run(apply=True, legacy_main="move") == 0

    root, acme = _store(homes["default"]), _store(homes["acme"])
    try:
        assert session_row(acme, "legacy-local") is not None and session_row(root, "legacy-local") is None
        assert set(acme.routing.load_routing_entries(routing_scope="")) == {legacy_key}
        assert root.routing.load_routing_entries(routing_scope="") == {}
    finally:
        root.close()
        acme.close()
