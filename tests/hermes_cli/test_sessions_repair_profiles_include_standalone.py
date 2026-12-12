"""``--include-standalone``: non-interactive rekey for a standalone profile's own rows.

Operators of profiles whose `agent:main:` rows are definitionally their own history (the
profile runs its own gateway and never shared the default bot) should not have to answer a
prompt per row. With `--legacy-main rekey --include-standalone`, those rows rekey in bulk —
but only when the store's own routing index routes the row, which is what makes it the
profile's own history rather than a stray. Without the flag, nothing changes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from persistence_assembly import profile_scope
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.hermes_cli.test_sessions_repair_profiles import _dump, _local_origin, _run, _store


def _report_with(**kw) -> dict:
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert _run(json=True, **kw) == 0
    return json.loads(buf.getvalue())


def _seed_island(home: Path, sid: str, key: str, scope: str, *, route: bool = True) -> None:
    db = _store(home)
    try:
        entry = json.dumps({
            "session_id": sid, "route": key,
            "entry": {"session_id": sid, "session_key": key,
                      "origin": json.loads(_local_origin(key.rsplit(":", 1)[-1]))},
            "policy": {"source": "local"},
        })
        seed_session(db, sid, "local", session_key=key, chat_id=key.rsplit(":", 1)[-1],
                     chat_type="dm", profile_name="default", system_prompt="sys",
                     origin_json=_local_origin(key.rsplit(":", 1)[-1]))
        seed_messages(db, sid, {"role": "user", "content": f"first message of {sid}"})
        if route:
            db.routing.upsert_routing_entry(key, json.dumps(json.loads(entry)["entry"]), routing_scope=scope)
    finally:
        db.close()


@pytest.fixture
def island(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot", lambda store: "snap")
    from hermes_cli.profiles import create_profile
    create_profile("wa", no_alias=True, no_skills=True)
    wa_home = root / "profiles" / "wa"
    (wa_home / "config.yaml").write_text("gateway:\n  standalone: true\n", encoding="utf-8")
    _seed_island(wa_home, "wa-routed", "agent:main:local:dm:wa-routed", "", route=True)
    _seed_island(wa_home, "wa-unrouted", "agent:main:local:dm:wa-unrouted", "", route=False)
    return {"root": root, "wa": wa_home}


def test_rekey_include_standalone_rekeys_routed_rows_and_skips_unrouted(island, monkeypatch, capsys):
    """The bulk path: routed rows rekey, unrouted rows stay report-only."""
    monkeypatch.setattr(
        "hermes_cli.sessions_cmd_repair_profiles.resolve_ask_decisions", lambda *a, **k: None)
    report = _report_with(legacy_main="rekey", include_standalone=True)
    wa_rows = {f["subject"]: f for f in report["findings"]
               if f["kind"] == "legacy_main" and f["store"] == "wa"}
    assert set(wa_rows) == {"wa-routed", "wa-unrouted"}
    assert wa_rows["wa-routed"]["action"] == "rekey to agent:wa:"
    assert "action" not in wa_rows["wa-unrouted"] or not wa_rows["wa-unrouted"]["action"]

    assert _run(apply=True, yes=True, legacy_main="rekey", include_standalone=True) == 0
    db = _store(island["wa"])
    try:
        assert session_row(db, "wa-routed")["session_key"] == "agent:wa:local:dm:wa-routed"
        assert session_row(db, "wa-unrouted")["session_key"] == "agent:main:local:dm:wa-unrouted"
    finally:
        db.close()
    # Idempotent: the rekeyed row is gone from the findings; the unrouted one still reports.
    follow = _report_with(legacy_main="rekey", include_standalone=True)
    wa_after = {f["subject"] for f in follow["findings"]
                if f["kind"] == "legacy_main" and f["store"] == "wa"}
    assert wa_after == {"wa-unrouted"}


def test_without_flag_nothing_changes(island, monkeypatch):
    """Default behavior holds: rekey without the flag leaves the island untouched."""
    monkeypatch.setattr(
        "hermes_cli.sessions_cmd_repair_profiles.resolve_ask_decisions", lambda *a, **k: None)
    before = _dump(island["wa"] / "state.db")
    report = _report_with(legacy_main="rekey")
    assert not [f for f in report["findings"] if f["store"] == "wa"]
    assert _run(apply=True, yes=True, legacy_main="rekey") == 0
    assert _dump(island["wa"] / "state.db") == before






def _repair(home: Path):
    """The repair admin handle for the store at home (repair verbs live here, not on Persistence)."""
    from persistence_assembly import open_profile_repair
    return open_profile_repair(profile_scope(home=home), read_only=True)


def _seed_routed_only(home: Path, sid: str, legacy_route: str, *, live_key: str) -> None:
    """The migrated-store state: the session row is ALREADY on the profile's namespace; only the
    gateway's routing index still names the legacy route, with entry_json pointing at the session."""
    db = _store(home)
    try:
        seed_session(db, sid, "local", session_key=live_key, chat_id=live_key.rsplit(":", 1)[-1],
                     chat_type="dm", profile_name="wa", system_prompt="sys",
                     origin_json=_local_origin(live_key.rsplit(":", 1)[-1]))
        seed_messages(db, sid, {"role": "user", "content": f"first message of {sid}"})
        db.routing.upsert_routing_entry(legacy_route, json.dumps({
            "session_id": sid, "session_key": legacy_route,
            "origin": json.loads(_local_origin(legacy_route.rsplit(":", 1)[-1])),
        }), routing_scope="")
    finally:
        db.close()


@pytest.fixture
def migrated(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot", lambda store: "snap")
    from hermes_cli.profiles import create_profile
    create_profile("wa", no_alias=True, no_skills=True)
    wa_home = root / "profiles" / "wa"
    (wa_home / "config.yaml").write_text("gateway:\n  standalone: true\n", encoding="utf-8")
    _seed_routed_only(wa_home, "wa-live", "agent:main:local:dm:99", live_key="agent:wa:local:dm:99")
    return {"root": root, "wa": wa_home}


def test_routing_only_rekey_rewrites_route_keeps_session(migrated):
    """The migrated-store case: rekey --include-standalone renames the routing row in place; the
    session row (already correct) is untouched; a re-run finds nothing."""
    report = _report_with(legacy_main="rekey", include_standalone=True)
    rows = [f for f in report["findings"] if f["kind"] == "routing_legacy_main"]
    assert rows and rows[0]["action"] == "rekey route to agent:wa:"
    assert _run(apply=True, yes=True, legacy_main="rekey", include_standalone=True) == 0
    db = _store(migrated["wa"])
    try:
        assert session_row(db, "wa-live")["session_key"] == "agent:wa:local:dm:99"
    finally:
        db.close()
    # The legacy route is gone from the index, renamed in place:
    import sqlite3
    conn = sqlite3.connect(migrated["wa"] / "state.db")
    try:
        keys = [r[0] for r in conn.execute("SELECT session_key FROM gateway_routing").fetchall()]
    finally:
        conn.close()
    assert "agent:main:local:dm:99" not in keys
    assert "agent:wa:local:dm:99" in keys
    follow = _report_with(legacy_main="rekey", include_standalone=True)
    assert not [f for f in follow["findings"] if f["store"] == "wa"], follow["findings"]


def test_rekey_legacy_main_routing_rows_is_idempotent(tmp_path, monkeypatch):
    """Calling the routing-rekey verb twice is a no-op the second time: it filters to agent:main:
    keys, so already-renamed routes drop out of `wanted`."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    from hermes_cli.profiles import create_profile
    create_profile("wa", no_alias=True, no_skills=True)
    wa_home = root / "profiles" / "wa"
    from persistence_assembly import open_profile_repair
    repair = open_profile_repair(profile_scope(home=wa_home), read_only=False)
    import time as _time
    repair.insert_gateway_routing_rows_if_absent(
        [("", "agent:main:local:dm:55", json.dumps({"session_id": "s1"}), _time.time())])
    assert repair.rekey_legacy_main_routing_rows(["agent:main:local:dm:55"], "wa") == 1
    assert repair.rekey_legacy_main_routing_rows(["agent:main:local:dm:55"], "wa") == 0
    import sqlite3
    conn = sqlite3.connect(wa_home / "state.db")
    try:
        keys = [r[0] for r in conn.execute("SELECT session_key FROM gateway_routing").fetchall()]
    finally:
        conn.close()
    assert keys == ["agent:wa:local:dm:55"]


def test_routing_only_report_alone_changes_nothing(migrated):
    """Without the flag the island stays silent (contract) and byte-identical; ask names the row
    without acting."""
    before = _dump(migrated["wa"] / "state.db")
    report = _report_with(legacy_main="rekey")
    assert not [f for f in report["findings"] if f["store"] == "wa"]
    assert _run(apply=True, yes=True, legacy_main="rekey") == 0
    assert _dump(migrated["wa"] / "state.db") == before
    report = _report_with(legacy_main="ask")
    rows = [f for f in report["findings"] if f["kind"] == "routing_legacy_main"]
    assert rows and not rows[0].get("action"), rows
    assert "awaiting operator decision" in rows[0]["reason"]


def test_routing_only_ask_offers_the_row(migrated, monkeypatch):
    """ask covers the routing-only rows too: prompted, answered r, route rekeyed; the prompt
    shows the pointed session's first user message (the brief follows the entry_json target)."""
    asked: list[str] = []

    def fake_input(question: str = "") -> str:
        asked.append(question)
        return "r"

    monkeypatch.setattr("builtins.input", fake_input)
    out = _captured()
    with out:
        assert _run(apply=True, yes=True, legacy_main="ask") == 0
    assert asked and "first message of wa-live" in asked[0], asked
    import sqlite3
    conn = sqlite3.connect(migrated["wa"] / "state.db")
    try:
        keys = [r[0] for r in conn.execute("SELECT session_key FROM gateway_routing").fetchall()]
    finally:
        conn.close()
    assert "agent:wa:local:dm:99" in keys


def _captured():
    import contextlib
    import io

    class _Ctx:
        def __enter__(self):
            self.out, self.err = io.StringIO(), io.StringIO()
            self._o = contextlib.redirect_stdout(self.out)
            self._e = contextlib.redirect_stderr(self.err)
            self._o.__enter__(); self._e.__enter__()
            return self

        def __exit__(self, *a):
            self._e.__exit__(*a); self._o.__exit__(*a)
            return False

    return _Ctx()




def test_routing_evidence_via_entry_json_session_id(tmp_path, monkeypatch):
    """The route key and the session key disagree (a prior partial rekey): entry_json.session_id
    is still evidence, and the rekey renames the routing row to the profile namespace."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot", lambda store: "snap")
    from hermes_cli.profiles import create_profile
    create_profile("wa", no_alias=True, no_skills=True)
    wa_home = root / "profiles" / "wa"
    (wa_home / "config.yaml").write_text("gateway:\n  standalone: true\n", encoding="utf-8")
    db = _store(wa_home)
    try:
        seed_session(db, "wa-x", "local", session_key="agent:wa:local:dm:77",
                     chat_id="77", chat_type="dm", profile_name="wa", system_prompt="sys",
                     origin_json=_local_origin("77"))
        # Route key names the LEGACY chat id 55, but its entry points at the wa-keyed session.
        db.routing.upsert_routing_entry("agent:main:local:dm:55", json.dumps({
            "session_id": "wa-x", "session_key": "agent:main:local:dm:55",
            "origin": json.loads(_local_origin("55")),
        }), routing_scope="")
    finally:
        db.close()
    report = _report_with(legacy_main="rekey", include_standalone=True)
    rows = [f for f in report["findings"] if f["kind"] == "routing_legacy_main"]
    assert rows and rows[0]["action"] == "rekey route to agent:wa:", report["findings"]
    assert _run(apply=True, yes=True, legacy_main="rekey", include_standalone=True) == 0
    import sqlite3
    conn = sqlite3.connect(wa_home / "state.db")
    try:
        keys = [r[0] for r in conn.execute("SELECT session_key FROM gateway_routing").fetchall()]
    finally:
        conn.close()
    assert "agent:wa:local:dm:55" in keys and "agent:main:local:dm:55" not in keys


def test_session_rekey_carries_entry_json_routes_in_one_apply(tmp_path, monkeypatch):
    """The route key differs from the session's own key but its entry points at it: one --apply
    rekeys the session AND the route to the profile namespace; the follow-up report is clean."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot", lambda store: "snap")
    from hermes_cli.profiles import create_profile
    create_profile("wa", no_alias=True, no_skills=True)
    wa_home = root / "profiles" / "wa"
    (wa_home / "config.yaml").write_text("gateway:\n  standalone: true\n", encoding="utf-8")
    db = _store(wa_home)
    try:
        seed_session(db, "wa-main", "local", session_key="agent:main:local:dm:88",
                     chat_id="88", chat_type="dm", profile_name="default", system_prompt="sys",
                     origin_json=_local_origin("88"))
        seed_messages(db, "wa-main", {"role": "user", "content": "first message of wa-main"})
        # A SECOND route whose key differs from the session key but whose entry names the session.
        db.routing.upsert_routing_entry("agent:main:local:dm:55", json.dumps({
            "session_id": "wa-main", "session_key": "agent:main:local:dm:55",
            "origin": json.loads(_local_origin("55")),
        }), routing_scope="")
    finally:
        db.close()
    report = _report_with(legacy_main="rekey", include_standalone=True)
    rows = [f for f in report["findings"] if f["kind"] == "legacy_main" and f["store"] == "wa"]
    assert rows and rows[0].get("action"), report["findings"]
    assert _run(apply=True, yes=True, legacy_main="rekey", include_standalone=True) == 0
    import sqlite3
    conn = sqlite3.connect(wa_home / "state.db")
    try:
        skeys = [r[0] for r in conn.execute("SELECT session_key FROM sessions").fetchall()]
        rkeys = [r[0] for r in conn.execute("SELECT session_key FROM gateway_routing").fetchall()]
    finally:
        conn.close()
    assert "agent:wa:local:dm:88" in skeys and "agent:main:local:dm:88" not in skeys
    assert "agent:wa:local:dm:55" in rkeys and "agent:main:local:dm:55" not in rkeys
    follow = _report_with(legacy_main="rekey", include_standalone=True)
    assert not [f for f in follow["findings"] if f["store"] == "wa"], follow["findings"]


def test_routing_row_pointing_at_missing_session_is_report_only(tmp_path, monkeypatch):
    """A legacy route whose entry names a session this store does not hold: reported, never
    offered to ask, never rekeyed by --include-standalone, store byte-identical."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot", lambda store: "snap")
    from hermes_cli.profiles import create_profile
    create_profile("wa", no_alias=True, no_skills=True)
    wa_home = root / "profiles" / "wa"
    (wa_home / "config.yaml").write_text("gateway:\n  standalone: true\n", encoding="utf-8")
    db = _store(wa_home)
    try:
        # ONLY the routing row: its entry names a session the store never held.
        db.routing.upsert_routing_entry("agent:main:local:dm:55", json.dumps({
            "session_id": "ghost", "session_key": "agent:main:local:dm:55",
            "origin": json.loads(_local_origin("55")),
        }), routing_scope="")
    finally:
        db.close()
    before = _dump(wa_home / "state.db")
    for kw in ({"legacy_main": "rekey", "include_standalone": True}, {"legacy_main": "ask"}):
        report = _report_with(**kw)
        rows = [f for f in report["findings"] if f["kind"] == "routing_legacy_main"]
        assert rows and not rows[0].get("action"), report["findings"]
        assert "absent from this store" in rows[0]["reason"]
    monkeypatch.setattr("builtins.input",
                        lambda _q: (_ for _ in ()).throw(AssertionError("prompted!")))
    with _captured():
        assert _run(apply=True, yes=True, legacy_main="ask") == 0
        assert _run(apply=True, yes=True, legacy_main="rekey", include_standalone=True) == 0
    assert _dump(wa_home / "state.db") == before


def test_flag_with_ask_warns_and_still_prompts(island, monkeypatch):
    """--include-standalone with ask warns but ask still opens the island."""
    import io
    import contextlib
    asked: list[str] = []
    monkeypatch.setattr("builtins.input", lambda q: (asked.append(q), "k")[1])
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        assert _run(apply=True, yes=True, legacy_main="ask", include_standalone=True) == 0
    assert "only matters with --legacy-main rekey" in err.getvalue()
    assert asked, "ask must still prompt"



def test_briefs_show_the_first_user_message(tmp_path, monkeypatch):
    """legacy_main_session_briefs returns the FIRST user message, not the latest."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    from hermes_cli.profiles import create_profile
    create_profile("wa", no_alias=True, no_skills=True)
    wa_home = root / "profiles" / "wa"
    db = _store(wa_home)
    try:
        seed_session(db, "wa-3", "local", session_key="agent:main:local:dm:31",
                     chat_id="31", chat_type="dm", profile_name="default", system_prompt="sys",
                     origin_json=_local_origin("31"))
        for i in range(3):
            seed_messages(db, "wa-3", {"role": "user" if i % 2 == 0 else "assistant",
                                       "content": f"user message {i}" if i % 2 == 0 else f"answer {i}"})
        briefs = _repair(wa_home).legacy_main_session_briefs(["wa-3"])
    finally:
        db.close()
    assert briefs["wa-3"]["first_user_message"] == "user message 0"


def test_briefs_bound_to_one_row_per_session(tmp_path, monkeypatch):
    """A session with many user rows yields exactly one brief entry with the first message."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    from hermes_cli.profiles import create_profile
    create_profile("wa", no_alias=True, no_skills=True)
    wa_home = root / "profiles" / "wa"
    db = _store(wa_home)
    try:
        seed_session(db, "wa-n", "local", session_key="agent:main:local:dm:41",
                     chat_id="41", chat_type="dm", profile_name="default", system_prompt="sys",
                     origin_json=_local_origin("41"))
        for i in range(6):
            seed_messages(db, "wa-n", {"role": "user", "content": f"message {i}"})
        briefs = _repair(wa_home).legacy_main_session_briefs(["wa-n"])
    finally:
        db.close()
    assert list(briefs) == ["wa-n"]
    assert briefs["wa-n"]["first_user_message"] == "message 0"

def test_flag_is_ignored_with_other_modes(island, monkeypatch, capsys):
    """--include-standalone without rekey warns and does nothing to the island."""
    import io
    import contextlib
    monkeypatch.setattr(
        "hermes_cli.sessions_cmd_repair_profiles.resolve_ask_decisions", lambda *a, **k: None)
    before = _dump(island["wa"] / "state.db")
    err = io.StringIO()
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        assert _run(legacy_main="report", include_standalone=True) == 0
    assert "only matters with --legacy-main rekey" in err.getvalue()
    assert _run(apply=True, yes=True, legacy_main="move", include_standalone=True) == 0
    assert _dump(island["wa"] / "state.db") == before
