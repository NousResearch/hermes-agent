"""Regression tests for the SQLite profile identity repository's ``rekey_profile`` on `hermes profile rename`.

When a profile is renamed, the directory move carries the row data, but the profile name is also
baked into session keys (``agent:<name>:*``), ``sessions.profile_name``, ``gateway_heartbeats.profile``,
``delivery_obligations`` and the ``gateway_routing`` index. Left stale, an inbound event on a chat keyed
to the old name resolves to a profile that no longer exists and floods errors.log. See the profile-rename
identity-migration fix.
"""
import json
import time

import pytest

from persistence.sqlite.conversation._store.local import API_BINDING_PREFIX, POLICY_PREFIX
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.gateway._delivery_ledger import _ensure_obligations_table


def _session_receipt(name, sid, platform, **extra):
    """A session receipt minted by profile *name* for *sid* on *platform*: its route and entry key
    sit in the ``agent:<name>:`` namespace, its origin names the profile."""
    route = f"agent:{name}:{platform}:dm:{sid}"
    entry_sid = extra["lineage"][-1] if "lineage" in extra else sid
    return {"profile_id": f"/homes/{name}", "session_id": sid, "route": route, **extra,
            "entry": {"session_id": entry_sid, "session_key": route,
                      "origin": {"platform": platform, "chat_id": sid, "profile": name}}}


@pytest.fixture
def store(backend, scope_a):
    return backend.open(scope_a)


@pytest.fixture
def db(store):
    """The store's StoreHolder, shared with its repositories."""
    return store.holder()


def _rekey(store, old_name, new_name):
    """The rekey's per-facet counts as a dict (one key per facet the store has)."""
    return store.profile_identity.rekey_profile(old_name, new_name).as_dict()


def _create_legacy_v2_topic_tables(db):
    """Create the supported pre-profile-name topic schema without migrating it."""
    db._write_sql("""
        CREATE TABLE telegram_dm_topic_mode (
            chat_id TEXT PRIMARY KEY, user_id TEXT NOT NULL,
            enabled INTEGER NOT NULL DEFAULT 1,
            activated_at REAL NOT NULL, updated_at REAL NOT NULL,
            has_topics_enabled INTEGER, allows_users_to_create_topics INTEGER,
            capability_checked_at REAL, intro_message_id TEXT, pinned_message_id TEXT
        )
    """)
    db._write_sql("""
        CREATE TABLE telegram_dm_topic_bindings (
            chat_id TEXT NOT NULL, thread_id TEXT NOT NULL, user_id TEXT NOT NULL,
            session_key TEXT NOT NULL,
            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            managed_mode TEXT NOT NULL DEFAULT 'auto',
            linked_at REAL NOT NULL, updated_at REAL NOT NULL,
            PRIMARY KEY (chat_id, thread_id)
        )
    """)


def _create_legacy_ledger_without_adapter_profile(db):
    """The delivery_obligations shape before ``adapter_profile`` was added (ledger never reopened)."""
    db._write_sql("""
        CREATE TABLE delivery_obligations (
            obligation_id TEXT PRIMARY KEY, session_key TEXT NOT NULL,
            platform TEXT NOT NULL, chat_id TEXT NOT NULL, thread_id TEXT, content TEXT NOT NULL,
            state TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL, updated_at REAL NOT NULL,
            owner_pid INTEGER, owner_started_at INTEGER, last_error TEXT
        )
    """)
    for oid, key in (("ob_gone", "agent:gone:feishu:dm:chatA"), ("ob_keep", "agent:keepme:feishu:dm:chatB")):
        db._write_sql(
            "INSERT INTO delivery_obligations (obligation_id, session_key, platform, chat_id, "
            "content, state, created_at, updated_at) VALUES (?, ?, 'feishu', 'c', 'hi', 'pending', 1, 1)",
            (oid, key))


class TestRekeyProfileState:
    def test_rekeys_session_key_namespace_and_profile_columns(self, db, store):
        # A session owned by the old profile, keyed in its namespace.
        create_session(
            db, "sess_old", "feishu", session_key="agent:oldname:feishu:dm:chatA",
            profile_name="oldname", chat_id="chatA", chat_type="dm",
        )
        # An unrelated profile's session must be left untouched.
        create_session(
            db, "sess_other", "feishu", session_key="agent:keepme:feishu:dm:chatB",
            profile_name="keepme", chat_id="chatB", chat_type="dm",
        )

        counts = _rekey(store, "oldname", "newname")

        assert counts["sessions_session_key"] == 1
        assert counts["sessions_profile_name"] == 1
        # Renamed row now lives under the new namespace + owner.
        row = db._read_one(
            "SELECT session_key, profile_name FROM sessions WHERE id = ?", ("sess_old",))
        assert row["session_key"] == "agent:newname:feishu:dm:chatA"
        assert row["profile_name"] == "newname"
        # Bystander untouched.
        other = db._read_one(
            "SELECT session_key, profile_name FROM sessions WHERE id = ?", ("sess_other",))
        assert other["session_key"] == "agent:keepme:feishu:dm:chatB"
        assert other["profile_name"] == "keepme"

    def test_rekeys_routing_index_key_and_embedded_profile(self, db, store):
        entry = {
            "session_key": "agent:oldname:feishu:dm:chatA",
            "session_id": "sess_old",
            "origin": {"platform": "feishu", "chat_id": "chatA", "profile": "oldname"},
        }
        store.routing.upsert_routing_entry(
            "agent:oldname:feishu:dm:chatA", json.dumps(entry), routing_scope="/root/sessions")

        counts = _rekey(store, "oldname", "newname")
        assert counts["gateway_routing"] == 1

        rows = store.routing.load_routing_entries(routing_scope="/root/sessions")
        assert "agent:oldname:feishu:dm:chatA" not in rows
        assert "agent:newname:feishu:dm:chatA" in rows
        payload = json.loads(rows["agent:newname:feishu:dm:chatA"])
        assert payload["session_key"] == "agent:newname:feishu:dm:chatA"
        assert payload["origin"]["profile"] == "newname"

    def test_rekeys_heartbeats_and_delivery_obligations(self, db, store, tmp_path):
        store.maintenance.register_backend_heartbeat(
            backend_id="be1", pid=123, started_at=time.time(),
            profile="oldname", host="h")
        # delivery_obligations is created lazily by the delivery-obligation verbs against the same state.db.
        now = time.time()

        def write(conn):
            _ensure_obligations_table(conn)
            conn.execute(
                "INSERT INTO delivery_obligations (obligation_id, session_key, platform, chat_id, "
                "content, state, created_at, updated_at, adapter_profile) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("ob1", "agent:oldname:feishu:dm:chatA", "feishu", "chatA",
                 "hi", "pending", now, now, "oldname"),
            )
        db._execute_write(write)

        counts = _rekey(store, "oldname", "newname")

        assert counts["gateway_heartbeats_profile"] == 1
        assert counts["delivery_obligations_adapter_profile"] == 1
        assert counts["delivery_obligations_session_key"] == 1
        hb = db._read_one("SELECT profile FROM gateway_heartbeats WHERE backend_id = ?", ("be1",))
        assert hb["profile"] == "newname"
        ob = db._read_one(
            "SELECT session_key, adapter_profile FROM delivery_obligations WHERE obligation_id = ?",
            ("ob1",))
        assert ob["session_key"] == "agent:newname:feishu:dm:chatA"
        assert ob["adapter_profile"] == "newname"

    def test_underscore_in_profile_name_is_not_a_like_wildcard(self, db, store):
        create_session(
            db, "literal", "telegram", session_key="agent:foo_bar:telegram:dm:a",
            profile_name="foo_bar", chat_id="a", chat_type="dm")
        create_session(
            db, "bystander", "telegram", session_key="agent:fooXbar:telegram:dm:b",
            profile_name="fooXbar", chat_id="b", chat_type="dm")
        _rekey(store, "foo_bar", "renamed")
        assert db._read_one(
            "SELECT session_key FROM sessions WHERE id = ?", ("literal",)
        )["session_key"] == "agent:renamed:telegram:dm:a"
        assert db._read_one(
            "SELECT session_key FROM sessions WHERE id = ?", ("bystander",)
        )["session_key"] == "agent:fooXbar:telegram:dm:b"

    def test_rekeys_origin_json_and_telegram_topic_state(self, db, store):
        create_session(
            db, "sess_old", "telegram", session_key="agent:oldname:telegram:dm:chatA",
            profile_name="oldname", chat_id="chatA", chat_type="dm")
        db._write_sql(
            "UPDATE sessions SET origin_json = ? WHERE id = ?",
            (json.dumps({"platform": "telegram", "profile": "oldname"}), "sess_old"))
        store.routing.enable_topic_mode(
            chat_id="chatA", user_id="userA", profile_name="oldname")
        store.routing.bind_topic(
            chat_id="chatA", thread_id="threadA", user_id="userA",
            session_key="agent:oldname:telegram:dm:chatA", session_id="sess_old",
            profile_name="oldname")
        counts = _rekey(store, "oldname", "newname")
        row = db._read_one("SELECT origin_json FROM sessions WHERE id = ?", ("sess_old",))
        assert json.loads(row["origin_json"])["profile"] == "newname"
        assert counts["sessions_origin_json"] == 1
        binding = db._read_one(
            "SELECT profile_name, session_key FROM telegram_dm_topic_bindings "
            "WHERE chat_id = ? AND thread_id = ?", ("chatA", "threadA"))
        assert binding["profile_name"] == "newname"
        assert binding["session_key"] == "agent:newname:telegram:dm:chatA"

    def test_rekeys_legacy_v2_topic_binding_by_session_key(self, db, store):
        """Legacy v2 tables have no profile_name, but bindings retain profile namespaces."""
        create_session(
            db, "sess_old", "telegram", session_key="agent:oldname:telegram:dm:chatA",
            profile_name="oldname", chat_id="chatA", chat_type="dm")
        create_session(
            db, "sess_keep", "telegram", session_key="agent:keepme:telegram:dm:chatB",
            profile_name="keepme", chat_id="chatB", chat_type="dm")
        _create_legacy_v2_topic_tables(db)
        db._write_sql(
            "INSERT INTO telegram_dm_topic_mode "
            "(chat_id, user_id, enabled, activated_at, updated_at) VALUES (?, ?, 1, 1, 1)",
            ("chatA", "userA"))
        db._write_sql(
            "INSERT INTO telegram_dm_topic_bindings "
            "(chat_id, thread_id, user_id, session_key, session_id, linked_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, 1, 1)",
            ("chatA", "threadA", "userA", "agent:oldname:telegram:dm:chatA", "sess_old"))
        db._write_sql(
            "INSERT INTO telegram_dm_topic_bindings "
            "(chat_id, thread_id, user_id, session_key, session_id, linked_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, 1, 1)",
            ("chatB", "threadB", "userB", "agent:keepme:telegram:dm:chatB", "sess_keep"))

        counts = _rekey(store, "oldname", "newname")

        assert counts["telegram_dm_topic_bindings_session_key"] == 1
        assert db._read_one(
            "SELECT session_key FROM telegram_dm_topic_bindings WHERE chat_id = ?", ("chatA",)
        )["session_key"] == "agent:newname:telegram:dm:chatA"
        assert db._read_one(
            "SELECT session_key FROM telegram_dm_topic_bindings WHERE chat_id = ?", ("chatB",)
        )["session_key"] == "agent:keepme:telegram:dm:chatB"

    def test_rekeys_api_binding_receipts(self, db, store):
        """The renamed profile's API receipts move to the new name; others and every id stay."""
        bound = _session_receipt("oldname", "sess_api", "api_server")
        # Its name starts with the renamed one: only the whole ``agent:<name>:`` namespace may match.
        bystander = _session_receipt("oldname2", "sess_keep", "api_server")
        db.set_meta(API_BINDING_PREFIX + "sess_api", json.dumps(bound))
        db.set_meta(API_BINDING_PREFIX + "sess_keep", json.dumps(bystander))

        counts = _rekey(store, "oldname", "newname")

        saved = json.loads(db.get_meta(API_BINDING_PREFIX + "sess_api"))
        assert saved["route"] == saved["entry"]["session_key"] == "agent:newname:api_server:dm:sess_api"
        assert saved["entry"]["origin"]["profile"] == "newname"
        # The id and the minting home are the store's, not the name's: both stay as stored.
        assert saved["session_id"] == saved["entry"]["session_id"] == "sess_api"
        assert saved["profile_id"] == "/homes/oldname"
        assert json.loads(db.get_meta(API_BINDING_PREFIX + "sess_keep")) == bystander
        assert counts.get("api_binding_receipts") == 1

    def test_leaves_unparseable_receipt_rows_alone(self, db, store):
        """Control: a receipt the store cannot parse is skipped, not rewritten into garbage. The key
        carries the real prefix, so the rekey scan does read it."""
        db.set_meta(API_BINDING_PREFIX + "broken", "not json")

        counts = _rekey(store, "oldname", "newname")

        assert counts.get("api_binding_receipts", 0) == 0
        assert db.get_meta(API_BINDING_PREFIX + "broken") == "not json"

    def test_rekeys_legacy_ledger_without_adapter_profile_by_session_key(self, db, store):
        """A ledger created before adapter_profile existed is rekeyed on its namespace alone."""
        _create_legacy_ledger_without_adapter_profile(db)

        counts = _rekey(store, "gone", "newname")

        assert "delivery_obligations_adapter_profile" not in counts
        assert counts["delivery_obligations_session_key"] == 1
        keys = {row["obligation_id"]: row["session_key"] for row in db._read_all(
            "SELECT obligation_id, session_key FROM delivery_obligations")}
        assert keys == {"ob_gone": "agent:newname:feishu:dm:chatA",
                        "ob_keep": "agent:keepme:feishu:dm:chatB"}

    def test_rekeys_local_policy_receipts(self, db, store):
        """The renamed profile's local-chat receipts move to the new name (route, entry key, origin);
        the minting home, the id and the lineage stay, and no legacy marker is written."""
        from persistence.sqlite.authority._local import local_receipt
        from persistence.sqlite.conversation._store.local_migration import LEGACY_PREFIX

        moved = _session_receipt("oldname", "local-a", "local", lineage=["local-a", "local-a-tip"])
        bystander = _session_receipt("oldname2", "local-b", "local")
        db.set_meta(POLICY_PREFIX + "local-a", json.dumps(moved))
        db.set_meta(POLICY_PREFIX + "local-b", json.dumps(bystander))

        counts = _rekey(store, "oldname", "newname")

        saved = local_receipt(db, "local-a")
        assert saved["route"] == saved["entry"]["session_key"] == "agent:newname:local:dm:local-a"
        assert saved["entry"]["origin"]["profile"] == "newname"
        # The minting home is the session id's hash input: it, the id and the lineage stay as stored.
        assert saved["profile_id"] == "/homes/oldname"
        assert saved["session_id"] == "local-a"
        assert saved["lineage"] == ["local-a", "local-a-tip"]
        assert "legacy_session_id" not in saved
        assert db.get_meta(LEGACY_PREFIX + "local-a") is None
        assert local_receipt(db, "local-b") == bystander
        assert counts["local_policy_receipts"] == 1

    def test_rebinds_local_credential_reference_to_the_moved_home(self, db, store):
        """#143333: in the renamed profile's own store, a frozen credential reference naming the departed
        home follows the move (a retry rewrites nothing); one naming another home stays as stored."""
        from gateway.session_policy_credentials import PREFIX

        home, new = store.scope.profile_dir, store.scope.name
        old_home = str(home.with_name("oldname"))
        ref = {"home": old_home, "profile": old_home, "session": "local-a", "bound": [], "entries": []}
        for sid, owner in (("local-a", old_home), ("local-b", "/elsewhere")):
            receipt = _session_receipt("oldname", sid, "local")
            receipt["policy"] = {"config_secret_ref": PREFIX + json.dumps(dict(ref, home=owner, profile=owner))}
            db.set_meta(POLICY_PREFIX + sid, json.dumps(receipt))

        assert _rekey(store, "oldname", new)["local_policy_receipts"] == 2
        refs = {sid: json.loads(json.loads(db.get_meta(POLICY_PREFIX + sid))["policy"]["config_secret_ref"][len(PREFIX):])
                for sid in ("local-a", "local-b")}
        assert refs["local-a"] == dict(ref, home=str(home), profile=str(home))
        assert refs["local-b"]["home"] == refs["local-b"]["profile"] == "/elsewhere"
        assert _rekey(store, "oldname", new)["local_policy_receipts"] == 0

    def test_live_migrate_refreshes_loaded_local_policies(self, tmp_path, monkeypatch):
        """Repairing an already-served profile updates LocalSessionAdapter.policies in memory."""
        from pathlib import Path
        from types import SimpleNamespace
        from gateway.config import Platform
        from gateway.run_profile_reconcile import migrate_profile_identity_verb
        from gateway.session_policy import restore_policy
        from gateway.session_policy_credentials import PREFIX
        from persistence.sqlite import SQLiteBackend
        from persistence_assembly import profile_scope

        root = tmp_path / "hermes"
        monkeypatch.setenv("HERMES_HOME", str(root))
        new_name = "newname"
        new_home = root / "profiles" / new_name
        new_home.mkdir(parents=True)
        old_home = str(root / "profiles" / "oldname")
        scope = profile_scope(home=new_home)
        be = SQLiteBackend({scope.hermes_home_key: new_home / "state.db"})
        try:
            pstore = be.open(scope)
            old_ref = PREFIX + json.dumps(
                {"home": old_home, "profile": old_home, "session": "local-a", "bound": [], "entries": []}
            )
            receipt = _session_receipt("oldname", "local-a", "local", principal_id="human", request_id="r1")
            receipt["policy"] = {
                "source": "cli", "platform": "cli", "cwd": str(new_home), "model": "m",
                "toolsets": [], "config_json": "{}", "request_json": "{}",
                "terminal_json": json.dumps({"TERMINAL_CWD": str(new_home)}),
                "config_secret_ref": old_ref,
            }
            pstore.holder().set_meta(POLICY_PREFIX + "local-a", json.dumps(receipt))
            stale = restore_policy(receipt["policy"])
            adapter = SimpleNamespace(policies={"local-a": stale})
            runner = SimpleNamespace(
                session_store=SimpleNamespace(_routing_persistence=None, _routing_home=root,
                                              rekey_profile_routing=lambda o, n: 0),
                _profile_adapters={new_name: {Platform.LOCAL: adapter}},
                adapters={},
            )
            authority = SimpleNamespace(runner=runner)
            runner.session_authorities = SimpleNamespace(
                for_home=lambda d: authority if Path(d) == new_home else None,
                profile_name=lambda a: new_name if a is authority else None,
            )
            res = migrate_profile_identity_verb(runner)({"old": "oldname", "new": new_name})
            assert res["ok"] is True
            refreshed = adapter.policies["local-a"]
            assert refreshed != stale
            assert json.loads(refreshed.config_secret_ref[len(PREFIX):])["home"] == str(new_home)

            # Concurrent settings edit holding mutation_lock on the live loop must not be overwritten.
            import asyncio, threading
            from gateway.run_profile_reconcile import _refresh_live_local_policies
            loop = asyncio.new_event_loop()
            loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
            loop_thread.start()
            try:
                waiting = threading.Event()

                class _SignalingLock(asyncio.Lock):
                    async def acquire(self):
                        if self.locked():
                            waiting.set()
                        return await super().acquire()

                lock = asyncio.run_coroutine_threadsafe(asyncio.sleep(0, result=_SignalingLock()), loop).result(timeout=2)
                asyncio.run_coroutine_threadsafe(lock.acquire(), loop).result(timeout=2)
                authority.sessions = {"local-a": SimpleNamespace(mutation_lock=lock)}
                runner._loop = loop

                done = threading.Event()
                worker = threading.Thread(
                    target=lambda: (_refresh_live_local_policies(runner, new_home, pstore), done.set()),
                    daemon=True,
                )
                worker.start()
                assert waiting.wait(5.0)  # worker deterministically reached live.mutation_lock
                assert not done.is_set()
                raw_meta = pstore.holder().get_meta(POLICY_PREFIX + "local-a")
                assert raw_meta is not None
                edited = json.loads(raw_meta)
                edited["policy"]["model"] = "newer-model"
                pstore.holder().set_meta(POLICY_PREFIX + "local-a", json.dumps(edited))
                adapter.policies["local-a"] = restore_policy(edited["policy"])
                loop.call_soon_threadsafe(lock.release)
                assert done.wait(5.0)
                assert adapter.policies["local-a"].model == "newer-model"
            finally:
                loop.call_soon_threadsafe(loop.stop)
                loop_thread.join(timeout=5.0)
                loop.close()
        finally:
            be.close()
