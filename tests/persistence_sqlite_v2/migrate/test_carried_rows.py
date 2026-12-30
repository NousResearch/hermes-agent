"""The row families carried column for column (subagents, worker executions and receipts, delivery obligations,
Telegram topic modes and bindings) forward and back, M16 over them, and the F1b display shapes of
``legacy_rows.DISP`` read through both providers."""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path

import pytest

from persistence import SessionId
from persistence.conversation.messages import TranscriptRead, TranscriptView
from persistence.sqlite_v2.migrate import _checks, _reverse
from persistence.sqlite_v2.migrate._check_sides import Api, V2Side
from persistence.sqlite_v2.migrate._fwd_rows import IMPORT_EPOCH_INSTANCE
from persistence.sqlite_v2.workers._core import READ_RESULT_MEDIA

from . import conftest, legacy_rows
from .conftest import NOW


def _rows(path: Path, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
    with closing(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(sql, args).fetchall()


def _failures(report: dict) -> list[dict]:
    return [check for check in report["checks"] if not check["pass"]]


def test_each_family_lands_in_its_typed_table(migrated):
    _backup, layout = migrated
    state = layout.staged("state.db")
    assert {r["id"]: (r["state"], r["pinned"], r["stop_cause"]) for r in _rows(state, "SELECT * FROM subagents")} == {
        "sa-done": ("completed", 0, None), "sa-pinned": ("resumable", 1, None),
        "sa-stopped": ("stopped", 0, "gateway_shutdown")}
    runs = {r["id"]: r for r in _rows(state, "SELECT * FROM runs")}
    [admission_run] = [k for k in runs if k.startswith(legacy_rows.ADMISSION_WORKER)]
    assert {k: (r["session_id"], r["status"], r["owner_epoch"]) for k, r in runs.items() if k != admission_run} == {
        "wx-cron": ("us", "terminal", 1),
        legacy_rows.RUN_SPILLED: (legacy_rows.MOVED_TO, "running", legacy_rows.OLD_EPOCH),
        "wx-compute": ("c-k1", "registered", 1)}
    assert runs["wx-cron"]["ended_at"] is not None and runs[legacy_rows.RUN_SPILLED]["ended_at"] is None
    # the claim origin of the execution a compression moved, and the turn an admission worker serves
    assert runs[legacy_rows.RUN_SPILLED]["origin_session_id"] == legacy_rows.MOVED_FROM
    assert runs[admission_run]["origin_turn_id"] == admission_run[len(legacy_rows.ADMISSION_WORKER):]
    assert runs["wx-cron"]["origin_session_id"] is None and runs["wx-cron"]["origin_turn_id"] is None
    assert [tuple(r) for r in _rows(state, "SELECT run_id, sequence FROM run_receipts WHERE title_candidate = ?",
                                    (legacy_rows.TITLE_CANDIDATE,))] == [("wx-cron", 3)]
    [annotated] = _rows(state, "SELECT result_text FROM run_receipts WHERE run_id = 'wx-cron' AND sequence = 2")
    [note] = json.loads(annotated[0])["annotations"]
    [named] = _rows(state, "SELECT session_id, legacy_uid FROM messages WHERE id = ?", (note["_row_id"],))
    assert tuple(named) == ("us", note["message_uid"]) and note["_absorbed_row_ids"] == [note["_row_id"]]
    epochs = {r["epoch"]: r["instance_id"] for r in _rows(state, "SELECT * FROM epochs")}
    assert epochs[legacy_rows.OLD_EPOCH] == IMPORT_EPOCH_INSTANCE
    [spilled] = _rows(state, "SELECT * FROM run_receipts WHERE result_sha256 IS NOT NULL")
    assert (spilled["run_id"], spilled["sequence"], spilled["result_text"]) == (legacy_rows.RUN_SPILLED, 2, None)
    [payload] = _rows(layout.staged("payloads.db"), "SELECT data, media_type FROM payloads WHERE sha256 = ?",
                      (spilled["result_sha256"],))
    assert (bytes(payload["data"]).decode(), payload["media_type"]) == (legacy_rows.BIG_RESULT, READ_RESULT_MEDIA)
    assert _rows(state, "SELECT COUNT(*) FROM delegations WHERE owner_run_id = ?", (legacy_rows.RUN_SPILLED,))[0][0] == 1
    deliveries = {r["id"]: (r["state"], r["platform"], r["adapter_profile"], r["turn_id"], r["subscription_id"])
                  for r in _rows(state, "SELECT * FROM deliveries")}
    assert deliveries == {"ob-1": ("pending", "telegram", None, None, None),
                          "ob-2": ("sending", "telegram", "default", None, None),
                          "ob-3": ("delivered", "discord", "work", None, None)}
    assert [tuple(r) for r in _rows(state, "SELECT profile_name, chat_id, user_id, enabled, intro_message_id"
                                           " FROM topic_modes")] == [("default", "chat-1", "user-1", 1, "11")]
    # the binding of a session that is gone stays behind, as main's own topic upgrade leaves it
    assert [tuple(r) for r in _rows(state, "SELECT thread_id, session_id FROM topic_bindings")] == [("99", "d-root")]
    for name in ("state.db", "projections.db", "payloads.db"):
        assert _rows(layout.staged(name), "PRAGMA foreign_key_check") == []


def test_m16_and_m7_pass_with_their_named_differences(migrated):
    backup, layout = migrated
    report = _checks.run_checks(backup, layout.staged_dir)
    assert report["all_pass"], json.dumps(_failures(report), indent=1, default=str)
    checks = {c["name"]: c for c in report["checks"]}
    assert checks["M16"]["counts"]["subagents"] == [3, 3] and checks["M16"]["counts"]["run_receipts"] == [5, 5]
    assert checks["M16"]["counts"]["topic_bindings"] == [1, 1]
    # no allowance but N18: the back-slotted summary carrier of ``legacy_rows.DISP`` shows where main shows it (036
    # port-n3, which withdrew N2C and N2E)
    assert checks["M7"]["counts"] == {**checks["M7"]["counts"], "N18": 0, "mismatched": 0}
    assert "carrier_place" not in checks["M7"]["counts"] and "equal_copy_uid" not in checks["M7"]["counts"]


def test_the_display_shapes_read_as_each_side_shows_them(migrated):
    """An equal later copy with another uid shows on both sides, a pruned row shows its own body (not its
    pre-prune twin's), a back-slotted carrier shows in the slot it is linked into on both sides (036 port-n3), two rows
    equal by the recomputed key in two stored slots both show."""
    backup, layout = migrated
    with ExitStack() as stack:
        api = Api(backup, layout.staged("state.db"), stack)
        read = TranscriptRead(view=TranscriptView.DISPLAY)
        legacy = api.legacy.messages.read_transcript(SessionId(legacy_rows.DISP), read)
        v2 = api.v2.messages.read_transcript(SessionId(legacy_rows.DISP), read)
    assert [(r.message_uid, r.role, r.content) for r in legacy] == legacy_rows.DISP_LEGACY
    assert [(r.message_uid, r.role, r.content) for r in v2] == legacy_rows.DISP_LEGACY


def test_a_row_the_target_refuses_is_counted_and_fails_m16(tmp_path):
    home = conftest.legacy_home(tmp_path)
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("INSERT INTO resumable_subagents (subagent_id, state, record_json, created_at, updated_at)"
                     " VALUES ('sa-bogus', 'dreaming', '{}', 1, 1)")
        conn.commit()
    backup, layout = conftest.stage(home)
    with closing(sqlite3.connect(layout.work / "work.db")) as work:
        counts = dict(work.execute("SELECT name, n FROM counts"))
    assert counts["subagents_dropped"] == 1
    failed = {c["name"]: c for c in _failures(_checks.run_checks(backup, layout.staged_dir))}
    assert set(failed) == {"M16"} and failed["M16"]["examples"] == ["subagents:legacy_only:sa-bogus"]


def test_a_pre_profile_topic_table_lands_under_default(tmp_path):
    """A v1 topic table (no ``profile_name``, from before main's topic upgrade) migrates under ``'default'``."""
    home = conftest.legacy_home(tmp_path)
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("DROP TABLE telegram_dm_topic_mode")
        conn.execute("CREATE TABLE telegram_dm_topic_mode (chat_id TEXT PRIMARY KEY, user_id TEXT NOT NULL,"
                     " enabled INTEGER NOT NULL DEFAULT 1, activated_at REAL NOT NULL, updated_at REAL NOT NULL)")
        conn.execute("INSERT INTO telegram_dm_topic_mode VALUES ('chat-9', 'user-9', 0, 5, 6)")
        conn.commit()
    backup, layout = conftest.stage(home)
    assert [tuple(r) for r in _rows(layout.staged("state.db"), "SELECT profile_name, chat_id, enabled, has_topics_enabled"
                                                               " FROM topic_modes")] == [("default", "chat-9", 0, None)]
    report = _checks.run_checks(backup, layout.staged_dir)
    assert report["all_pass"], json.dumps(_failures(report), indent=1, default=str)


@pytest.fixture(scope="module")
def reversed_families(migrated, tmp_path_factory):
    _backup, layout = migrated
    root = tmp_path_factory.mktemp("reverse-rows")
    v2_dir = root / "v2"
    shutil.copytree(layout.staged_dir, v2_dir)
    target = root / "rollback" / "work" / "state.db"
    target.parent.mkdir(parents=True)
    _reverse.reverse_build(v2_dir, target, now=NOW, chunk=3)
    return v2_dir, target


def test_the_reverse_carries_each_family_back(migrated, reversed_families):
    backup, _layout = migrated
    v2_dir, target = reversed_families
    report = _checks.run_reverse_checks(v2_dir, target)
    assert report["all_pass"], json.dumps(_failures(report), indent=1, default=str)
    for table, key, where in (("resumable_subagents", "subagent_id", "true"),
                              ("worker_executions", "execution_id", "true"),
                              ("worker_receipts", "execution_id, sequence", "result_json NOT LIKE '%_row_id%'"),
                              ("delivery_obligations", "obligation_id", "true"),
                              ("telegram_dm_topic_mode", "profile_name, chat_id", "true"),
                              ("telegram_dm_topic_bindings", "profile_name, chat_id, thread_id",
                               "session_id IN (SELECT id FROM sessions)")):
        sql = f"SELECT * FROM {table} WHERE {where} ORDER BY {key}"
        assert [tuple(r) for r in _rows(target, sql)] == [tuple(r) for r in _rows(backup, sql)], table
    assert _reverse.unsupported(V2Side(v2_dir)) == []
    # a receipt's message ids name the rows the reverse rebuilt (each side numbers its own rows)
    [annotated] = _rows(target, "SELECT result_json FROM worker_receipts WHERE execution_id = 'wx-cron' AND sequence = 2")
    [note] = json.loads(annotated[0])["annotations"]
    [named] = _rows(target, "SELECT session_id, message_uid FROM messages WHERE id = ?", (note["_row_id"],))
    assert tuple(named) == ("us", note["message_uid"])


def test_the_reverse_slots_each_row_as_the_v2_display_shows_it(reversed_families):
    """The rebuilt display reads as main's legacy read of the store migrated: the pruned row's twin is back in its
    slot, the carrier takes the hidden question's slot (N2), and the equal copy and the two rows the recomputed key
    would fold keep their own slots."""
    v2_dir, target = reversed_families
    with ExitStack() as stack:
        api = Api(target, v2_dir / "state.db", stack)
        rows = api.legacy.messages.read_transcript(SessionId(legacy_rows.DISP), TranscriptRead(view=TranscriptView.DISPLAY))
    assert [(r.message_uid, r.role, r.content) for r in rows] == legacy_rows.DISP_LEGACY


def test_the_reverse_still_refuses_a_turn_delivery(migrated, tmp_path):
    """Address-keyed obligations go back; a turn's delivery to a subscription has no legacy home."""
    _backup, layout = migrated
    v2_dir = tmp_path / "v2"
    shutil.copytree(layout.staged_dir, v2_dir)
    with closing(sqlite3.connect(v2_dir / "state.db")) as conn:
        conn.execute("INSERT INTO deliveries (id, turn_id, subscription_id, state, created_at, updated_at)"
                     " VALUES ('td-1', 'turn-x', 'sub-x', 'pending', 1, 1)")
        conn.commit()
    assert _reverse.unsupported(V2Side(v2_dir)) == ["deliveries"]
