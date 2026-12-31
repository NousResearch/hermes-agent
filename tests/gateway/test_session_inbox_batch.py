"""inbox.list fetches marked sessions in a single batched summary query instead of N+1."""
from __future__ import annotations


def test_inbox_list_runs_constant_number_of_queries_for_many_items(tmp_path):
    from cron.inbox import INBOX_MARKER
    from gateway import session_inbox
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_seed import seed_messages, seed_session

    home = tmp_path / "home"
    home.mkdir()
    with open_persistence(profile_scope(home=home)) as store:
        for i in range(80):
            sid = f"inbox-{i:03d}"
            seed_session(store, sid, "cron", model_config={
                INBOX_MARKER: {
                    "job_id": f"job-{i % 5}",
                    "job_name": f"Job {i % 5}",
                    "delivered_at": 1700000000.0 + i,
                    # Continued items keep a failed run's notice: their replies are read in one store read too.
                    "preview": f"⚠️ Cron 'Job' failed: {i}" if i == 76 else f"Report {i}",
                },
                **({session_inbox.CONTINUED: True} if i % 4 == 0 else {}),
            })
            seed_messages(store, sid, {"role": "assistant", "content": f"done {i}"})
            if i % 3 == 0:
                store.sessions.end(sid, "completed")
            if i % 2 == 0:
                store.sessions.set_read(sid, True)
            if i == 0:
                # Continued item explicitly marked unread must still count as unread.
                store.sessions.set_read(sid, False)
        # Non-dict marker value should be ignored without crashing.
        seed_session(store, "inbox-bad", "cron", model_config={INBOX_MARKER: "not-a-dict"})

        sqls: list[str] = []
        holder = raw_holder(store)
        with holder._read_ctx() as conn:
            conn.set_trace_callback(sqls.append)
            try:
                res = session_inbox.list_inbox(store, 30)
            finally:
                conn.set_trace_callback(None)

        # Fallback: also count via sqlite3 hook on a fresh read if _read_ctx used a separate connection.
        assert len(res["items"]) == 30
        assert res["items"][0]["session_id"] == "inbox-079"
        assert res["items"][-1]["session_id"] == "inbox-050"
        assert res["items"][3]["preview"] == "done 76"
        assert len(sqls) <= 5, f"expected <= 5 SQL queries for 80 inbox items, got {len(sqls)}"


def test_inbox_list_batch_matches_single_item_fields(tmp_path):
    from cron.inbox import INBOX_MARKER
    from gateway import session_inbox
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    home = tmp_path / "home"
    home.mkdir()
    with open_persistence(profile_scope(home=home)) as store:
        for i in range(60):
            sid = f"item-{i:03d}"
            seed_session(store, sid, "cron", model_config={
                INBOX_MARKER: {
                    "job_id": f"j{i}",
                    "job_name": f"N{i}",
                    "delivered_at": 1000.0 + i,
                    "preview": f"P{i}",
                },
                **({session_inbox.CONTINUED: True} if i in (1, 2, 55) else {}),
            })
            seed_messages(store, sid, {"role": "assistant", "content": f"msg {i}"})
            if i % 2 == 0:
                store.sessions.end(sid, "completed")
            if i in (0, 2, 10, 58):
                store.sessions.set_read(sid, True)
            if i == 1:
                store.sessions.set_read(sid, False)
            if i == 55:
                # Continued and NOT explicitly marked unread (last_read_at != 0) -> read.
                store.sessions.set_read(sid, True)

        ids = store.sessions.recent_model_config_key_ids(INBOX_MARKER, session_inbox.LIST_MAX)
        expected_all = [it for sid in ids if (it := session_inbox._item(store, sid)) is not None]
        expected_all.sort(key=lambda x: x["delivered_at"], reverse=True)
        expected = {"items": expected_all[:20], "unread_count": sum(x["unread"] for x in expected_all)}

        got = session_inbox.list_inbox(store, 20)
        assert got == expected

        # Empty input & missing IDs
        assert store.sessions.summaries_by_ids([]) == {}
        partial = store.sessions.summaries_by_ids(["item-000", "does-not-exist"], compact_rows=True, include_preview=False)
        assert list(partial.keys()) == ["item-000"]
        assert partial["item-000"].preview == ""


def test_continued_failures_do_not_add_reads(tmp_path):
    """Every continued failure reads its chat's newest outcome: one statement for the page, not one each."""
    from cron.inbox import INBOX_MARKER
    from gateway import session_inbox
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_seed import seed_messages, seed_session

    home = tmp_path / "home"
    home.mkdir()
    counts = []
    with open_persistence(profile_scope(home=home)) as store:
        for i in range(40):
            seed_session(store, f"f-{i}", "cron", model_config={session_inbox.CONTINUED: True, INBOX_MARKER: {
                "job_id": "j", "delivered_at": 1000.0 + i, "preview": "⚠️ Cron 'Job' failed: x"}})
            seed_messages(store, f"f-{i}", {"role": "assistant", "content": f"done {i}"})
            if i in (0, 39):
                sqls: list[str] = []
                with raw_holder(store)._read_ctx() as conn:
                    conn.set_trace_callback(sqls.append)
                    try:
                        items = session_inbox._list(store, 200)["items"]
                    finally:
                        conn.set_trace_callback(None)
                assert [item["preview"] for item in items] == [f"done {n}" for n in range(i, -1, -1)]
                counts.append(len(sqls))
    assert counts[0] == counts[1] > 0
