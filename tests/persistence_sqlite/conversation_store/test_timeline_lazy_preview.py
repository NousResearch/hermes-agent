"""Timeline reads compute previews only for returned prompts while keeping exact filtering."""
from __future__ import annotations

import json

import pytest


def _make_store(tmp_path):
    from persistence_assembly import open_persistence, profile_scope

    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    return open_persistence(profile_scope(home=home))


def test_segment_timeline_previews_only_returned_rows(tmp_path, monkeypatch):
    from persistence.sqlite.conversation._store import timeline
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with _make_store(tmp_path) as store:
        seed_session(store, "s-long", "desktop")
        msgs = [{"role": "user", "content": f"Prompt number {i}: please inspect module_{i}"} for i in range(120)]
        seed_messages(store, "s-long", *msgs)

        calls = 0
        real_preview = timeline._prompt_preview

        def _counting(*args, **kwargs):
            nonlocal calls
            calls += 1
            return real_preview(*args, **kwargs)

        monkeypatch.setattr(timeline, "_prompt_preview", _counting)

        p1 = store.messages.read_session_timeline("s-long", limit=15)
        assert p1.returned == 15
        assert p1.total == 120
        assert p1.has_more is True
        assert p1.next_cursor is not None
        assert calls == 15, f"expected 15 preview calls (returned only), got {calls}"

        calls = 0
        p2 = store.messages.read_session_timeline("s-long", limit=15, after_row_id=p1.next_cursor)
        assert p2.returned == 15
        assert p2.total == 120
        assert calls == 15
        assert p1.entries[0].preview.startswith("Prompt number 0:")
        assert p2.entries[0].preview.startswith("Prompt number 15:")


def test_segment_timeline_skips_steer_udf_for_non_steer_rows(tmp_path, monkeypatch):
    from persistence.sqlite.conversation._store import timeline
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with _make_store(tmp_path) as store:
        seed_session(store, "s-nosteer", "desktop")
        seed_messages(store, "s-nosteer", *[{"role": "user", "content": f"Plain turn {i}"} for i in range(60)])

        steer_calls = 0
        real_steer = timeline._steer_without_marker

        def _cnt(*args, **kwargs):
            nonlocal steer_calls
            steer_calls += 1
            return real_steer(*args, **kwargs)

        monkeypatch.setattr(timeline, "_steer_without_marker", _cnt)
        res = store.messages.read_session_timeline("s-nosteer", limit=10)
        assert res.total == 60 and res.returned == 10
        assert steer_calls == 0, f"expected 0 steer UDF calls for plain rows, got {steer_calls}"


def test_segment_timeline_matches_full_scan_on_mixed_synthetic_and_special_rows(tmp_path):
    from persistence.sqlite.conversation._store import timeline
    from persistence.sqlite.conversation._store.messages import _CONTENT_JSON_PREFIX
    from session_rules import turns
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with _make_store(tmp_path) as store:
        seed_session(store, "s-mix", "desktop")
        specials = [
            "Real prompt alpha",
            "   \t\n  ",
            "\u00a0\u2003\u2009",
            "\u00a0Real prompt after nbsp",
            "[question] bracketed real user prompt",
            "A background check on my project please",
            "A background subagent you dispatched earlier has finished.",
            "A background fan-out of 3 subagent(s) you dispatched earlier has finished.",
            "[IMPORTANT: Background process 42 finished]",
            "[ASYNC COMPLETE] done",
            turns.HOOK_WAKE_PREFIX + " wake",
            turns.COMPRESSION_CONTINUATION_USER_CONTENT,
            turns._LEGACY_COMPRESSION_CONTINUATION_USER_CONTENT,
            turns.COMPRESSION_CONTINUATION_USER_CONTENT + "\n\nReal prompt after marker",
            turns.MAX_ITERATIONS_SUMMARY_REQUEST,
            turns._CODEX_INCOMPLETE_NUDGE,
            turns._CODEX_ACK_CONTINUATION_NUDGE,
            turns._DEGENERATE_FINAL_NUDGE,
            turns._POST_TOOL_PLACEHOLDER_NUDGE,
            turns._DROPPED_TOOLCALL_NUDGE_CONTENT,
            turns._EMPTY_TOOL_RESPONSE_NUDGE,
            turns._LENGTH_CONTINUATION_NETWORK_STUB,
            turns._LEGACY_LENGTH_CONTINUATION_NETWORK_STUB,
            turns._LENGTH_CONTINUATION_OUTPUT_LIMIT,
            turns.TODO_INJECTION_HEADER + "\n- item",
            turns._LENGTH_CONTINUATION_DROPPED_TOOLS_PREFIX + " x",
            turns.SUMMARY_PREFIX + "\n## Goal\nx",
            turns.LEGACY_SUMMARY_PREFIX + " old",
            *[p + "\n## Goal\ny" for p in turns._HISTORICAL_SUMMARY_PREFIXES],
            "Intro\n" + turns._MERGED_SUMMARY_DELIMITER + "\n" + turns.SUMMARY_PREFIX + "\n## Goal\nz",
            turns._INFLIGHT_TASK_REPLAY_HEADER + "\nActual replay ask",
            _CONTENT_JSON_PREFIX + json.dumps([{"type": "image_url", "image_url": {"url": "x"}}]),
            _CONTENT_JSON_PREFIX + json.dumps([{"type": "text", "text": "JSON text prompt"}]),
            " ".join(f"word{i}" for i in range(250)),
            "   " + "  ".join(f"sp{i}" for i in range(150)) + "   ",
            "a " * 60 + "tail",
            "Real prompt omega",
        ]
        seed_messages(store, "s-mix", *[{"role": "user", "content": c} for c in specials])
        seed_messages(
            store, "s-mix",
            {"role": "user", "content": "Hidden notification", "display_kind": "internal_notification"},
            {"role": "user", "content": "Compressed raw", "_compressed_summary": True},
        )

        # Compute ground truth directly via _prompt_preview over every stored row.
        from tests.fixtures.storage_holder import raw_holder
        holder = raw_holder(store)
        with holder._read_ctx() as conn:
            raw_rows = conn.execute(
                "SELECT id, content, display_kind, _compressed_summary, display_metadata "
                "FROM messages WHERE session_id = 's-mix' AND role = 'user' ORDER BY id"
            ).fetchall()
        expected = []
        for r in raw_rows:
            pv = timeline._prompt_preview(holder, r[1], r[2], r[3], r[4])
            if pv:
                expected.append((r[0], pv))

        # Paginate with small pages and verify exact equality on every page.
        collected = []
        cursor = 0
        while True:
            page = store.messages.read_session_timeline("s-mix", limit=3, after_row_id=cursor)
            assert page.total == len(expected)
            collected.extend((e.row_id, e.preview) for e in page.entries)
            if not page.has_more:
                break
            assert page.next_cursor is not None
            cursor = page.next_cursor
        assert collected == expected


def test_plain_cronjob_response_never_takes_the_plain_eligible_fast_path(tmp_path):
    """A plain user row opening with ``Cronjob Response: `` is runtime scaffolding: the SQL fast path and its
    Python twin must both refuse it, or the empty ``_prompt_preview`` it earns leaks a blank prompt entry."""
    from persistence.sqlite.conversation._store import timeline
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_seed import seed_messages, seed_session

    cron = "Cronjob Response: nightly-ops\n(job_id: j1)\nDeploy finished cleanly."
    with _make_store(tmp_path) as store:
        seed_session(store, "s-cron", "desktop")
        seed_messages(
            store, "s-cron",
            {"role": "user", "content": "Real prompt before the report"},
            {"role": "user", "content": cron},
            {"role": "user", "content": "Real prompt after the report"},
        )
        holder = raw_holder(store)
        with holder._read_ctx() as conn:
            rows = conn.execute(
                "SELECT id, content, display_kind, _compressed_summary, display_metadata FROM messages "
                "WHERE session_id = 's-cron' AND role = 'user' ORDER BY id"
            ).fetchall()
            plain_ids = {
                row[0] for row in conn.execute(
                    "SELECT m.id FROM messages AS m "
                    "WHERE m.session_id = 's-cron' AND m.role = 'user' "
                    f"AND ({timeline._PLAIN_ELIGIBLE_SQL})"
                )
            }
        cron_row = next(row for row in rows if row[1] == cron)
        assert cron_row[2] is None and not cron_row[3] and cron_row[4] is None  # a plain row, not a marked one
        assert cron_row[0] not in plain_ids
        assert plain_ids == {row[0] for row in rows if row[1] != cron}
        assert timeline._is_plain_eligible_user_row({
            "display_kind": cron_row[2], "_compressed_summary": cron_row[3],
            "display_metadata": cron_row[4], "content": cron_row[1],
        }) is False
        assert timeline._prompt_preview(holder, cron_row[1], cron_row[2], cron_row[3], cron_row[4]) == ""

        page = store.messages.read_session_timeline("s-cron", limit=10)
        assert page.total == 2
        assert [entry.preview for entry in page.entries] == [
            "Real prompt before the report", "Real prompt after the report"]


def test_lineage_skips_background_completion(tmp_path):
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with _make_store(tmp_path) as store:
        seed_session(store, "old", "desktop")
        seed_messages(store, "old", {"role": "user", "content": "A background subagent you dispatched earlier has finished."})
        store.sessions.end("old", "compression")
        seed_session(store, "new", "desktop", parent_session_id="old")
        seed_messages(store, "new", {"role": "user", "content": "Hello"})
        page = store.messages.read_session_timeline("new", limit=1)
        assert page.total == 1
        assert page.entries[0].preview == "Hello"


@pytest.mark.parametrize("sep", ["\t", "  ", "\n", "\u00a0"])
def test_whitespace_variant_background_notice_excluded_in_segment_and_lineage(tmp_path, sep):
    from tests.fixtures.storage_seed import seed_messages, seed_session

    notice = f"A{sep}background subagent you dispatched earlier has finished."
    with _make_store(tmp_path) as store:
        seed_session(store, "single", "desktop")
        seed_messages(store, "single", {"role": "user", "content": notice}, {"role": "user", "content": "Real"})
        p_single = store.messages.read_session_timeline("single", limit=5)
        assert p_single.total == 1
        assert [e.preview for e in p_single.entries] == ["Real"]

        seed_session(store, "lin-old", "desktop")
        seed_messages(store, "lin-old", {"role": "user", "content": notice})
        store.sessions.end("lin-old", "compression")
        seed_session(store, "lin-new", "desktop", parent_session_id="lin-old")
        seed_messages(store, "lin-new", {"role": "user", "content": "Real"})
        p_lin = store.messages.read_session_timeline("lin-new", limit=5)
        assert p_lin.total == 1
        assert [e.preview for e in p_lin.entries] == ["Real"]


def test_lineage_timeline_previews_only_returned_rows(tmp_path, monkeypatch):
    from persistence.sqlite.conversation._store import timeline
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with _make_store(tmp_path) as store:
        seed_session(store, "seg-1", "desktop")
        seed_messages(store, "seg-1", *[{"role": "user", "content": f"Seg1 prompt {i}"} for i in range(40)])
        store.sessions.end("seg-1", "compression")
        seed_session(store, "seg-2", "desktop", parent_session_id="seg-1")
        seed_messages(store, "seg-2", *[{"role": "user", "content": f"Seg2 prompt {i}"} for i in range(40)])

        calls = 0
        real_preview = timeline._prompt_preview

        def _cnt(*args, **kwargs):
            nonlocal calls
            calls += 1
            return real_preview(*args, **kwargs)

        monkeypatch.setattr(timeline, "_prompt_preview", _cnt)
        res = store.messages.read_session_timeline("seg-2", limit=10)
        assert res.total == 80 and res.returned == 10 and res.has_more is True
        assert calls == 10, f"expected 10 preview calls on rotated lineage, got {calls}"
