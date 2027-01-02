"""The pinned backfill should check lineage only for potential pins."""

from persistence.sqlite.conversation._store.sessions import list_sessions_rich


def test_unpinned_history_does_not_pay_for_child_filters(backend, scope_a):
    db = backend.open(scope_a).holder()
    db._execute_write(
        lambda conn: conn.executemany(
            "INSERT INTO sessions (id, source, started_at, model_config, parent_session_id, pinned, archived) "
            "VALUES (?, 'desktop', ?, ?, ?, ?, 1)",
            [
                ("pin", 1, "{}", None, 1),
                ("delegate", 2, '{"_delegate_from":"pin"}', None, 1),
            ]
            + [(f"child-{i}", i + 3, "{}", "pin", 0) for i in range(512)],
        )
    )

    def backfill(include_children):
        ticks = 0

        def tick():
            nonlocal ticks
            ticks += 1
            return 0

        # LIMIT 0 skips the regular page. Count SQLite work, independent of machine load.
        with db._read_ctx() as conn:
            conn.set_progress_handler(tick, 10)
            try:
                rows = list_sessions_rich(
                    db,
                    limit=0,
                    include_pinned=True,
                    compact_rows=True,
                    include_children=include_children,
                    include_preview=False,
                    project_compression_tips=False,
                )
            finally:
                conn.set_progress_handler(None, 0)
        return [row["id"] for row in rows], ticks

    # Warm both paths before comparing them so reader setup is out of the measurement.
    backfill(True)
    backfill(False)
    all_pins, baseline = backfill(True)
    visible, filtered = backfill(False)
    assert all_pins == ["delegate", "pin"]
    assert visible == ["pin"]
    # Allow 50% overhead for filtering the two pins, not a child lookup per historical row.
    assert 0 < filtered < 1.5 * baseline
