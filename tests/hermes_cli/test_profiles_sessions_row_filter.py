"""History reads filtered server-side: one answer instead of a client walk over every page (#165272)."""

from starlette.testclient import TestClient


def test_profiles_sessions_search_and_cleanup_filters_match_rows_and_page_totals(_isolate_hermes_home):
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN

    with open_persistence(profile_scope()) as store:
        seed_session(store, "report", "cli", title="Quarterly report")
        seed_messages(store, "report", {"role": "user", "content": "Draft the NUMBERS for the board"})
        seed_session(store, "groceries", "cli", title="Grocery list")
        seed_messages(store, "groceries", {"role": "user", "content": "milk and eggs"})
        for index in range(30):
            seed_session(store, f"filler-{index:02d}", "cli", title=f"Filler {index}")
            seed_messages(store, f"filler-{index:02d}", {"role": "user", "content": "hello"})
        seed_session(store, "empty-chat", "cli", title="Blank", end_reason="cli_close")

    def get(query):
        response = client.get(f"/api/profiles/sessions?profile=default&archived=exclude&min_messages=0&{query}")
        assert response.status_code == 200
        return response.json()

    # The first-message preview, the title and the id all match, case-insensitively, as History's own filter does.
    for needle, expected in (("numbers", {"report"}), ("GROCERY", {"groceries"}), ("empty-ch", {"empty-chat"})):
        page = get(f"limit=25&offset=0&search={needle}")
        assert ({row["id"] for row in page["sessions"]}, page["total"], page["search"]) == (expected, 1, needle.lower())

    # The total counts matches, so the client pages matches instead of walking the unfiltered list.
    first, second = get("limit=25&offset=0&search=filler"), get("limit=25&offset=25&search=filler")
    assert (first["total"], len(first["sessions"]), len(second["sessions"])) == (30, 25, 5)
    assert {row["id"] for row in first["sessions"] + second["sessions"]} == {f"filler-{i:02d}" for i in range(30)}

    # The clean-up dry run's criteria are applied the same way; an unfiltered read is unchanged.
    empty = get("limit=500&offset=0&max_messages=0")
    assert ({row["id"] for row in empty["sessions"]}, empty["total"]) == ({"empty-chat"}, 1)
    assert get("limit=500&offset=0&active_before=1")["total"] == 0
    plain = get("limit=25&offset=0")
    assert (plain["total"], len(plain["sessions"]), "search" in plain) == (33, 25, False)


def test_cleanup_read_drops_a_reset_chat_whose_earlier_segment_is_pinned_and_folds_turkish_i(_isolate_hermes_home):
    """Deleting a reset chat's listed row removes its earlier segments too, so ``exclude_pinned`` drops a chat
    whose pinned segment is no longer the listed one; ``search`` folds case for every locale (dotted capital I)."""
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN
    from persistence import SessionId
    from persistence.authority.bindings import local_session_id
    from persistence_assembly import open_persistence, profile_scope
    from tests.contracts.authority.test_bindings_contract import begin, make_binding
    from tests.fixtures.storage_seed import seed_session

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN

    with open_persistence(profile_scope()) as store:
        epoch = begin(store)
        owner = SessionId(local_session_id("default", "user-1", "req-pin"))
        binding = make_binding(owner, route="route-pin", request_id="req-pin")
        store.bindings.reserve(epoch=epoch, binding=binding, owner=None)
        store.sessions.set_pinned(owner, True)
        store.bindings.reset_target(epoch=epoch, parent_session_id=owner, entry={**dict(binding.entry), "session_id": "reset-tip"})
        seed_session(store, "plain", "cli", title="istanbul trip")

    def rows(query):
        response = client.get(f"/api/profiles/sessions?profile=default&archived=include&min_messages=0&limit=500&{query}")
        assert response.status_code == 200
        return {row["id"]: row for row in response.json()["sessions"]}

    def ids(query):
        return set(rows(query))

    # The listed row is the unpinned reset tip; only its earlier segment carries the pin.
    tip = rows("offset=0")["reset-tip"]
    assert (tip["pinned"], owner in tip["_lineage_ids"]) == (False, True)
    assert ids("offset=0&exclude_pinned=true") == {"plain"}
    assert ids("offset=0&search=%C4%B0stanbul") == {"plain"}


def test_cleanup_never_offers_or_deletes_a_chat_whose_delete_removes_a_pinned_record(_isolate_hermes_home):
    """The clean-up preview checks the delete's own target walk, not the listed lineage: a pinned delegate child
    and a pinned sibling continuation keep their chats out of it. Its delete (``keep_pinned``) refuses inside the
    delete transaction, so a pin set after the preview still wins; a plain delete is unchanged."""
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN
    from persistence import SessionId
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    ids = ("lead", "kid", "root", "c1", "c2", "r0", "r1", "plain")
    with open_persistence(profile_scope()) as store:
        seed_session(store, "lead", "cli", end_reason="cli_close")
        seed_session(store, "kid", "cli", parent_session_id=SessionId("lead"), model_config={"_delegate_from": "lead"},
                     pinned=True, end_reason="cli_close")
        for sid, parent, pinned in (("root", None, None), ("c1", "root", True), ("c2", "root", None),
                                    ("r0", None, None), ("r1", "r0", None)):
            seed_session(store, sid, "cli", parent_session_id=SessionId(parent) if parent else None, pinned=pinned)
        for sid in ("root", "r0"):
            store.sessions.end(SessionId(sid), "compression")
        seed_session(store, "plain", "cli", end_reason="cli_close")

    def listed(query=""):
        response = client.get(f"/api/profiles/sessions?profile=default&archived=include&min_messages=0&limit=500&offset=0{query}")
        assert response.status_code == 200
        return {row["id"] for row in response.json()["sessions"]}

    def delete(sid, **params):
        snap = client.get(f"/api/sessions/{sid}/mutation-snapshot").json()
        return client.delete(f"/api/sessions/{sid}", params={"request_id": f"d-{sid}-{len(params)}", **params,
            "expected_revision": snap["runtime_revision"], "expected_generation": snap["runtime_generation"]})

    def survivors():
        with open_persistence(profile_scope()) as store:
            return {sid for sid in ids if store.sessions.get(SessionId(sid)) is not None}

    # The listing shows neither the delegate child nor the pinned sibling, yet both chats' deletes take one.
    assert {"lead", "c2", "r1", "plain"} <= listed() and not {"kid", "c1"} & listed()
    assert listed("&exclude_pinned=true") == {"r1", "plain"}

    # A pin set on the earlier segment after that preview: the clean-up delete refuses atomically.
    with open_persistence(profile_scope()) as store:
        store.sessions.set_pinned(SessionId("r0"), True)
    for sid in ("r1", "lead", "c2"):
        refused = delete(sid, keep_pinned="true")
        assert (refused.status_code, refused.json()["detail"]) == (409, "session_pinned")
    assert survivors() == set(ids)
    assert delete("plain", keep_pinned="true").json()["deleted_ids"] == ["plain"]

    # An explicit delete is the user's own consent: the guard is the clean-up's, not every delete's.
    assert delete("lead").json()["deleted_ids"] == ["lead", "kid"]
    assert survivors() == set(ids) - {"plain", "lead", "kid"}
