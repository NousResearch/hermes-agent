"""REST contract for the desktop ``/memory pending` REST surface.

The dashboard shows a pending memory write as the exact MEMORY.md/USER.md entry it starts
from and the entry it leaves behind, flags records whose pinned entry changed on disk
(``stale``) or that predate entry pinning (``unpinned``), and applies or discards them per
profile. These tests pin that contract plus the profile isolation of the pending store.
"""

import json

import pytest

from approval import write_approval as wa

ENTRY_A = "Deploys go through make ship"
ENTRY_B = "The staging DB is pg-staging-2"
PATCHED_A = "Deploys go through make deploy"


@pytest.fixture(autouse=True)
def _multiplex_state_is_per_test():
    """Multi-profile activation is a one-way PROCESS-global flip; contain it to one test."""
    from agent import secret_scope
    from tui_gateway import launch_profile_policy

    was_active = secret_scope.is_multiplex_active()
    snapshot = launch_profile_policy._snapshot
    secret_scope.set_multiplex_active(False)
    launch_profile_policy._snapshot = None
    try:
        yield
    finally:
        secret_scope.set_multiplex_active(was_active)
        launch_profile_policy._snapshot = snapshot


@pytest.fixture
def client(_isolate_hermes_home):
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")

    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return client


@pytest.fixture
def profiles(monkeypatch):
    """Launch home plus one live named profile under its profiles root."""
    from hermes_cli import profiles as profiles_mod

    launch = _home()
    root = launch / "profiles"
    beta = root / "worker_beta"
    beta.mkdir(parents=True)
    (beta / "config.yaml").write_text("memory: {}\n", encoding="utf-8")
    (beta / ".env").write_text("BETA=1\n", encoding="utf-8")
    monkeypatch.setattr(profiles_mod, "_get_profiles_root", lambda: root)
    monkeypatch.setattr(profiles_mod, "_get_default_hermes_home", lambda: launch)
    return {"launch": launch, "worker_beta": beta}


# --- Helpers -----------------------------------------------------------------


def _home():
    from hermes_constants import get_hermes_home
    return get_hermes_home()


def _memory_path(home=None, target="memory"):
    return (home or _home()) / "memories" / ("USER.md" if target == "user" else "MEMORY.md")


def _seed(*entries, target="memory", home=None):
    path = _memory_path(home, target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n§\n".join(entries), encoding="utf-8")


def _stage(payload, summary="staged memory write", origin="background_review"):
    return wa.stage_write(wa.MEMORY, payload, summary=summary, origin=origin)


def _stage_in(home, payload):
    from hermes_cli.web_server_profiles import _hermes_home_scope

    with _hermes_home_scope(home):
        return _stage(payload)


def _items(client, **params):
    r = client.get("/api/memory/pending", params=params)
    assert r.status_code == 200, r.text
    return r.json()["items"]


def _item(client, pending_id, **params):
    for item in _items(client, **params):
        if item["id"] == pending_id:
            return item
    raise AssertionError(f"pending id {pending_id} missing from the review list")


def _patch_payload(target="memory", old_text="make ship", content="make deploy", entry=ENTRY_A):
    return {"action": "patch", "target": target, "content": content,
            "old_text": old_text, "matched_entry": entry}


# --- GET /api/memory ---------------------------------------------------------


def test_status_reports_pending_count(client):
    assert client.get("/api/memory").json()["pending_count"] == 0
    _stage({"action": "add", "target": "memory", "content": "a new fact"})
    data = client.get("/api/memory").json()
    assert data["pending_count"] == 1
    assert isinstance(data["pending_count"], int)


# --- GET /api/memory/pending -------------------------------------------------


def test_pending_add_is_shown_as_the_whole_new_entry(client):
    rec = _stage({"action": "add", "target": "user", "content": "Prefers terse replies"})

    item = _item(client, rec["id"])
    assert item["origin"] == "background_review"
    assert item["target"] == "user" and item["action"] == "add"
    assert item["summary"] == "staged memory write"
    assert isinstance(item["created_at"], float)
    assert item["stale"] is False and item["unpinned"] is False
    (op,) = item["operations"]
    assert op == {"action": "add", "target": "user", "before": None,
                  "after": "Prefers terse replies", "old_text": None,
                  "new_text": "Prefers terse replies", "pinned": True, "stale": False}


def test_pending_patch_shows_before_and_after_entry_text(client):
    _seed(ENTRY_A)
    rec = _stage(_patch_payload())

    (op,) = _item(client, rec["id"])["operations"]
    assert op["before"] == ENTRY_A
    assert op["after"] == PATCHED_A
    assert op["old_text"] == "make ship" and op["new_text"] == "make deploy"
    assert op["pinned"] is True and op["stale"] is False


def test_pending_replace_shows_the_whole_entry_it_overwrites(client):
    _seed(ENTRY_A)
    rec = _stage({"action": "replace", "target": "memory", "content": "Deploys go through make deploy",
                  "old_text": "make ship", "matched_entry": ENTRY_A})

    item = _item(client, rec["id"])
    (op,) = item["operations"]
    assert item["action"] == "replace"
    assert op["before"] == ENTRY_A and op["after"] == "Deploys go through make deploy"
    assert op["old_text"] == "make ship" and op["new_text"] == "Deploys go through make deploy"
    assert op["pinned"] is True and op["stale"] is False


def test_pending_remove_names_the_entry_it_deletes(client):
    _seed(ENTRY_A, ENTRY_B)
    rec = _stage({"action": "remove", "target": "memory", "old_text": "Deploys",
                  "matched_entry": ENTRY_A})

    (op,) = _item(client, rec["id"])["operations"]
    assert op["before"] == ENTRY_A and op["after"] is None
    assert op["old_text"] == "Deploys" and op["new_text"] is None
    assert op["pinned"] is True and op["stale"] is False


def test_pending_batch_expands_every_operation(client):
    _seed(ENTRY_A, ENTRY_B)
    rec = _stage({"action": "batch", "target": "memory", "operations": [
        {"action": "remove", "old_text": "staging DB", "matched_entry": ENTRY_B},
        {"action": "patch", "old_text": "make ship", "content": "make deploy", "matched_entry": ENTRY_A},
        {"action": "add", "content": "Releases are cut on Fridays"},
    ]})

    item = _item(client, rec["id"])
    assert item["action"] == "batch" and len(item["operations"]) == 3
    assert item["stale"] is False and item["unpinned"] is False
    removed, patched, added = item["operations"]
    assert (removed["action"], removed["before"], removed["after"]) == ("remove", ENTRY_B, None)
    assert (patched["action"], patched["before"], patched["after"]) == ("patch", ENTRY_A, PATCHED_A)
    assert (added["action"], added["before"], added["after"]) == ("add", None, "Releases are cut on Fridays")
    assert all(op["target"] == "memory" for op in item["operations"])


def test_pending_item_is_stale_once_its_pinned_entry_changed_on_disk(client):
    _seed(ENTRY_A)
    rec = _stage(_patch_payload())
    _seed("A different rule replaced the reviewed one")

    item = _item(client, rec["id"])
    assert item["stale"] is True
    (op,) = item["operations"]
    assert op["stale"] is True and op["pinned"] is True
    assert op["before"] == ENTRY_A  # still names the entry the approver reviewed


def test_pending_legacy_record_without_a_pinned_entry_is_unpinned(client):
    _seed(ENTRY_A)
    rec = _stage({"action": "remove", "target": "memory", "old_text": "Deploys"})

    item = _item(client, rec["id"])
    assert item["unpinned"] is True and item["stale"] is False
    (op,) = item["operations"]
    assert op["pinned"] is False
    assert op["before"] == "Deploys"  # only the search span is known


def test_pending_legacy_payload_with_malformed_text_does_not_break_the_list(client):
    bad = _stage({"action": "add", "target": "memory", "content": ["tea"]})
    good = _stage({"action": "add", "target": "user", "content": "Prefers terse replies"})

    items = {item["id"]: item for item in _items(client)}
    assert set(items) == {bad["id"], good["id"]}
    assert items[good["id"]]["operations"][0]["after"] == "Prefers terse replies"
    assert items[bad["id"]]["operations"][0]["after"] == "tea"


# --- POST approve ------------------------------------------------------------


@pytest.mark.parametrize("target", ["memory", "user"])
def test_approve_applies_to_the_target_store_and_removes_the_pending_file(client, target):
    _seed(ENTRY_A, target=target)
    rec = _stage(_patch_payload(target=target))

    r = client.post(f"/api/memory/pending/{rec['id']}/approve")
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True, "applied": 1, "failed": [], "warnings": [], "remaining": 0}

    assert _memory_path(target=target).read_text(encoding="utf-8") == PATCHED_A
    assert not wa._pending_path(wa.MEMORY, rec["id"]).exists()
    assert _items(client) == []


def test_approve_all_applies_every_pending_write(client):
    _seed(ENTRY_A)
    first = _stage(_patch_payload())
    second = _stage({"action": "add", "target": "user", "content": "Prefers terse replies"})

    r = client.post("/api/memory/pending/ALL/approve")
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True, "applied": 2, "failed": [], "warnings": [], "remaining": 0}
    assert _memory_path(target="memory").read_text(encoding="utf-8") == PATCHED_A
    assert _memory_path(target="user").read_text(encoding="utf-8") == "Prefers terse replies"
    assert not wa._pending_path(wa.MEMORY, first["id"]).exists()
    assert not wa._pending_path(wa.MEMORY, second["id"]).exists()


def test_approve_all_with_ids_leaves_a_record_staged_since_review_pending(client):
    _seed(ENTRY_A)
    shown = _stage(_patch_payload())
    unseen = _stage({"action": "add", "target": "memory", "content": "Staged after review"})

    r = client.post("/api/memory/pending/all/approve", json={"ids": [shown["id"]]})
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True, "applied": 1, "failed": [], "warnings": [], "remaining": 1}
    assert _memory_path().read_text(encoding="utf-8") == PATCHED_A
    assert not wa._pending_path(wa.MEMORY, shown["id"]).exists()
    assert wa._pending_path(wa.MEMORY, unseen["id"]).exists()


def test_approve_refuses_a_stale_record_and_keeps_it_pending(client):
    _seed(ENTRY_A)
    rec = _stage(_patch_payload())
    _seed("A different rule replaced the reviewed one")

    r = client.post(f"/api/memory/pending/{rec['id']}/approve")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is False and body["applied"] == 0 and body["remaining"] == 1
    assert [f["id"] for f in body["failed"]] == [rec["id"]]
    assert "changed since it was staged" in body["failed"][0]["error"]
    assert _memory_path().read_text(encoding="utf-8") == "A different rule replaced the reviewed one"
    assert wa._pending_path(wa.MEMORY, rec["id"]).exists()


def test_approve_refuses_an_unpinned_legacy_record_and_keeps_it_pending(client):
    _seed(ENTRY_A)
    rec = _stage({"action": "remove", "target": "memory", "old_text": "Deploys"})

    body = client.post(f"/api/memory/pending/{rec['id']}/approve").json()
    assert body["ok"] is False and body["applied"] == 0 and body["remaining"] == 1
    assert "predates entry pinning" in body["failed"][0]["error"]
    assert _memory_path().read_text(encoding="utf-8") == ENTRY_A
    assert wa._pending_path(wa.MEMORY, rec["id"]).exists()


def test_approve_all_reports_the_failures_beside_the_applied_writes(client):
    _seed(ENTRY_A)
    stale = _stage(_patch_payload())
    _seed("A different rule replaced the reviewed one")
    _stage({"action": "add", "target": "memory", "content": "Releases are cut on Fridays"})

    body = client.post("/api/memory/pending/all/approve").json()
    assert body["ok"] is False and body["applied"] == 1 and body["remaining"] == 1
    assert [f["id"] for f in body["failed"]] == [stale["id"]]
    assert "Releases are cut on Fridays" in _memory_path().read_text(encoding="utf-8")
    assert wa._pending_path(wa.MEMORY, stale["id"]).exists()


def test_approve_rejects_unknown_and_malformed_ids(client):
    assert client.post("/api/memory/pending/deadbeef/approve").status_code == 404
    for bad in ("nope", "ABCDEF12", "1234567", "012345678"):
        r = client.post(f"/api/memory/pending/{bad}/approve")
        assert r.status_code == 400, (bad, r.text)
        assert r.json()["detail"] == "Invalid pending memory write id"


@pytest.mark.parametrize("verb", ["approve", "discard"])
def test_all_action_rejects_a_malformed_id_in_the_body(client, verb):
    r = client.post(f"/api/memory/pending/all/{verb}", json={"ids": ["bad"]})
    assert r.status_code == 400, r.text
    assert r.json()["detail"] == "Invalid pending memory write id"


# --- POST discard ------------------------------------------------------------


def test_discard_single_then_all(client):
    first = _stage({"action": "add", "target": "memory", "content": "one"})
    second = _stage({"action": "add", "target": "memory", "content": "two"})

    r = client.post(f"/api/memory/pending/{first['id']}/discard")
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True, "discarded": 1, "failed": [], "remaining": 1}
    assert not wa._pending_path(wa.MEMORY, first["id"]).exists()
    assert wa._pending_path(wa.MEMORY, second["id"]).exists()

    assert client.post("/api/memory/pending/ALL/discard").json() == {
        "ok": True, "discarded": 1, "failed": [], "remaining": 0}
    assert _items(client) == []


def test_discard_all_with_ids_leaves_a_record_staged_since_review_pending(client):
    shown = _stage({"action": "add", "target": "memory", "content": "shown"})
    unseen = _stage({"action": "add", "target": "memory", "content": "staged after review"})

    r = client.post("/api/memory/pending/all/discard", json={"ids": [shown["id"]]})
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True, "discarded": 1, "failed": [], "remaining": 1}
    assert not wa._pending_path(wa.MEMORY, shown["id"]).exists()
    assert wa._pending_path(wa.MEMORY, unseen["id"]).exists()


def test_discard_rejects_unknown_and_malformed_ids(client):
    assert client.post("/api/memory/pending/deadbeef/discard").status_code == 404
    for bad in ("nope", "ABCDEF12"):
        r = client.post(f"/api/memory/pending/{bad}/discard")
        assert r.status_code == 400, (bad, r.text)
        assert r.json()["detail"] == "Invalid pending memory write id"


# --- Profile scoping ---------------------------------------------------------


def test_pending_store_and_actions_are_scoped_to_the_requested_profile(client, profiles):
    _seed(ENTRY_A)
    launch_rec = _stage({"action": "add", "target": "memory", "content": "launch fact"})
    beta_rec = _stage_in(profiles["worker_beta"],
                         {"action": "add", "target": "memory", "content": "beta fact"})

    assert [item["id"] for item in _items(client)] == [launch_rec["id"]]
    beta_items = _items(client, profile="worker_beta")
    assert [item["id"] for item in beta_items] == [beta_rec["id"]]
    assert beta_items[0]["operations"][0]["after"] == "beta fact"

    r = client.post(f"/api/memory/pending/{beta_rec['id']}/approve", params={"profile": "worker_beta"})
    assert r.status_code == 200, r.text
    assert r.json()["applied"] == 1 and r.json()["remaining"] == 0

    beta_memory = _memory_path(home=profiles["worker_beta"]).read_text(encoding="utf-8")
    assert "beta fact" in beta_memory
    assert _memory_path().read_text(encoding="utf-8") == ENTRY_A
    assert [item["id"] for item in _items(client)] == [launch_rec["id"]]



def test_sequential_batch_patches_on_same_entry_are_not_marked_stale(client):
    from tools.memory_tool import _pin_matched_entries, load_on_disk_store

    _seed("Deploys go through make ship on staging")
    payload = {
        "action": "batch",
        "target": "memory",
        "operations": [
            {"action": "patch", "old_text": "make ship", "content": "make deploy"},
            {"action": "patch", "old_text": "on staging", "content": "on prod"},
        ],
    }
    assert _pin_matched_entries(load_on_disk_store(), payload) is None
    rec = _stage(payload)

    items = _items(client)
    assert len(items) == 1 and items[0]["id"] == rec["id"]
    assert items[0]["stale"] is False
    assert [op["stale"] for op in items[0]["operations"]] == [False, False]
    assert items[0]["operations"][0]["after"] == "Deploys go through make deploy on staging"
    assert items[0]["operations"][1]["before"] == "Deploys go through make deploy on staging"
    assert items[0]["operations"][1]["after"] == "Deploys go through make deploy on prod"

    r = client.post(f"/api/memory/pending/{rec['id']}/approve")
    assert r.status_code == 200 and r.json()["ok"] is True
    assert _memory_path().read_text(encoding="utf-8") == "Deploys go through make deploy on prod"


def test_patch_preview_uses_overlapping_span_count(client):
    _seed("Build id 1000")
    _stage({
        "action": "patch",
        "target": "memory",
        "old_text": "00",
        "content": "99",
        "matched_entry": "Build id 1000",
    })
    op = _items(client)[0]["operations"][0]
    assert op["after"] == "Build id 1000"  # ambiguous overlapping '00' in '1000' -> not spliced


def test_approve_and_discard_refuse_unnamed_profile_under_multiplex(client, monkeypatch):
    monkeypatch.setattr("agent.secret_scope.is_multiplex_active", lambda: True)
    rec = _stage({"action": "add", "target": "memory", "content": "multiplex guard"})

    for verb in ("approve", "discard"):
        r = client.post(f"/api/memory/pending/{rec['id']}/{verb}")
        assert r.status_code == 400, (verb, r.text)
        assert "profile" in r.json()["detail"].lower()



def test_discard_reports_failure_when_pending_file_cannot_be_removed(client, monkeypatch):
    first = _stage({"action": "add", "target": "memory", "content": "one"})
    second = _stage({"action": "add", "target": "memory", "content": "two"})
    monkeypatch.setattr(wa, "discard_pending", lambda _sub, pid: pid == first["id"])

    body = client.post("/api/memory/pending/all/discard", json={"ids": [first["id"], second["id"]]}).json()
    assert body["ok"] is False
    assert body["discarded"] == 1
    assert [f["id"] for f in body["failed"]] == [second["id"]]


def test_approve_warns_when_applied_entry_cannot_be_cleared_from_queue(client, monkeypatch):
    rec = _stage({"action": "add", "target": "memory", "content": "persisted fact"})
    monkeypatch.setattr(wa, "discard_pending", lambda _sub, _pid: False)

    body = client.post(f"/api/memory/pending/{rec['id']}/approve").json()
    assert body["ok"] is True
    assert body["applied"] == 1
    assert len(body["warnings"]) == 1 and rec["id"] in body["warnings"][0]
    assert "persisted fact" in _memory_path().read_text(encoding="utf-8")


def test_lone_surrogate_in_pending_record_does_not_break_json_serialization(client):
    rec = _stage({"action": "add", "target": "memory", "content": "bad \ud800 surrogate"})
    valid = _stage({"action": "add", "target": "memory", "content": "clean entry"})

    r = client.get("/api/memory/pending")
    assert r.status_code == 200, r.text
    items = r.json()["items"]
    assert [item["id"] for item in items] == [rec["id"], valid["id"]]
    assert items[0]["operations"][0]["after"] == "bad ? surrogate"
    assert items[1]["operations"][0]["after"] == "clean entry"

# --- /memory pending display -------------------------------------------------


def test_matched_entries_uses_clean_action_verbs():
    from hermes_cli.write_approval_commands import _matched_entries

    payload = {"action": "batch", "target": "memory", "operations": [
        {"action": "patch", "old_text": "a", "content": "b", "matched_entry": "entry a"},
        {"action": "replace", "old_text": "c", "content": "d", "matched_entry": "entry c"},
        {"action": "remove", "old_text": "e", "matched_entry": "entry e"},
    ]}

    lines = _matched_entries(payload)
    assert lines == ["patches entry: entry a", "replaces entry: entry c", "removes entry: entry e"]
    assert not any("patchs" in line for line in lines)
    assert _matched_entries({"action": "patch", "old_text": "a", "content": "b",
                             "matched_entry": "entry a"}) == ["patches entry: entry a"]


# --- local review targets (memory.local_review_targets) -----------------------


def test_approve_honours_local_review_targets_when_builtin_memory_is_disabled(client):
    """The desktop dialog applies the same local review policy as /memory approve."""
    config = _home() / "config.yaml"
    config.write_text(json.dumps({"memory": {
        "memory_enabled": False, "user_profile_enabled": False, "local_review_targets": ["user"]}}),
        encoding="utf-8")
    user_rec = _stage({"action": "add", "target": "user", "content": "Prefers terse replies"})
    memory_rec = _stage({"action": "add", "target": "memory", "content": "Deploys go through make ship"})

    r = client.post(f"/api/memory/pending/{user_rec['id']}/approve")
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True, "applied": 1, "failed": [], "warnings": [], "remaining": 1}
    assert _memory_path(target="user").read_text(encoding="utf-8") == "Prefers terse replies"

    r = client.post(f"/api/memory/pending/{memory_rec['id']}/approve")
    body = r.json()
    assert body["ok"] is False and body["applied"] == 0, body
    assert [f["id"] for f in body["failed"]] == [memory_rec["id"]]
    assert "disabled" in body["failed"][0]["error"]
    assert wa.get_pending(wa.MEMORY, memory_rec["id"])
    assert not _memory_path(target="memory").exists()

    # An empty list revokes local approval for the target again.
    config.write_text(json.dumps({"memory": {
        "memory_enabled": False, "user_profile_enabled": False, "local_review_targets": []}}),
        encoding="utf-8")
    revoked = _stage({"action": "add", "target": "user", "content": "Revoked approval stays staged"})
    body = client.post(f"/api/memory/pending/{revoked['id']}/approve").json()
    assert body["ok"] is False and body["applied"] == 0, body
    assert wa.get_pending(wa.MEMORY, revoked["id"])
    assert "Revoked approval" not in _memory_path(target="user").read_text(encoding="utf-8")
