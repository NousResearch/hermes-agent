"""Verify attribution of commit statuses to an app-pinned requirement.

Exercise the native completion boundary with real SQLite and synthetic GitHub
responses. A matching creator name, URL or isRequired flag is not app attribution.
"""
from __future__ import annotations

import json

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_pr_acceptance as acceptance
from hermes_cli.kanban_db_connect import connect


@pytest.fixture
def status_api(monkeypatch):
    head = "a" * 40
    state = {"head": head, "status_state": "success", "runs": [], "verified": False}
    creator = {"login": "trusted-app[bot]", "type": "Bot", "id": 1700,
               "node_id": "BOT_1700", "html_url": "https://github.com/apps/trusted-app"}
    state["creator"] = creator
    state["app"] = {"id": 17, "slug": "trusted-app", "html_url": "https://github.com/apps/trusted-app"}
    state["bot"] = dict(creator)

    def api(endpoint, *, query=None, paginate=False, profile_home=None):
        if endpoint == "graphql":
            return {"data": {"repository": {"pullRequest": {
                "headRefOid": head, "baseRefName": "main", "state": "MERGED",
                "baseRef": {"branchProtectionRule": {"requiredStatusChecks": [
                    {"context": "required", "app": {"databaseId": 17}},
                ]}},
            }}}}
        if "/rules/branches/" in endpoint:
            return [[]]
        if "/check-runs" in endpoint:
            return [{"total_count": len(state["runs"]), "check_runs": state["runs"]}]
        if "/statuses" in endpoint:
            return [[*state.get("extra_statuses", []), {
                "id": 42, "context": "required", "state": state["status_state"],
                "creator": state["creator"] if state["verified"] else {"login": "trusted-app[bot]", "type": "Bot", "id": 1700},
                "target_url": "https://github.com/acme/repo/actions/runs/42",
                "isRequired": True, **state.get("status_fields", {}),
            }]]
        if endpoint in state.get("errors", []):
            raise OSError("lookup unavailable")
        if endpoint == "apps/other":
            return {"id": 18, "slug": "other", "html_url": "https://github.com/apps/other"}
        if endpoint == "apps/trusted-app":
            return state["app"]
        if endpoint == "users/trusted-app%5Bbot%5D":
            return state["bot"]
        if "/pulls/" in endpoint:
            return {"head": {"sha": state["head"]}, "base": {"ref": "main"},
                    "state": "closed", "merged": True}
        raise AssertionError(f"Unexpected GitHub endpoint: {endpoint}")

    monkeypatch.setattr(acceptance, "_api", api)
    return state


@pytest.mark.parametrize("status_state", ["success", "pending", "failure", "error"])
def test_pinned_status_retains_evidence_without_claiming_app_attribution(status_api, status_state):
    status_api["status_state"] = status_state
    kb.init_db()
    with connect() as conn:
        tid = kb.create_task(conn, title="Publish", completion_contract="acme/repo")
        owner = kb.claim_task(conn, tid)
        assert owner is not None
        assert not kb.complete_task(
            conn, tid, result="merged", expected_run_id=owner.current_run_id,
            metadata={"published_pr": "https://github.com/acme/repo/pull/7"},
        )
        task = kb.get_task(conn, tid)
        assert task is not None
        assert task.status == "running"
        assert task.current_run_id == owner.current_run_id
        receipt = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'",
            (tid,),
        ).fetchone()[0])
        assert receipt["classification"] == "unverifiable_app"
        assert receipt["ok"] is False
        assert receipt["checks"][0] == {
            "name": "required", "id": 42,
            "url": "https://github.com/acme/repo/actions/runs/42",
            "head_sha": "a" * 40, "classification": "unverifiable_app",
            "conclusion": status_state, "required_app_id": 17,
        }
        assert "originating GitHub App ID" in receipt["detail"]
        assert task.last_failure_error is not None
        assert "unverifiable_app" in task.last_failure_error
        assert "source pin" in receipt["recovery"]


@pytest.mark.parametrize("app_id", [17, 18])
def test_only_matching_check_run_proves_pinned_app(status_api, app_id):
    status_api["runs"] = [{
        "id": 99, "name": "required", "head_sha": "a" * 40,
        "app": {"id": app_id}, "status": "completed", "conclusion": "success",
        "html_url": "https://github.com/acme/repo/actions/runs/99",
    }]
    receipt = acceptance.collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7")
    assert receipt["ok"] is (app_id == 17)
    assert receipt["classification"] == ("success" if app_id == 17 else "unverifiable_app")
    status_api["head"] = "b" * 40
    raced = acceptance.collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7")
    assert raced["ok"] is False
    assert raced["classification"] == "stale"


def test_current_successful_status_with_github_app_bot_identity_is_accepted(status_api):
    status_api["verified"] = True
    receipt = acceptance.collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7")
    assert receipt["ok"] is True
    assert receipt["classification"] == "success"
    assert receipt["checks"][0]["id"] == 42
    assert receipt["checks"][0]["attribution"] == {"method": "github_app_bot", "app_id": 17, "creator_id": 1700}


@pytest.mark.parametrize("identity", ["creator", "bot"])
@pytest.mark.parametrize("url", [None, "https://github.com/apps/other"])
def test_missing_or_conflicting_identity_url_is_not_attributed(status_api, identity, url):
    status_api["verified"] = True
    if url is None:
        del status_api[identity]["html_url"]
    else:
        status_api[identity]["html_url"] = url
    receipt = acceptance.collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7")
    assert receipt["classification"] == "unverifiable_app"



@pytest.mark.parametrize("field", ["app", "performed_via_github_app"])
@pytest.mark.parametrize("source", [{"id": 18}, {"id": True}, None])
def test_conflicting_explicit_status_source_blocks_bot_fallback(status_api, field, source):
    status_api.update(verified=True, status_fields={field: source})
    receipt = acceptance.collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7")
    assert receipt["classification"] == "unverifiable_app"

def test_conflicting_check_run_source_blocks_bot_fallback(status_api):
    status_api["verified"] = True
    status_api["runs"] = [{"id": 99, "name": "required", "app": {"id": 18},
                           "status": "completed", "conclusion": "success"}]
    receipt = acceptance.collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7")
    assert receipt["classification"] == "unverifiable_app"


@pytest.mark.parametrize("field,value", [
    ("type", "User"), ("id", 1701), ("id", True), ("node_id", "OTHER"),
    ("node_id", ""), ("login", "other[bot]"),
])
def test_mismatched_creator_is_not_attributed(status_api, field, value):
    status_api["verified"] = True
    status_api["creator"][field] = value
    receipt = acceptance.collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7")
    assert receipt["classification"] == "unverifiable_app"
    assert not receipt["ok"]


@pytest.mark.parametrize("field,value", [
    ("id", 18), ("id", True), ("slug", "other"),
    ("html_url", "https://example.com/apps/trusted-app"),
])
def test_mismatched_app_is_not_attributed(status_api, field, value):
    status_api["verified"] = True
    status_api["app"][field] = value
    receipt = acceptance.collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7")
    assert receipt["classification"] == "unverifiable_app"
    assert not receipt["ok"]


@pytest.mark.parametrize("state", ["pending", "failure", "error"])
def test_nonsuccessful_attributed_status_does_not_pass(status_api, state):
    status_api.update(verified=True, status_state=state)
    receipt = acceptance.collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7")
    assert not receipt["ok"]
    assert receipt["classification"] == "unverifiable_app"


def test_newer_pending_status_supersedes_older_success(status_api):
    status_api["verified"] = True
    status_api["extra_statuses"] = [{"id": 43, "context": "required", "state": "pending",
                                    "creator": status_api["creator"]}]
    receipt = acceptance.collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7")
    assert not receipt["ok"]
    assert receipt["classification"] == "unverifiable_app"
    assert receipt["checks"][0]["id"] == 43


def test_verified_status_is_rejected_if_head_changes(status_api):
    status_api.update(verified=True, head="b" * 40)
    receipt = acceptance.collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7")
    assert not receipt["ok"]
    assert receipt["classification"] == "stale"


@pytest.mark.parametrize("field,value", [
    ("type", "User"), ("id", 1701), ("id", True), ("node_id", "OTHER"),
    ("login", "other[bot]"),
])
def test_mismatched_canonical_bot_is_not_attributed(status_api, field, value):
    status_api["verified"] = True
    status_api["bot"][field] = value
    receipt = acceptance.collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7")
    assert receipt["classification"] == "unverifiable_app"


@pytest.mark.parametrize("endpoint", ["apps/trusted-app", "users/trusted-app%5Bbot%5D"])
def test_identity_lookup_errors_preserve_unverifiable_diagnostic(status_api, endpoint):
    status_api.update(verified=True, errors=[endpoint])
    receipt = acceptance.collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7")
    assert receipt["classification"] == "unverifiable_app"
    assert receipt["checks"][0]["id"] == 42


@pytest.mark.parametrize("login", ["../trusted-app[bot]", "trusted-app%2fother[bot]", "Trusted-app[bot]", "-bad[bot]"])
def test_invalid_slug_is_not_used_as_an_api_path(status_api, login):
    status_api["verified"] = True
    status_api["creator"]["login"] = login
    receipt = acceptance.collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7")
    assert receipt["classification"] == "unverifiable_app"
