"""PR acceptance lifecycle invariants with real SQLite and a local GitHub HTTP contract."""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect

PR = "https://github.com/acme/repo/pull/7"
BILLING = ("The job was not started because recent account payments have failed or your spending "
           "limit needs to be increased. Please check the 'Billing & plans' section in your settings")
NO_HOSTED_RUNNER = "The job was not acquired by Runner of type hosted even after multiple attempts"


@pytest.fixture
def github(tmp_path, monkeypatch):
    state = {"conclusion": "success", "head": "a" * 40, "reads": 0, "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"].append(self.path)
            sha = state["head"]
            for segment, error in state.get("read_errors", {}).items():
                if segment in self.path:
                    self.send_error(*error)
                    return
            if self.path.startswith("/repos/acme/repo/contents/.github/peak-ci-review-families.json"):
                # Trusted base policy read; fail-closed in production when absent.
                value = state.get("family_policy", {
                    "families": {
                        "10": "implementer-family",
                        "20": "reviewer-family",
                    }
                })
            elif self.path == "/graphql":
                contexts = [("required", 15368)] if not state.get("no_required") else []
                if state.get("second_required"):
                    contexts.append(("second", 15368))
                value = {"data": {"repository": {"pullRequest": {
                    "headRefOid": sha, "baseRefName": "main", "state": "MERGED" if state.get("merged") else "OPEN",
                    "baseRef": {"branchProtectionRule": {"requiredStatusChecks": [
                        {"context": name, "app": {"databaseId": app_id}} for name, app_id in contexts]}}}}}}
            elif "/rules/branches/" in self.path:
                value = [[]]
            elif self.path.endswith(("/check-runs/42/annotations?per_page=100",
                                     "/check-runs/43/annotations?per_page=100")):
                value = [state.get("annotations", [{"path": ".github", "annotation_level": "failure",
                                                    "message": BILLING}])]
            elif self.path in {"/repos/acme/repo/actions/jobs/42", "/repos/acme/repo/actions/jobs/43"}:
                job_id = int(self.path.rsplit("/", 1)[1])
                value = {"id": job_id, "run_id": 23, "head_sha": state.get("job_sha", sha),
                         "name": "required" if job_id == 42 else "second",
                         "status": "completed", "conclusion": state["conclusion"],
                         "runner_id": state.get("runner_id", 0),
                         "runner_name": "", "steps": state.get("steps", []),
                         "check_run_url": f"https://api.github.com/repos/acme/repo/check-runs/{job_id}"}
            elif self.path == "/repos/acme/repo/actions/jobs/41":
                value = {"id": 41, "run_id": 23, "head_sha": sha, "name": "required", "status": "completed",
                         "conclusion": "failure", "runner_id": 99, "runner_name": "runner",
                         "steps": [{"name": "Tests", "conclusion": "failure"}],
                         "check_run_url": "https://api.github.com/repos/acme/repo/check-runs/41"}
            elif "/check-runs" in self.path:
                run = {"id": 42, "name": "required", "head_sha": sha,
                       "app": {"id": 15368}, "status": "in_progress" if state["conclusion"] == "pending" else "completed", "conclusion": state["conclusion"],
                       "html_url": "https://github.com/acme/repo/actions/runs/42"}
                if state.get("stale"):
                    run["head_sha"] = "b" * 40
                if state.get("actions"):
                    run["app"]["slug"] = "github-actions"
                    run["details_url"] = "https://github.com/acme/repo/actions/runs/23/job/42"
                    run["output"] = {"annotations_count": 1}
                runs = [] if state.get("missing") else [run]
                if state.get("second_required"):
                    runs.append({**run, "id": 43, "name": "second",
                                 "conclusion": state.get("second_conclusion", "pending"),
                                 "details_url": "https://github.com/acme/repo/actions/runs/23/job/43"})
                if "filter=all" in self.path:
                    runs += state.get("history", [])
                value = [{"total_count": 100 + len(runs), "check_runs": [
                    {**run, "id": 1000 + i, "name": "optional", "conclusion": "skipped"}
                    for i in range(100)]}, {"total_count": 100 + len(runs), "check_runs": runs}]
                if state.get("race"):
                    state["race"]()
                if state.get("head_change"):
                    state["head"] = "b" * 40
            elif "/statuses" in self.path:
                value = [[]]
            elif self.path == "/repos/acme/repo/pulls/7/reviews?per_page=100":
                value = [state.get("reviews", [{"id": 5, "user": {"id": 20}, "state": "APPROVED",
                                                "commit_id": sha}])]
            elif "/pulls/" in self.path:
                value = {"head": {"sha": sha}, "base": {"ref": "main", "sha": "c" * 40,
                         "repo": {"default_branch": state.get("default_branch", "main")}},
                         "user": {"id": 10},
                         "state": "closed" if state.get("merged") else "open",
                         "merged": bool(state.get("merged"))}
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(value).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    shim = tmp_path / "bin"
    shim.mkdir()
    gh = shim / "gh"
    gh.write_text(f"#!{sys.executable}\nimport sys,urllib.request\n"
                  f"u='http://127.0.0.1:{server.server_port}/'+sys.argv[2]\n"
                  "try:\n    print(urllib.request.urlopen(u).read().decode())\n"
                  "except urllib.error.HTTPError as exc:\n"
                  "    sys.exit(f'HTTP {exc.code} {exc.reason}')\n")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(shim) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    kb.init_db()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.platforms("linux")
def test_pr_completion_requires_current_required_evidence(github):
    with connect() as conn:
        for conclusion in ("failure", "pending", "cancelled", "timed_out", "action_required", "neutral", "skipped", None, "success"):
            github.update(conclusion=conclusion, head="a" * 40)
            tid = kb.create_task(conn, title="Publish", completion_contract="acme/repo")
            ok = kb.complete_task(conn, tid, result="done", metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
            assert ok is (conclusion == "success")
            task = kb.get_task(conn, tid)
            assert (task.status == "done") is ok
            receipts = [json.loads(r[0]) for r in conn.execute(
                "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,))]
            assert receipts and receipts[-1]["head_sha"] == "a" * 40
            if not ok:
                assert task.status in {"running", "ready", "blocked", "review"}
                assert "retry" in receipts[-1]["recovery"]
                assert receipts[-1]["checks"][0]["id"] == 42
        for fault in ("missing", "stale", "head_change"):
            github.update(conclusion="success", head="a" * 40)
            github[fault] = True
            tid = kb.create_task(conn, title=fault, completion_contract="acme/repo")
            assert not kb.complete_task(conn, tid, result="done", metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
            assert kb.get_task(conn, tid).status != "done"
            github.pop(fault)
        # Omission and a sibling repository cannot downgrade the stored declaration.
        tid = kb.create_task(conn, title="publish", completion_contract="acme/repo")
        assert not kb.complete_task(conn, tid, summary="local green")
        assert not kb.complete_task(conn, tid, result="done", metadata={"published_pr": "https://github.com/other/repo/pull/7"})
        before = len(github["requests"])
        local = kb.create_task(conn, title="local", completion_contract="local-only")
        assert kb.complete_task(conn, local, summary="https://github.com/acme/repo/pull/7 is background context")
        assert len(github["requests"]) == before


@pytest.mark.platforms("linux")
def test_acceptance_receipts_and_terminal_write_share_run_ownership(github):
    with connect() as conn:
        for conclusion in ("success", "failure"):
            tid = kb.create_task(conn, title="race", completion_contract="acme/repo")
            owner = kb.claim_task(conn, tid)
            run_id = owner.current_run_id
            def reclaim():
                with connect() as rival:
                    assert kb.block_task(rival, tid, reason="Reassigned during acceptance")
                    assert kb.unblock_task(rival, tid)
                    github["replacement"] = kb.claim_task(rival, tid).current_run_id
            github.update(conclusion=conclusion, race=reclaim)
            assert not kb.complete_task(conn, tid, result="done", expected_run_id=run_id,
                metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
            assert kb.get_task(conn, tid).current_run_id == github["replacement"]
            assert github["replacement"] != run_id
            assert kb.get_task(conn, tid).status != "done"
            assert conn.execute("SELECT count(*) FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0] == 0
            github.pop("race")




def _complete_with_local_evidence(github, evidence=None):
    github.update(conclusion=github.get("actions_conclusion", "failure"), actions=True)
    if evidence is None:
        evidence = {"head_sha": github["head"], "checks": {"required": {
            "command": "python -m pytest -q", "passed": 133, "output_sha256": "1" * 64}}}
    with connect() as conn:
        tid = kb.create_task(conn, title="Offline verification", completion_contract=PR)
        ok = kb.complete_task(conn, tid, result="done", metadata={"published_pr": PR, "local_ci_evidence": evidence})
        assert (kb.get_task(conn, tid).status == "done") is ok
        receipt = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0])
    return ok, receipt, evidence


@pytest.mark.platforms("linux")
def test_merged_infra_dead_completes_with_exact_local_evidence(github):
    github["merged"] = True
    ok, receipt, evidence = _complete_with_local_evidence(github)
    assert ok
    assert receipt["classification"] == "ci_unavailable"
    assert receipt["checks"][0]["conclusion"] == "failure"
    assert receipt["checks"][0]["classification"] == "ci_unavailable"
    assert receipt["checks"][0]["actions_job"] == {
        "run_id": 23, "job_id": 42, "runner_id": 0, "executed_steps": 0,
    }
    assert receipt["local_ci_evidence"] == evidence


@pytest.mark.platforms("linux")
def test_hosted_runner_capacity_cancellation_is_distinct_from_a_verdict(github):
    github.update(merged=True, actions_conclusion="cancelled", annotations=[
        {"path": ".github", "annotation_level": "failure", "message": NO_HOSTED_RUNNER}])
    ok, receipt, _ = _complete_with_local_evidence(github)
    assert ok and receipt["classification"] == "ci_unavailable"
    assert receipt["checks"][0]["reason"] == "no_hosted_runner"
    assert receipt["checks"][0]["conclusion"] == "cancelled"


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("fault", [
    {"steps": [{"name": "Tests", "status": "completed", "conclusion": "failure"}]},
    {"runner_id": 99},
    {"annotations": [{"path": ".github", "annotation_level": "failure", "message": "Invalid workflow"}]},
    {"job_sha": "b" * 40},
    {"history": [{"id": 41, "name": "required", "head_sha": "a" * 40,
                  "app": {"id": 15368, "slug": "github-actions"}, "status": "completed", "conclusion": "failure",
                  "details_url": "https://github.com/acme/repo/actions/runs/23/job/41"}]},
])
def test_code_failure_or_unverifiable_outage_never_completes(github, fault):
    github.update(merged=True, **fault)
    ok, receipt, _ = _complete_with_local_evidence(github)
    assert not ok
    assert receipt["classification"] == "failure"


@pytest.mark.platforms("linux")
def test_unavailable_does_not_waive_another_required_context(github):
    github.update(merged=True, second_required=True)
    ok, receipt, _ = _complete_with_local_evidence(github)
    assert not ok
    assert [c["classification"] for c in receipt["checks"]] == ["failure", "pending"]


@pytest.mark.platforms("linux")
def test_all_unavailable_required_contexts_need_separate_local_evidence(github):
    github.update(merged=True, second_required=True, second_conclusion="failure")
    ok, receipt, evidence = _complete_with_local_evidence(github)
    assert not ok and receipt["classification"] == "ci_unavailable"
    evidence["checks"]["second"] = {"command": "python scripts/check", "passed": 4, "output_sha256": "2" * 64}
    ok, receipt, _ = _complete_with_local_evidence(github, evidence)
    assert ok and receipt["classification"] == "ci_unavailable"
    assert [c["name"] for c in receipt["checks"]] == ["required", "second"]


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("segment,error", [
    ("/rules/branches/", (401, "Bad credentials")),
    ("/rules/branches/", (403, "Resource not accessible by integration")),
    ("/rules/branches/", (404, "Not Found")),
    ("/actions/jobs/", (403, "Resource not accessible by integration")),
])
def test_local_evidence_cannot_waive_a_denied_github_read(github, segment, error):
    github.update(merged=True, read_errors={segment: error})
    ok, receipt, _ = _complete_with_local_evidence(github)
    assert not ok and receipt["classification"] == "auth"
    assert "local_ci_evidence" not in receipt
    if segment == "/rules/branches/":
        assert not any("/check-runs" in req for req in github["requests"])


PLAN_GATE = "Upgrade to GitHub Pro or make this repository public to enable this feature."


@pytest.mark.platforms("linux")
def test_rules_plan_gate_is_forgiven_and_graphql_required_set_applies(github):
    """A 403 carrying GitHub's plan-gate body on the rules endpoint is not a
    login failure: the GraphQL-derived required set still gates completion."""
    github.update(conclusion="success", head="a" * 40,
                  read_errors={"/rules/branches/": (403, PLAN_GATE)})
    with connect() as conn:
        tid = kb.create_task(conn, title="Plan gate", completion_contract="acme/repo")
        assert kb.complete_task(conn, tid, result="done",
                                metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
        receipt = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0])
    assert receipt["ok"] and receipt["classification"] == "success"
    assert receipt["required"] == [{"context": "required", "app_id": 15368}]


@pytest.mark.platforms("linux")
def test_rules_plan_gate_does_not_mask_a_code_failure(github):
    github.update(conclusion="failure", head="a" * 40,
                  read_errors={"/rules/branches/": (403, PLAN_GATE)})
    with connect() as conn:
        tid = kb.create_task(conn, title="Plan gate failure", completion_contract="acme/repo")
        assert not kb.complete_task(conn, tid, result="done",
                                    metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
        receipt = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0])
    assert receipt["classification"] == "failure"


_USE_DEFAULT_EVIDENCE = object()


def _complete_with_no_required(github, evidence=_USE_DEFAULT_EVIDENCE):
    github.update(no_required=True)
    if evidence is _USE_DEFAULT_EVIDENCE:
        evidence = {"head_sha": github["head"], "checks": {"local-verification": {
            "command": "python -m pytest -q", "passed": 133, "output_sha256": "4" * 64}}}
    with connect() as conn:
        tid = kb.create_task(conn, title="No required checks", completion_contract=PR)
        metadata: dict = {"published_pr": PR}
        if evidence is not None:
            metadata["local_ci_evidence"] = evidence
        ok = kb.complete_task(conn, tid, result="done", metadata=metadata)
        assert (kb.get_task(conn, tid).status == "done") is ok
        receipt = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0])
    return ok, receipt


@pytest.mark.platforms("linux")
def test_empty_required_with_accept_and_evidence_completes_distinct(github):
    ok, receipt = _complete_with_no_required(github)
    assert ok
    assert receipt["classification"] == "no_required_checks"
    assert receipt["classification"] not in {"success", "ci_unavailable"}
    assert receipt["required"] == []
    assert receipt["acceptance_basis"]["kind"] == "independent_accept"
    assert receipt["acceptance_basis"]["review_id"] == 5
    assert receipt["local_ci_evidence"] == {"head_sha": "a" * 40, "checks": {"local-verification": {
        "command": "python -m pytest -q", "passed": 133, "output_sha256": "4" * 64}}}


@pytest.mark.platforms("linux")
def test_empty_required_merged_basis_completes_distinct(github):
    github["merged"] = True
    ok, receipt = _complete_with_no_required(github)
    assert ok
    assert receipt["classification"] == "no_required_checks"
    assert receipt["acceptance_basis"] == {"kind": "merged"}


@pytest.mark.platforms("linux")
def test_empty_required_without_basis_refuses(github):
    github["reviews"] = [{"id": 5, "user": {"id": 20}, "state": "DISMISSED",
                          "commit_id": github["head"]}]
    ok, receipt = _complete_with_no_required(github)
    assert not ok
    assert receipt["classification"] == "missing"
    assert "acceptance_basis" not in receipt and "local_ci_evidence" not in receipt


@pytest.mark.platforms("linux")
def test_empty_required_without_evidence_refuses(github):
    ok, receipt = _complete_with_no_required(github, evidence=None)
    assert not ok
    assert receipt["classification"] == "missing"
    assert "acceptance_basis" not in receipt and "local_ci_evidence" not in receipt


@pytest.mark.platforms("linux")
def test_empty_required_with_vacuous_evidence_refuses(github):
    """checks:{} records no verification, so it refuses exactly like a missing receipt."""
    ok, receipt = _complete_with_no_required(github, {"head_sha": github["head"], "checks": {}})
    assert not ok
    assert receipt["classification"] == "missing"
    assert receipt["detail"] == ("No repository-required checks are configured; explicitly use a "
                                 "local-only contract for non-CI tasks.")
    assert "acceptance_basis" not in receipt and "local_ci_evidence" not in receipt


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("bad_check", [
    {"command": "   ", "passed": 3, "output_sha256": "4" * 64},
    {"command": "python -m pytest -q", "passed": 0, "output_sha256": "4" * 64},
    {"command": "python -m pytest -q", "passed": 3, "output_sha256": "not-a-digest"},
])
def test_empty_required_with_malformed_entry_refuses(github, bad_check):
    ok, receipt = _complete_with_no_required(
        github, {"head_sha": github["head"], "checks": {"local-verification": bad_check}})
    assert not ok
    assert receipt["classification"] == "missing"
    assert "acceptance_basis" not in receipt and "local_ci_evidence" not in receipt


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("fault", ["self", "stale", "nondefault_base"])
def test_empty_required_rejects_ineligible_review_basis(github, fault):
    """Self, stale-commit, and non-default-base reviews are not an independent
    ACCEPT basis on the empty-required path: each refuses with the missing receipt."""
    review = {"id": 5, "user": {"id": 20}, "state": "APPROVED", "commit_id": github["head"]}
    github["reviews"] = [review]
    if fault == "self":
        review["user"]["id"] = 10
    elif fault == "stale":
        review["commit_id"] = "b" * 40
    elif fault == "nondefault_base":
        github["default_branch"] = "another-branch"
    ok, receipt = _complete_with_no_required(github)
    assert not ok
    assert receipt["classification"] == "missing"
    assert "acceptance_basis" not in receipt and "local_ci_evidence" not in receipt


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("evidence", [
    {}, {"head_sha": "b" * 40}, {"head_sha": "a" * 40, "checks": {}},
    {"head_sha": "a" * 40, "checks": {"required": {"command": "pytest", "passed": True, "output_sha256": "1" * 64}}},
    {"head_sha": "a" * 40, "checks": {"required": {"command": "pytest", "passed": 12, "output_sha256": "missing"}}},
])
def test_infra_dead_requires_complete_local_evidence(github, evidence):
    github["merged"] = True
    ok, receipt, _ = _complete_with_local_evidence(github, evidence)
    assert not ok
    assert receipt["classification"] == "ci_unavailable"
    assert "local_ci_evidence" not in receipt


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("fault", [None, "self", "stale", "withdrawn", "changes_requested", "nondefault_base"])
def test_open_infra_dead_requires_independent_exact_head_accept(github, fault):
    review = {"id": 5, "user": {"id": 20}, "state": "APPROVED", "commit_id": github["head"]}
    github["reviews"] = [review]
    if fault == "self":
        review["user"]["id"] = 10
    elif fault == "stale":
        review["commit_id"] = "b" * 40
    elif fault == "withdrawn":
        review["state"] = "DISMISSED"
    elif fault == "changes_requested":
        github["reviews"].append({**review, "id": 6, "state": "CHANGES_REQUESTED"})
    elif fault == "nondefault_base":
        github["default_branch"] = "another-branch"
    ok, receipt, _ = _complete_with_local_evidence(github)
    assert ok is (fault is None)
    if ok:
        assert receipt["acceptance_basis"]["review_id"] == 5
# --- #122689: acceptance must read the repo as the ASSIGNEE profile's gh login ---

@pytest.mark.platforms("posix")
def test_acceptance_runs_gh_as_the_assignee_profile(tmp_path, monkeypatch):
    """The gh child env carries the assignee's own GH credentials (its .env),
    never the ambient/launch residue, and an invisible repo is classified
    `auth` naming the repository — not a retryable `infra` failure."""
    from pathlib import Path

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text("GH_TOKEN=b-token\nBWS_ACCESS_TOKEN=b-vault\n"
                                        "OP_SERVICE_ACCOUNT_TOKEN=b-op\n", encoding="utf-8")
    # Ambient residue that must NOT decide the login.
    monkeypatch.setenv("GH_TOKEN", "launch-token")
    monkeypatch.setenv("GH_CONFIG_DIR", "/nonexistent/launch/gh")

    env_dump = tmp_path / "gh_env.json"
    shim = tmp_path / "bin"
    shim.mkdir()
    gh = shim / "gh"
    gh.write_text(f"#!{sys.executable}\nimport json, os\n"
                  f"json.dump(dict(os.environ), open({str(env_dump)!r}, 'w'))\n"
                  "print(json.dumps({'data': {'repository': None}}))\n")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(shim) + os.pathsep + os.environ["PATH"])
    kb.init_db()
    with connect() as conn:
        tid = kb.create_task(conn, title="as-b", completion_contract="acme/repo", assignee="b")
        assert not kb.complete_task(conn, tid, result="done",
                                    metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
        assert kb.get_task(conn, tid).status != "done"
        receipts = [json.loads(r[0]) for r in conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,))]
        assert receipts[-1]["classification"] == "auth"
        assert "acme/repo" in receipts[-1]["detail"]
    captured = json.loads(env_dump.read_text())
    assert captured["GH_TOKEN"] == "b-token"
    # gh never needs the profile's vault bootstrap token, even though its .env holds one.
    assert "BWS_ACCESS_TOKEN" not in captured and "OP_SERVICE_ACCOUNT_TOKEN" not in captured
    assert captured.get("GH_CONFIG_DIR") != "/nonexistent/launch/gh"
    assert "credentials" in (kb.get_task(conn, tid).last_failure_error or "")


@pytest.mark.platforms("posix")
def test_assignee_without_own_gh_login_never_falls_through_to_ambient_login(tmp_path, monkeypatch):
    """An assignee profile with no GH_TOKEN/GH_CONFIG_DIR of its own must not inherit the
    launch user's ~/.config/gh (HOME/XDG_CONFIG_HOME stay the launch process's): gh is pinned
    to a profile-owned config dir, its 'not logged in' exit is classified `auth` naming the profile."""
    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text("", encoding="utf-8")
    monkeypatch.setenv("GH_TOKEN", "launch-token")
    monkeypatch.setenv("GH_CONFIG_DIR", "/nonexistent/launch/gh")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "launch-xdg"))

    env_dump = tmp_path / "gh_env.json"
    shim = tmp_path / "bin"
    shim.mkdir()
    gh = shim / "gh"
    # Real gh: GH_CONFIG_DIR wins; a config dir without hosts.yml means "not logged in" (exit 4).
    gh.write_text(f"#!{sys.executable}\nimport json, os, pathlib, sys\n"
                  f"pathlib.Path({str(env_dump)!r}).write_text(json.dumps(dict(os.environ)), encoding='utf-8')\n"
                  "if 'GH_CONFIG_DIR' in os.environ and not os.path.exists(os.environ['GH_CONFIG_DIR']):\n"
                  "    sys.exit(4)\n"
                  "print(json.dumps({'data': {'repository': None}}))\n")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(shim) + os.pathsep + os.environ["PATH"])
    kb.init_db()
    with connect() as conn:
        tid = kb.create_task(conn, title="as-b", completion_contract="acme/repo", assignee="b")
        assert not kb.complete_task(conn, tid, result="done",
                                    metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
        receipt = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0])
    assert receipt["classification"] == "auth"
    assert "'b'" in receipt["detail"] and "no login" in receipt["detail"]
    captured = json.loads(env_dump.read_text(encoding="utf-8-sig"))
    assert captured["GH_CONFIG_DIR"] == str(assignee_home / "gh")
    assert "GH_TOKEN" not in captured and "GITHUB_TOKEN" not in captured


@pytest.mark.platforms("posix")
def test_gh_env_carries_only_gh_credentials_not_the_whole_profile_scope(tmp_path, monkeypatch):
    """#134669: gh needs only its own login, so the child env must not overlay the assignee
    profile's entire secret scope — provider keys and adapter secrets stay out — while the
    #122689 identity guarantees still hold (the assignee's own GH_TOKEN wins over ambient)."""
    from hermes_cli.kanban_pr_acceptance import _gh_env

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text(
        "GH_TOKEN=b-token\nWEIXIN_ADAPTER_SECRET=wx-secret-xyz\nPROVIDER_API_KEY=sk-zzz-999\n",
        encoding="utf-8")
    # Ambient residue that must not decide the login.
    monkeypatch.setenv("GH_TOKEN", "launch-token")

    env = _gh_env(str(assignee_home)) or {}
    assert env["GH_TOKEN"] == "b-token"  # assignee identity preserved over ambient
    assert "WEIXIN_ADAPTER_SECRET" not in env  # non-gh profile secret stays out
    assert "PROVIDER_API_KEY" not in env  # the assignee's provider key stays out too
    # Ambient GH_CONFIG_DIR is dropped and no fail-closed pin fires (a GH_TOKEN exists),
    # so gh's config dir is simply absent from the child env.
    assert "GH_CONFIG_DIR" not in env


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("token_key", ["GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN"])
def test_enterprise_only_profile_still_gets_the_fail_closed_pin(tmp_path, monkeypatch, token_key):
    """Every acceptance call targets github.com, where gh ignores the enterprise token vars and
    GH_HOST. A profile holding only an enterprise login therefore has no github.com login: it
    must get the pin, not fall through to the launcher's ~/.config/gh/hosts.yml (#134669)."""
    from hermes_cli.kanban_pr_acceptance import _gh_env

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text(f"GH_HOST=ghe.corp\n{token_key}=ghe-token\n", encoding="utf-8")
    monkeypatch.setenv("GH_TOKEN", "launch-token")

    env = _gh_env(str(assignee_home)) or {}
    assert env.get("GH_TOKEN") != "launch-token"
    assert token_key not in env and "GH_HOST" not in env
    assert env["GH_CONFIG_DIR"] == str(assignee_home / "gh")


@pytest.mark.platforms("posix")
def test_gh_env_drops_ambient_enterprise_login_on_loginless_profile(tmp_path, monkeypatch):
    """#134669 follow-up: the enterprise login keys are on no strip list, so an ambient
    GHE token (the launcher's) surviving into a routed profile with no gh login of its
    own would satisfy the fail-closed check and run gh as the launcher — the #122689
    identity leak for GitHub Enterprise. The trio must be dropped, and the pin must fire."""
    from hermes_cli.kanban_pr_acceptance import _gh_env

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text("OPENAI_API_KEY=sk-aaa\n", encoding="utf-8")
    # Ambient enterprise login the launcher happens to carry.
    monkeypatch.setenv("GH_HOST", "ghe.corp")
    monkeypatch.setenv("GH_ENTERPRISE_TOKEN", "launch-ghe")
    monkeypatch.setenv("GITHUB_ENTERPRISE_TOKEN", "launch-ghe-2")

    env = _gh_env(str(assignee_home)) or {}
    assert "GH_HOST" not in env and "GH_ENTERPRISE_TOKEN" not in env
    assert "GITHUB_ENTERPRISE_TOKEN" not in env
    # No login of its own survived, so the fail-closed pin fires instead of a fall-through.
    assert env["GH_CONFIG_DIR"] == str(assignee_home / "gh")


@pytest.mark.platforms("posix")
def test_gh_env_keeps_the_assignee_profiles_own_proxy(tmp_path, monkeypatch):
    """A routed child loses the launcher's .env, so a proxy in the assignee's own .env must still
    reach gh or it cannot reach github.com; a proxy is not a login, so the pin still fires."""
    from hermes_cli.kanban_pr_acceptance import _gh_env

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text("HTTPS_PROXY=http://corp-proxy:3128\nNO_PROXY=localhost\n",
                                        encoding="utf-8")

    env = _gh_env(str(assignee_home)) or {}
    assert env["HTTPS_PROXY"] == "http://corp-proxy:3128" and env["NO_PROXY"] == "localhost"
    assert env["GH_CONFIG_DIR"] == str(assignee_home / "gh")


@pytest.mark.platforms("posix")
def test_gh_env_empty_transport_var_in_assignee_env_clears_the_inherited_one(tmp_path, monkeypatch):
    """``NO_PROXY=`` in the assignee's .env clears a shell-wide ``NO_PROXY=*`` (else gh would bypass
    the assignee's proxy); an empty login key still is no login, so the pin fires."""
    from hermes_cli.kanban_pr_acceptance import _gh_env

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    monkeypatch.setenv("NO_PROXY", "*")
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text("GH_TOKEN=\nHTTPS_PROXY=http://corp-proxy:3128\nNO_PROXY=\n",
                                        encoding="utf-8")

    env = _gh_env(str(assignee_home)) or {}
    assert env["HTTPS_PROXY"] == "http://corp-proxy:3128" and env["NO_PROXY"] == ""
    assert "GH_TOKEN" not in env and env["GH_CONFIG_DIR"] == str(assignee_home / "gh")


def test_assigned_card_with_unresolvable_profile_is_auth_not_ambient(tmp_path, monkeypatch):
    """A card assigned to a profile that no longer exists must not run gh as the completing
    process's ambient login: classification `auth` naming the profile, gh never invoked."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))  # any gh spawn would fail as infra
    kb.init_db()
    with connect() as conn:
        tid = kb.create_task(conn, title="as-ghost", completion_contract="acme/repo", assignee="ghost")
        assert not kb.complete_task(conn, tid, result="done",
                                    metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
        receipt = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0])
    assert receipt["classification"] == "auth"
    assert "'ghost'" in receipt["detail"] and "cannot be resolved" in receipt["detail"]

@pytest.mark.platforms("linux")
def test_tmp_local_acceptance_flow(github):
    github.update(no_required=True)
    evidence = {"head_sha": github["head"], "checks": {"local-verification": {
        "command": "python -m pytest -q", "passed": 133, "output_sha256": "4" * 64}}}
    with connect() as conn:
        local_id = kb.create_task(conn, title="Local evidence", completion_contract="local-only")
        assert kb.complete_task(conn, local_id, result="done", summary="local green")
        from hermes_cli.kanban_pr_acceptance_store import record_local_acceptance
        receipt = record_local_acceptance(
            conn, local_id, pr_url=PR, head_sha=github["head"],
            local_ci_evidence=evidence, assignee=None)
        assert receipt["ok"] is True
        assert receipt["classification"] == "no_required_checks"
        pr_id = kb.create_task(conn, title="PR task", completion_contract="acme/repo")
        ok = kb.complete_task(conn, pr_id, result="done", metadata={
            "published_pr": PR, "local_ci_evidence": evidence,
            "local_acceptance_task_id": local_id})
        assert ok is True
        assert kb.get_task(conn, pr_id).status == "done"
        rows = conn.execute("SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (pr_id,)).fetchall()
        pr_receipt = json.loads(rows[-1][0])
        assert pr_receipt["classification"] == "no_required_checks"
        assert pr_receipt["acceptance_basis"]["kind"] == "linked_local_accept_card"
        # no parent link
        assert kb.unsatisfied_parents(conn, pr_id) == []
