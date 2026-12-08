"""Regression: PR acceptance on a repository whose plan does not serve ``/rules``.

``GET /repos/{owner}/{repo}/rules/branches/{branch}`` is a paid feature for private
repositories. On a plan without it the endpoint answers 403 with
``{"message": "Upgrade to GitHub Pro or make this repository public to enable this
feature."}``, and the gate used to classify every 403 as ``auth`` — telling the
assignee to fix a GitHub login that was already correct. Rotating the token cannot
fix a plan limit, so no card with a remote completion contract could ever close.

The gate now reads the required evidence from the Actions runs at the exact head
SHA when the rules endpoint reports that plan limit, records which source it used
(``required_source``), and keeps ``auth`` for real identity failures (401). The
required set is pinned to the base commit's PR-triggering workflows, so a pull
request cannot add, delete or rename a workflow to change what it must pass.
"""
import base64
import hashlib
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect

REPO = "acme/repo"
SHA = "a" * 40
BASE_SHA = "c" * 40
# The base branch's current tip when it has moved past the commit the required set is read
# from: GraphQL ``baseRef.target``, which is *not* the receipt's ``base_sha``.
TIP_SHA = "d" * 40
PR_URL = f"https://github.com/{REPO}/pull/7"
PLAN_LIMIT = "Upgrade to GitHub Pro or make this repository public to enable this feature."
GATING_YAML = "on: [pull_request]\n"
NIGHTLY_YAML = "on:\n  workflow_dispatch:\n"


@pytest.fixture(autouse=True)
def isolated_kanban_home(tmp_path, monkeypatch):
    """Keep acceptance fixtures off a dispatcher's live board.

    ``HERMES_HOME`` alone is not isolation: a worker's ``HERMES_KANBAN_DB``
    pin takes precedence. The executable path assertion makes that leak fail
    the test before any fake ``acme/repo`` task can be created.
    """
    home = tmp_path / "kanban-home"
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert kb.kanban_db_path() == home / "kanban.db"


def _workflow_path(name):
    return ".github/workflows/" + name.lower().replace(" ", "-") + ".yml"


def _blob_sha(path, *, head=False, modified=False):
    """Blob identity the fake tree serves: a modified workflow keeps its path, not its blob."""
    suffix = "#head" if head and modified else ""
    return hashlib.sha256((path + suffix).encode()).hexdigest()[:40]


def _run(workflow_id, name, event, conclusion, run_id, created_at, sha=SHA, path=None,
         run_number=1, status="completed"):
    return {"id": run_id, "workflow_id": workflow_id, "name": name, "event": event,
            "status": status, "conclusion": conclusion, "head_sha": sha,
            "created_at": created_at, "run_number": run_number,
            "path": path or _workflow_path(name),
            "html_url": f"https://github.com/{REPO}/actions/runs/{run_id}"}


@pytest.fixture
def github(tmp_path, monkeypatch):
    """A loopback GitHub contract, reached through a real ``gh`` shim on PATH.

    ``state`` holds every answer the fake serves; a test overrides one key to move
    the repository between "plan-limited", "red" and "bad credentials".
    """
    state = {
        "graphql_status": 200,
        "rules_status": 403,
        "rules_body": {"message": PLAN_LIMIT, "status": "403"},
        "runs": [],
        "check_runs": [],
        "statuses": [],
        "requests": [],
        # Workflow files present on the base commit; None derives them from ``runs``.
        "base_workflows": None,
        # Per-path file text (defaults to a pull_request trigger) and head-side changes.
        "workflow_yaml": {},
        # Per-path file text at the head (defaults to the base text): this is how a pull
        # request rewrites an ``on:`` block without moving or deleting the file.
        "head_workflow_yaml": {},
        "deleted_workflows": [],
        "modified_workflows": [],
        "protection": None,
        # The branch the PR targets (an author choice) and the repository's default branch
        # (read from the repository, never from the PR). None = unreadable default.
        "base_branch": "main",
        "default_branch": "main",
        # What GitHub reports about the base commit the required set is read from, and when
        # the pull request was opened: the receipt records both. This is the *named* commit
        # (``baseRefOid`` = BASE_SHA), served through ``GET /repos/{repo}/commits/{sha}``.
        "base_commit": {},
        # The base branch's current tip as GraphQL ``baseRef.target`` reports it: its oid, and
        # its own provenance (defaults to the named commit's — the two coincide until the
        # branch moves, which is exactly the case ``base_ref_target_oid`` exists to model).
        "base_ref_target_oid": BASE_SHA,
        "base_tip": None,
        # Status of the REST read of the named commit: how a test says GitHub would not serve
        # the audit field (the gate must degrade it, not refuse a green head over it).
        "commit_status": 200,
        "pr_created_at": "2026-12-05T07:00:00Z",
        # Blob SHA → claimed byte size. GitHub serves any size; this is how a test says the
        # author pushed a multi-megabyte file at a required workflow path.
        "blob_size_claims": {},
    }

    def base_paths():
        paths = state["base_workflows"]
        if paths is None:
            paths = sorted({run["path"] for run in state["runs"] if run.get("path")})
        return list(paths)

    def head_paths():
        return [path for path in base_paths() if path not in state["deleted_workflows"]]

    def blob_sha(path, *, head):
        # A modified workflow keeps its path but the head tree carries a different blob.
        return _blob_sha(path, head=head, modified=path in state["modified_workflows"])

    def workflow_yaml(path):
        return state["workflow_yaml"].get(path, GATING_YAML)

    def head_yaml(path):
        return state["head_workflow_yaml"].get(path, workflow_yaml(path))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"].append(self.path)
            if self.path.startswith("/graphql"):
                status = state["graphql_status"]
                # ``baseRef.target`` is the base branch's *current tip*, which is the named
                # commit only until the branch moves.
                tip = (state["base_commit"] if state["base_tip"] is None
                       else state["base_tip"])
                base = {"target": {"oid": state["base_ref_target_oid"], **tip},
                        "branchProtectionRule": state["protection"]}
                default = ({"name": state["default_branch"]} if state["default_branch"] else None)
                body = ({"message": "Bad credentials", "status": "401"} if status == 401 else
                        {"data": {"repository": {
                            "defaultBranchRef": default,
                            "pullRequest": {
                                "headRefOid": SHA, "baseRefOid": BASE_SHA,
                                "baseRefName": state["base_branch"], "state": "MERGED",
                                "createdAt": state["pr_created_at"],
                                "baseRef": base}}}})
            elif "/git/blobs/" in self.path:
                sha = self.path.rsplit("/", 1)[-1].split("?")[0]
                base_match = [path for path in base_paths() if blob_sha(path, head=False) == sha]
                head_match = [path for path in head_paths() if blob_sha(path, head=True) == sha]
                if not base_match and not head_match:
                    self.send_error(404)
                    return
                status = 200
                text = workflow_yaml(base_match[0]) if base_match else head_yaml(head_match[0])
                body = {"encoding": "base64",
                        "size": state["blob_size_claims"].get(sha, len(text.encode())),
                        "content": base64.b64encode(text.encode()).decode()}
            elif "/git/trees/" in self.path:
                paths = base_paths() if BASE_SHA in self.path else head_paths()
                status = 200
                body = {"tree": [{"path": path, "type": "blob",
                                  "sha": blob_sha(path, head=BASE_SHA not in self.path)}
                                 for path in paths],
                        "truncated": False}
            elif "/rules/branches/" in self.path:
                status, body = state["rules_status"], state["rules_body"]
            elif "/actions/runs" in self.path:
                status = 200
                body = [{"total_count": len(state["runs"]), "workflow_runs": state["runs"]}]
            elif "/check-runs" in self.path:
                status = 200
                body = [{"total_count": len(state["check_runs"]), "check_runs": state["check_runs"]}]
            elif "/statuses" in self.path:
                status, body = 200, [state["statuses"]]
            elif "/commits/" in self.path:
                # REST truth for the commit the receipt names (``baseRefOid`` = BASE_SHA), in
                # GitHub's payload shape: the git actor's login at the top level, the
                # commit's own name/date under ``commit``. Registered after the
                # ``/check-runs`` and ``/statuses`` branches above, which are substring tests
                # on this same path prefix.
                sha = self.path.rsplit("/", 1)[-1].split("?")[0]
                if sha != BASE_SHA:
                    self.send_error(404)
                    return
                if state["commit_status"] != 200:
                    self.send_error(state["commit_status"])
                    return
                truth = state["base_commit"]
                author, committer = truth.get("author") or {}, truth.get("committer") or {}
                status = 200
                body = {
                    "sha": BASE_SHA,
                    "commit": {
                        "author": {"name": author.get("name"), "email": None,
                                   "date": author.get("date")},
                        # ``committedDate`` is GraphQL's name for this date: the fixture keeps
                        # one commit truth and serves it in both shapes.
                        "committer": {"name": committer.get("name"), "email": None,
                                      "date": committer.get("date") or truth.get("committedDate")},
                    },
                    "author": {"login": (author.get("user") or {}).get("login")},
                    "committer": {"login": (committer.get("user") or {}).get("login")},
                }
            elif "/pulls/" in self.path:
                status = 200
                body = {"head": {"sha": SHA}, "base": {"ref": state["base_branch"]},
                        "state": "closed", "merged": True}
            else:
                self.send_error(404)
                return
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    shim = tmp_path / "bin"
    shim.mkdir()
    gh = shim / "gh"
    # Real gh prints the API's error body to stderr, e.g.
    # "gh: Upgrade to GitHub Pro ... (HTTP 403)"; the gate reads status + body there.
    gh.write_text(f"#!{sys.executable}\n"
                  "import sys, urllib.error, urllib.request\n"
                  f"url = 'http://127.0.0.1:{server.server_port}/' + sys.argv[2].lstrip('/')\n"
                  "try:\n"
                  "    sys.stdout.write(urllib.request.urlopen(url).read().decode())\n"
                  "except urllib.error.HTTPError as exc:\n"
                  "    sys.stderr.write('gh: ' + exc.read().decode() + ' (HTTP %s)\\n' % exc.code)\n"
                  "    sys.exit(1)\n")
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


def _complete(conn):
    tid = kb.create_task(conn, title="Publish", completion_contract=REPO)
    done = kb.complete_task(conn, tid, result="done", metadata={"published_pr": PR_URL})
    receipt = json.loads(conn.execute(
        "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'",
        (tid,)).fetchone()[0])
    return done, receipt


def _complete_with_error(conn):
    """``_complete`` plus the ``last_failure_error`` the next worker reads."""
    tid = kb.create_task(conn, title="Publish", completion_contract=REPO)
    done = kb.complete_task(conn, tid, result="done", metadata={"published_pr": PR_URL})
    receipt = json.loads(conn.execute(
        "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'",
        (tid,)).fetchone()[0])
    task = kb.get_task(conn, tid)
    return done, receipt, (task.last_failure_error if task else "") or ""


@pytest.mark.platforms("posix")
def test_plan_limited_rules_falls_back_to_actions_runs_at_the_head(github):
    """A green head closes even though the runs at it include a cancelled preview
    teardown and a failed nightly dispatched on the same branch: only PR-gating
    events count, and a cancelled attempt is superseded evidence, not red."""
    # The nightly's base file declares only workflow_dispatch — that is why its failed
    # run on the same branch is not required evidence.
    github["workflow_yaml"] = {".github/workflows/nightly.yml": NIGHTLY_YAML}
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
        _run(419087030, "landing preview", "pull_request", "success", 2, "2026-12-05T08:12:01Z"),
        _run(419087030, "landing preview", "pull_request", "cancelled", 3, "2026-12-05T08:21:41Z"),
        _run(419087030, "landing preview", "pull_request_target", "success", 4, "2026-12-05T08:21:41Z"),
        _run(438063512, "nightly", "workflow_dispatch", "failure", 5, "2026-12-05T08:17:32Z"),
        _run(414479994, "CI", "pull_request", "failure", 6, "2026-12-05T07:00:00Z", sha="b" * 40),
    ]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert done, receipt
    assert receipt["ok"] is True
    assert receipt["classification"] == "success"
    assert receipt["required_source"] == "actions_runs"
    assert "HTTP 403" in receipt["unavailable_endpoint"]
    assert "rules/branches" in receipt["unavailable_endpoint"]
    assert {check["name"] for check in receipt["checks"]} == {"CI", "landing preview"}


@pytest.mark.platforms("posix")
def test_plan_limited_rules_refuse_a_red_head_without_blaming_credentials(github):
    """Red evidence at the head is a ``failure`` refusal, never ``auth`` — and the
    message does not send the assignee after a token that is already correct."""
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
        _run(438623055, "a11y", "pull_request", "failure", 2, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert not done
    assert receipt["classification"] == "failure"
    assert receipt["required_source"] == "actions_runs"
    message = receipt["detail"] + " " + receipt["recovery"]
    assert "rotate" not in message.lower() and "re-authenticate" not in message.lower()
    assert "No GitHub credential change can help" in receipt["recovery"]


@pytest.mark.platforms("posix")
def test_red_head_refusal_names_both_endpoints_and_the_failing_workflow(github):
    """The worker-facing refusal for a fallback red head carries the verified facts:
    the rules endpoint answered 403, the evidence came from the Actions runs at this
    head, and the failing workflow is named — in the event payload and in the
    ``last_failure_error`` the next worker reads."""
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
        _run(438623055, "a11y", "pull_request", "failure", 2, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        tid = kb.create_task(conn, title="Publish", completion_contract=REPO)
        assert not kb.complete_task(conn, tid, result="done",
                                    metadata={"published_pr": PR_URL})
        receipt = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'",
            (tid,)).fetchone()[0])
        task = kb.get_task(conn, tid)
        surfaced = (task.last_failure_error if task else "") or ""
    assert receipt["ok"] is False and receipt["classification"] == "failure"
    assert f"HTTP 403 on repos/{REPO}/rules/branches/main" in receipt["detail"]
    assert f"repos/{REPO}/actions/runs?head_sha={SHA}" in receipt["detail"]
    assert "a11y failed" in receipt["detail"] and SHA[:12] in receipt["detail"]
    assert f"HTTP 403 on repos/{REPO}/rules/branches/main" in surfaced
    assert f"repos/{REPO}/actions/runs?head_sha={SHA}" in surfaced
    assert "rotate" not in surfaced.lower() and "re-authenticate" not in surfaced.lower()


@pytest.mark.platforms("posix")
def test_bad_credentials_are_still_auth(github):
    """A real 401 stays ``auth``: the fallback must not swallow identity failures."""
    github["graphql_status"] = 401
    with connect() as conn:
        done, receipt = _complete(conn)
    assert not done
    assert receipt["classification"] == "auth"
    assert "HTTP 401" in receipt["detail"]
    assert "expired or revoked" in receipt["detail"]
    assert "Re-authenticate that login" in receipt["recovery"]
    assert "required_source" not in receipt


@pytest.mark.platforms("posix")
def test_plan_limited_rules_with_no_pull_request_run_fail_closed(github):
    """Nothing gates the head: fail closed as ``missing`` and name the endpoint and
    status that were unavailable, instead of blaming the profile's credentials."""
    github["base_workflows"] = [".github/workflows/nightly.yml"]
    github["workflow_yaml"] = {".github/workflows/nightly.yml": NIGHTLY_YAML}
    github["runs"] = [
        _run(438063512, "nightly", "workflow_dispatch", "failure", 5, "2026-12-05T08:17:32Z"),
    ]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert not done
    assert receipt["classification"] == "missing"
    assert receipt["required_source"] == "actions_runs"
    assert f"HTTP 403 on repos/{REPO}/rules/branches/main" in receipt["detail"]
    assert f"repos/{REPO}/actions/runs?head_sha={SHA}" in receipt["detail"]
    assert f"head {SHA[:12]}" in receipt["detail"]
    assert "No GitHub credential change can help" in receipt["recovery"]
    assert "credential" not in receipt["detail"].lower()


@pytest.mark.platforms("posix")
def test_non_plan_403_on_rules_is_auth_for_access_not_for_the_token(github):
    """A 403 without the plan-upgrade notice is still an identity refusal, but for
    access, not for a bad token: the message says the credentials are valid and never
    sends the worker to rotate them."""
    github["rules_status"] = 403
    github["rules_body"] = {"message": "Resource not accessible by personal access token",
                            "status": "403"}
    with connect() as conn:
        done, receipt = _complete(conn)
    assert not done
    assert receipt["classification"] == "auth"
    assert receipt["ok"] is False
    assert "HTTP 403 on repos/acme/repo/rules/branches/main" in receipt["detail"]
    assert "valid" in receipt["detail"]
    message = (receipt["detail"] + " " + receipt["recovery"]).lower()
    assert "rotate" not in message and "re-authenticate" not in message
    assert "Grant that login read access" in receipt["recovery"]
    assert "required_source" not in receipt


@pytest.mark.platforms("posix")
def test_rules_api_is_still_the_primary_source(github):
    """When the plan does serve the rules endpoint, the required set and evidence
    come from it exactly as before."""
    github["rules_status"] = 200
    github["rules_body"] = [[{"type": "required_status_checks",
                              "parameters": {"required_status_checks": [
                                  {"context": "required", "integration_id": None}]}}]]
    github["check_runs"] = [{"id": 42, "name": "required", "head_sha": SHA,
                             "app": {"id": 1}, "status": "completed", "conclusion": "success",
                             "html_url": f"https://github.com/{REPO}/actions/runs/42"}]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert done, receipt
    assert receipt["required_source"] == "rules"
    assert receipt["required"] == [{"context": "required", "app_id": None}]


@pytest.mark.platforms("posix")
def test_workflow_added_by_the_pull_request_cannot_certify_it(github):
    """The assignee can push a workflow file into their own branch. A run of a
    workflow that does not exist on the base commit is not evidence, and the refusal
    says which workflow was ignored and why."""
    github["runs"] = [
        _run(900000001, "self certify", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    github["base_workflows"] = [".github/workflows/ci.yml"]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert not done
    assert receipt["classification"] == "missing"
    assert receipt["required_source"] == "actions_runs"
    assert receipt["ignored_workflows"] == [".github/workflows/self-certify.yml"]
    assert "self-certify.yml" in receipt["detail"]


@pytest.mark.platforms("posix")
def test_deleting_a_pr_gating_workflow_cannot_shrink_the_required_set(github):
    """A deleted (or renamed) workflow never runs at the head, so a set taken from the
    runs would silently drop the requirement. The requirement comes from the base
    commit: a head that no longer carries a PR-gating workflow fails closed."""
    github["base_workflows"] = [".github/workflows/ci.yml", ".github/workflows/a11y.yml"]
    github["deleted_workflows"] = [".github/workflows/a11y.yml"]
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert not done
    assert receipt["ok"] is False
    assert receipt["classification"] == "missing"
    assert receipt["required_source"] == "actions_runs"
    assert ".github/workflows/a11y.yml" in receipt["detail"]
    assert "cannot remove it from the required set" in receipt["detail"]
    assert f"HTTP 403 on repos/{REPO}/rules/branches/main" in receipt["detail"]
    assert f"repos/{REPO}/actions/runs?head_sha={SHA}" in receipt["detail"]


@pytest.mark.platforms("posix")
def test_modifying_a_pr_gating_workflow_is_recorded_on_the_receipt(github):
    """A pull request that edits a workflow keeps the same path; GitHub runs the head
    version for the required context (as it does on the rules path), so the run still
    counts — but the receipt records the modified path *and* that this acceptance leaned on
    head content, which is what an operator has to weigh (docs: the fallback trusts head
    content; governance, not this read, controls who may write workflow files)."""
    github["base_workflows"] = [".github/workflows/ci.yml"]
    github["modified_workflows"] = [".github/workflows/ci.yml"]
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert done, receipt
    assert receipt["required_source"] == "actions_runs"
    assert receipt["modified_workflows"] == [".github/workflows/ci.yml"]
    assert receipt["trusts_head_workflow_content"] is True


@pytest.mark.platforms("posix")
def test_base_workflow_that_cannot_gate_a_pull_request_is_not_required(github):
    """A base workflow with only a ``workflow_dispatch`` trigger gates no pull request,
    so it is not part of the required set and cannot refuse a green head."""
    github["base_workflows"] = [".github/workflows/ci.yml", ".github/workflows/nightly.yml"]
    github["workflow_yaml"] = {".github/workflows/nightly.yml": NIGHTLY_YAML}
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert done, receipt
    assert [check["name"] for check in receipt["checks"]] == ["CI"]


@pytest.mark.platforms("posix")
def test_branch_protection_contexts_survive_the_fallback(github):
    """Branch protection is read over GraphQL, not the rules API: those contexts stay
    required when the fallback runs, so an unprotected-but-green head is not enough."""
    github["protection"] = {"requiredStatusChecks": [
        {"context": "required", "app": {"databaseId": None}}]}
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert not done
    assert receipt["classification"] == "missing"
    assert {"context": "required", "app_id": None} in receipt["required"]
    assert any(check["name"] == "required" and check["classification"] == "missing"
               for check in receipt["checks"])
    assert "required is missing" in receipt["detail"]
    assert f"HTTP 403 on repos/{REPO}/rules/branches/main" in receipt["detail"]


@pytest.mark.platforms("posix")
def test_branch_protection_context_satisfied_alongside_the_fallback(github):
    """A protected context met at the head plus green PR-gating runs completes."""
    github["protection"] = {"requiredStatusChecks": [
        {"context": "required", "app": {"databaseId": None}}]}
    github["check_runs"] = [{"id": 42, "name": "required", "head_sha": SHA,
                             "app": {"id": 1}, "status": "completed", "conclusion": "success",
                             "html_url": f"https://github.com/{REPO}/actions/runs/42"}]
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert done, receipt
    assert receipt["required_source"] == "actions_runs"
    assert {check["name"] for check in receipt["checks"]} == {"required", "CI"}


@pytest.mark.platforms("posix")
def test_disarming_a_pr_gating_workflow_cannot_remove_the_requirement(github):
    """A workflow kept at its path but rewritten to run only on ``workflow_dispatch``
    stops being evidence without ever being *deleted*: the path is still in the head
    tree, so a deletion check alone let the remaining green workflow complete the card.
    A required path with no PR-gating run at the head is ``missing`` — named by path,
    with the reason, in the receipt, the detail and the ``last_failure_error``."""
    github["base_workflows"] = [".github/workflows/ci.yml", ".github/workflows/a11y.yml"]
    github["modified_workflows"] = [".github/workflows/ci.yml"]
    github["head_workflow_yaml"] = {".github/workflows/ci.yml": NIGHTLY_YAML}
    github["runs"] = [
        _run(438623055, "a11y", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt, surfaced = _complete_with_error(conn)
    assert not done
    assert receipt["ok"] is False
    assert receipt["classification"] == "missing"
    assert receipt["required_source"] == "actions_runs"
    # The disarm is auditable, and the workflow it hit is still a requirement.
    assert receipt["modified_workflows"] == [".github/workflows/ci.yml"]
    assert {"name": ".github/workflows/ci.yml", "classification": "missing", "head_sha": SHA,
            "reason": "trigger_removed"} in receipt["checks"]
    assert [check["name"] for check in receipt["checks"]
            if check["classification"] == "missing"] == [".github/workflows/ci.yml"]
    assert ".github/workflows/ci.yml" in receipt["detail"]
    assert "no longer declares a pull_request" in receipt["detail"]
    assert f"HTTP 403 on repos/{REPO}/rules/branches/main" in receipt["detail"]
    assert f"repos/{REPO}/actions/runs?head_sha={SHA}" in receipt["detail"]
    assert ".github/workflows/ci.yml" in surfaced
    assert "No GitHub credential change can help" in receipt["recovery"]


@pytest.mark.platforms("posix")
def test_required_workflow_with_no_run_at_the_head_is_named_and_refused(github):
    """A required workflow whose head version still declares a pull_request trigger but
    produced no run at this head (a path filter, or a run that never started) is
    refused, not quietly dropped: the refusal names the path so the worker can act."""
    github["base_workflows"] = [".github/workflows/ci.yml", ".github/workflows/a11y.yml"]
    github["runs"] = [
        _run(438623055, "a11y", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt, surfaced = _complete_with_error(conn)
    assert not done
    assert receipt["ok"] is False
    assert receipt["classification"] == "missing"
    assert {"name": ".github/workflows/ci.yml", "classification": "missing", "head_sha": SHA,
            "reason": "no_run"} in receipt["checks"]
    assert ".github/workflows/ci.yml" in receipt["detail"]
    assert "no pull_request, pull_request_target or merge_group run" in receipt["detail"]
    assert ".github/workflows/ci.yml" in surfaced


@pytest.mark.platforms("posix")
def test_an_unchanged_base_paths_filter_that_matches_nothing_is_still_missing(github):
    """The reported real-world case: ``infra.yml`` declares ``on.pull_request.paths`` on the
    base commit, the pull request does not touch that filter's files, so no run exists at
    the head — and the requirement stays ``missing`` rather than becoming "provably
    inapplicable".

    A ``paths:`` filter is never evaluated here, in either direction: the only diff it could
    be evaluated against is the one the pull request author chose, so "the diff misses the
    filter" and "the author kept the diff off an infrastructure workflow" are the same read.
    Honouring the filter would let any PR shed a required workflow by touching application
    files only — the same hole as deleting the file or rewriting its ``on:`` block. A
    repository that wants a narrower required set says so in branch protection or a ruleset,
    where the requirement is written down by someone other than the PR author.
    """
    github["base_workflows"] = [".github/workflows/ci.yml", ".github/workflows/infra.yml"]
    github["workflow_yaml"] = {
        ".github/workflows/infra.yml":
            "on:\n  pull_request:\n    paths:\n      - 'infra/**'\n"}
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt, surfaced = _complete_with_error(conn)
    assert not done
    assert receipt["ok"] is False
    assert receipt["classification"] == "missing"
    # The head blob is the base blob: this is a filtered-out run, not a head-content edit.
    assert "modified_workflows" not in receipt
    assert {"name": ".github/workflows/infra.yml", "classification": "missing",
            "head_sha": SHA, "reason": "no_run"} in receipt["checks"]
    assert ".github/workflows/infra.yml" in receipt["detail"]
    assert ".github/workflows/infra.yml" in surfaced


@pytest.mark.platforms("posix")
def test_no_gating_run_refusal_names_the_required_workflow(github):
    """Nothing ran at the head while the base commit required ``ci.yml``: the refusal
    has to name that workflow, not just the endpoints — silence is not evidence."""
    github["base_workflows"] = [".github/workflows/ci.yml"]
    github["runs"] = []
    with connect() as conn:
        done, receipt, surfaced = _complete_with_error(conn)
    assert not done
    assert receipt["classification"] == "missing"
    assert "the required-check set cannot be established" in receipt["detail"]
    assert f"head {SHA[:12]}" in receipt["detail"]
    assert f"HTTP 403 on repos/{REPO}/rules/branches/main" in receipt["detail"]
    assert f"repos/{REPO}/actions/runs?head_sha={SHA}" in receipt["detail"]
    assert ".github/workflows/ci.yml" in receipt["detail"]
    assert ".github/workflows/ci.yml" in surfaced


@pytest.mark.platforms("posix")
def test_required_workflow_still_running_is_pending_not_red_and_not_auth(github):
    """A required workflow whose run at the head has not finished is ``pending``: the card
    stays refused because the evidence is not there yet, but the refusal says so — the
    endpoint and status, the workflows still in flight, and a recovery that waits instead
    of sending the assignee after credentials (a queued run, not a red one)."""
    github["base_workflows"] = [".github/workflows/ci.yml", ".github/workflows/a11y.yml",
                               ".github/workflows/e2e.yml"]
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
        _run(438623055, "a11y", "pull_request", None, 2, "2026-12-05T08:12:02Z",
             status="in_progress"),
        _run(438623056, "e2e", "pull_request", None, 3, "2026-12-05T08:12:03Z",
             status="queued"),
    ]
    with connect() as conn:
        done, receipt, surfaced = _complete_with_error(conn)
    assert not done
    assert receipt["ok"] is False
    assert receipt["classification"] == "pending"
    assert receipt["required_source"] == "actions_runs"
    assert {(check["name"], check["classification"]) for check in receipt["checks"]} == {
        ("CI", "success"), ("a11y", "pending"), ("e2e", "pending")}
    assert all(check["conclusion"] is None for check in receipt["checks"]
               if check["name"] in {"a11y", "e2e"})
    # The worker-facing message names what blocked it, where the evidence lives, and why
    # the endpoint is unavailable — never the assignee's credentials.
    assert f"HTTP 403 on repos/{REPO}/rules/branches/main" in receipt["detail"]
    assert f"repos/{REPO}/actions/runs?head_sha={SHA}" in receipt["detail"]
    assert "a11y, e2e has not finished" in receipt["detail"]
    assert f"head {SHA[:12]}" in receipt["detail"]
    assert "Wait for the PR-gating workflows" in receipt["recovery"]
    assert "No GitHub credential change can help" in receipt["recovery"]
    assert f"PR acceptance pending: {receipt['detail']}" in surfaced
    message = (receipt["detail"] + " " + receipt["recovery"] + " " + surfaced).lower()
    assert "rotate" not in message and "re-authenticate" not in message


@pytest.mark.platforms("posix")
def test_branch_protected_context_green_with_a_red_workflow_is_a_failure(github):
    """A protected context satisfied at the head does not mask a red PR-gating workflow:
    the refusal classifies as ``failure`` (the run is red), not ``missing`` (nothing ran),
    so the recovery tells the worker to fix the workflow rather than to produce evidence
    that already exists — and the green context stays visible on the receipt."""
    github["protection"] = {"requiredStatusChecks": [
        {"context": "required", "app": {"databaseId": None}}]}
    github["check_runs"] = [{"id": 42, "name": "required", "head_sha": SHA,
                             "app": {"id": 1}, "status": "completed", "conclusion": "success",
                             "html_url": f"https://github.com/{REPO}/actions/runs/42"}]
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
        _run(438623055, "a11y", "pull_request", "failure", 2, "2026-12-05T08:12:02Z"),
    ]
    with connect() as conn:
        done, receipt, _ = _complete_with_error(conn)
    assert not done
    assert receipt["ok"] is False
    assert receipt["classification"] == "failure"
    assert receipt["required_source"] == "actions_runs"
    assert {check["name"]: check["classification"] for check in receipt["checks"]} == {
        "required": "success", "CI": "success", "a11y": "failure"}
    assert "a11y failed" in receipt["detail"]
    assert "a11y is missing" not in receipt["detail"]
    assert f"HTTP 403 on repos/{REPO}/rules/branches/main" in receipt["detail"]
    assert f"repos/{REPO}/actions/runs?head_sha={SHA}" in receipt["detail"]
    assert "Fix or re-run the failing workflow" in receipt["recovery"]
    assert "Produce the missing evidence" not in receipt["recovery"]


@pytest.mark.platforms("posix")
def test_disarmed_workflow_with_no_other_run_names_the_trigger_rewrite(github):
    """The same disarm with nothing else running at the head: the refusal names the path
    *and* says the head version declares no PR trigger, so "no run" is not misreported as
    "not started"."""
    github["base_workflows"] = [".github/workflows/ci.yml"]
    github["modified_workflows"] = [".github/workflows/ci.yml"]
    github["head_workflow_yaml"] = {".github/workflows/ci.yml": NIGHTLY_YAML}
    github["runs"] = []
    with connect() as conn:
        done, receipt = _complete(conn)
    assert not done
    assert receipt["classification"] == "missing"
    assert ".github/workflows/ci.yml" in receipt["detail"]
    assert "no longer declares a pull_request" in receipt["detail"]
    assert "the required-check set cannot be established" in receipt["detail"]


# ---------------------------------------------------------------------------
# The crafted-workflow class (Greptile P2 ×3 at a926f510): the blob behind a required
# path is written by the pull request's author, so the read bounds it and classifies
# every parse failure as a fail-closed refusal — never an exception out of
# ``prepare_acceptance``.
# ---------------------------------------------------------------------------
# 1.4 KB and it exhausts the parser's recursion: libyaml rejects the scalar inside the
# flow mapping, ``hermes_yaml.safe_load`` retries with the pure parser, and ~700 levels
# of nesting reach Python's limit.
DEEP_YAML = "on: [pull_request]\nx: " + "[" * 700 + "{url: http://h}" + "]" * 700 + "\n"


@pytest.mark.platforms("posix")
def test_deeply_nested_head_workflow_is_refused_not_a_crash(github):
    """A required workflow rewritten at the head into a deeply nested document makes the
    gaps loop parse author-written YAML. That parse must classify as ``missing`` with a
    receipt — the reason named — instead of raising ``RecursionError`` through
    ``prepare_acceptance`` and degrading the completion to a traceback."""
    github["base_workflows"] = [".github/workflows/ci.yml", ".github/workflows/a11y.yml"]
    github["modified_workflows"] = [".github/workflows/ci.yml"]
    github["head_workflow_yaml"] = {".github/workflows/ci.yml": DEEP_YAML}
    github["runs"] = [
        _run(438623055, "a11y", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt, surfaced = _complete_with_error(conn)
    assert not done
    assert receipt["ok"] is False
    assert receipt["classification"] == "missing"
    assert receipt["required_source"] == "actions_runs"
    assert {"name": ".github/workflows/ci.yml", "classification": "missing",
            "head_sha": SHA, "reason": "unreadable_at_head"} in receipt["checks"]
    assert receipt["unreadable_workflows"] == [
        {"path": ".github/workflows/ci.yml",
         "detail": ".github/workflows/ci.yml: too deeply nested to parse"}]
    assert "could not be read as a workflow file" in receipt["detail"]
    assert ".github/workflows/ci.yml" in receipt["detail"] and SHA[:12] in receipt["detail"]
    assert "PR acceptance missing" in surfaced
    assert "No GitHub credential change can help" in receipt["recovery"]


@pytest.mark.platforms("posix")
def test_oversized_head_workflow_blob_is_refused_before_it_is_decoded(github):
    """GitHub serves blobs up to 100 MB; a required path is author-written. A blob over the
    256 KiB workflow cap is refused without decoding or parsing it, and the refusal says
    which limit it hit."""
    github["base_workflows"] = [".github/workflows/ci.yml", ".github/workflows/a11y.yml"]
    github["modified_workflows"] = [".github/workflows/ci.yml"]
    github["blob_size_claims"] = {
        _blob_sha(".github/workflows/ci.yml", head=True, modified=True): 100 * 1024 * 1024}
    github["runs"] = [
        _run(438623055, "a11y", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt = _complete_with_error(conn)[:2]
    assert not done
    assert receipt["ok"] is False and receipt["classification"] == "missing"
    assert receipt["checks"][-1]["reason"] == "unreadable_at_head"
    detail = receipt["unreadable_workflows"][0]["detail"]
    assert "104857600 bytes" in detail and "262144-byte limit" in detail
    # The size bound held before the parser: no parse complaint, and no exception.
    assert "not valid YAML" not in detail and "too deeply nested" not in detail


@pytest.mark.platforms("posix")
def test_parser_failure_other_than_a_yaml_error_is_a_refusal(github, monkeypatch):
    """``anything else`` the parser can raise on remote content — here ``MemoryError`` from
    an alias bomb — is caught and classified, not propagated: the card gets a receipt."""
    from hermes_cli import kanban_pr_acceptance as kpa

    real = kpa.load_yaml

    def exploding(text):
        if "ALIAS-BOMB" in text:
            raise MemoryError("alias expansion")
        return real(text)

    monkeypatch.setattr(kpa, "load_yaml", exploding)
    github["base_workflows"] = [".github/workflows/ci.yml", ".github/workflows/a11y.yml"]
    github["modified_workflows"] = [".github/workflows/ci.yml"]
    github["head_workflow_yaml"] = {
        ".github/workflows/ci.yml": "on: [pull_request]\n# ALIAS-BOMB\n"}
    github["runs"] = [
        _run(438623055, "a11y", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt = _complete_with_error(conn)[:2]
    assert not done
    assert receipt["ok"] is False and receipt["classification"] == "missing"
    assert receipt["checks"][-1]["reason"] == "unreadable_at_head"
    assert "too large to parse (alias expansion)" in receipt["unreadable_workflows"][0]["detail"]


@pytest.mark.platforms("posix")
def test_a_base_workflow_that_cannot_be_read_fails_the_required_set_closed(github):
    """The base commit is the trust anchor, so a workflow there this read cannot parse keeps
    its requirement: it might gate pull requests, and a file that cannot be read cannot be
    shown not to. A green run at the head does not make up for it."""
    github["base_workflows"] = [".github/workflows/ci.yml"]
    github["workflow_yaml"] = {".github/workflows/ci.yml": DEEP_YAML}
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt, surfaced = _complete_with_error(conn)
    assert not done, "an unreadable base workflow was silently dropped from the required set"
    assert receipt["ok"] is False and receipt["classification"] == "missing"
    assert "the required-check set cannot be established" in receipt["detail"].lower()
    assert "too deeply nested to parse" in receipt["detail"]
    assert {"name": ".github/workflows/ci.yml", "classification": "missing",
            "head_sha": SHA, "reason": "unreadable_at_base"} in receipt["checks"]
    assert "No GitHub credential change can help" in receipt["recovery"]
    assert "Restore a workflow file at that path" in receipt["recovery"]
    assert "the required-check set cannot be established" in surfaced.lower()


@pytest.mark.platforms("posix")
def test_receipt_records_who_wrote_the_base_commit_it_trusted(github):
    """The fallback's trust anchor is one commit on the default branch. The receipt records
    its author/committer and whether the tip post-dates the pull request, so an operator can
    audit a tip that moved while the pull request was open (Greptile P2 on the base tip)."""
    github["base_commit"] = {
        "author": {"name": "Rodolfo Hansen", "user": {"login": "kryptt"},
                   "date": "2026-12-07T09:00:00Z"},
        "committer": {"name": "GitHub", "user": {"login": "web-flow"},
                      "date": "2026-12-07T09:00:00Z"},
        "committedDate": "2026-12-07T09:00:00Z",
    }
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert done, receipt
    assert receipt["base_sha"] == BASE_SHA
    assert receipt["base_commit"] == {
        "sha": BASE_SHA,
        "author": {"login": "kryptt", "name": "Rodolfo Hansen", "date": "2026-12-07T09:00:00Z"},
        "committer": {"login": "web-flow", "name": "GitHub", "date": "2026-12-07T09:00:00Z"},
        "committed_at": "2026-12-07T09:00:00Z",
        "after_pull_request_created": True,
    }


@pytest.mark.platforms("posix")
def test_base_commit_provenance_is_unknown_rather_than_guessed(github):
    """A tip that predates the pull request is recorded as such; a field GitHub did not
    return stays ``None``. The receipt never invents authorship it did not read."""
    github["base_commit"] = {"committedDate": "2026-12-04T09:00:00Z"}
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert done, receipt
    assert receipt["base_commit"]["after_pull_request_created"] is False
    assert receipt["base_commit"]["author"] == {"login": None, "name": None, "date": None}


@pytest.mark.platforms("posix")
def test_base_commit_provenance_names_the_named_commit_not_the_moved_tip(github):
    """The required set is read from ``baseRefOid``, and the base branch has moved past it —
    the state of every pull request whose base moved while it was open (live: the merged
    ``quotafitness/monorepo`` #219 and the red #272, both ``baseRefOid != main tip``).

    The receipt names ``base_sha``, so it must describe that commit. Reading the tip instead
    gave the tip's author and a committer date from after the pull request was opened, which
    inverts ``after_pull_request_created`` on exactly the receipts an operator audits.
    """
    github["base_ref_target_oid"] = TIP_SHA
    # The named commit: on main before the pull request was opened.
    github["base_commit"] = {
        "author": {"name": "Rodolfo Hansen", "user": {"login": "kryptt"},
                   "date": "2026-12-06T09:11:53Z"},
        "committer": {"name": "GitHub", "user": {"login": "web-flow"},
                      "date": "2026-12-06T09:11:53Z"},
        "committedDate": "2026-12-06T09:11:53Z",
    }
    # The tip: a direct push to main while the pull request was open.
    github["base_tip"] = {
        "author": {"name": "Rodolfo Hansen", "user": {"login": "kryptt"},
                   "date": "2026-12-07T18:08:39Z"},
        "committer": {"name": "GitHub", "user": {"login": "web-flow"},
                      "date": "2026-12-07T18:08:39Z"},
        "committedDate": "2026-12-07T18:08:39Z",
    }
    github["pr_created_at"] = "2026-12-06T11:10:31Z"
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert done, receipt
    # The gate's own decision is unaffected: this field is evidence, not the verdict.
    assert receipt["ok"] is True and receipt["required_source"] == "actions_runs"
    assert receipt["base_sha"] == BASE_SHA
    # The named commit's provenance, not the tip's: the tip's committer date post-dates the
    # pull request, the named commit's precedes it, so reading the tip inverts the boolean.
    assert receipt["base_commit"]["committed_at"] == "2026-12-06T09:11:53Z"
    assert receipt["base_commit"]["after_pull_request_created"] is False
    # The named commit was re-read, rather than its provenance being inferred or dropped.
    assert f"/repos/{REPO}/commits/{BASE_SHA}" in github["requests"]
    assert receipt["base_commit"] == {
        "sha": BASE_SHA,
        "author": {"login": "kryptt", "name": "Rodolfo Hansen", "date": "2026-12-06T09:11:53Z"},
        "committer": {"login": "web-flow", "name": "GitHub", "date": "2026-12-06T09:11:53Z"},
        "committed_at": "2026-12-06T09:11:53Z",
        "after_pull_request_created": False,
    }
    # Not one field of the tip's provenance may reach the receipt under the named sha.
    assert "2026-12-07T18:08:39Z" not in json.dumps(receipt)
    assert TIP_SHA not in json.dumps(receipt)


@pytest.mark.platforms("posix")
def test_an_unreadable_base_commit_leaves_the_provenance_unknown_not_the_head_refused(github):
    """The provenance read is audit evidence, not the verdict. When GitHub refuses it the
    field degrades to unknown with the sanitized cause on the receipt, and a green head still
    closes: a dependency added for a cosmetic field must not be able to refuse a pull request
    whose checks passed (which is what an unguarded ``_api`` raise would do — ``_GateAuthError``
    becomes ``classification: "infra"``)."""
    github["commit_status"] = 403
    github["base_commit"] = {"committedDate": "2026-12-05T06:00:00Z"}
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert done, receipt
    assert receipt["ok"] is True and receipt["classification"] == "success"
    assert receipt["base_commit"] == {
        "sha": BASE_SHA,
        "author": {"login": None, "name": None, "date": None},
        "committer": {"login": None, "name": None, "date": None},
        "committed_at": None,
        "after_pull_request_created": None,
        "provenance_error": f"HTTP 403 on repos/{REPO}/commits/{BASE_SHA}",
    }


# ---------------------------------------------------------------------------
# The required set must not come from a base branch the pull request author picks
# (Greptile discussion_r4816950284 / QA t_bc0d56f7 D3), and ``modified_workflows``
# must not list a path the head deleted (P3).
# ---------------------------------------------------------------------------
TRIVIAL_YAML = ("on: [pull_request]\njobs:\n  ok:\n    runs-on: ubuntu-latest\n"
                "    steps:\n      - run: exit 0\n")
TRIVIAL_RUN = _run(900000777, "ok", "pull_request", "success", 1, "2026-12-05T08:12:01Z",
                   path=".github/workflows/ok.yml")


@pytest.mark.platforms("posix")
def test_pr_on_a_non_default_base_branch_cannot_choose_its_required_set(github):
    """The assignee opens the card's own PR against a branch it pushed whose only workflow
    is a trivial green one. The fallback derives its required set from the base branch, so
    without an anchor that branch defines the gate: it must be refused, and the refusal
    has to name both the branch used and the repository's default branch."""
    github["base_branch"] = "seed"
    github["base_workflows"] = [".github/workflows/ok.yml"]
    github["workflow_yaml"] = {".github/workflows/ok.yml": TRIVIAL_YAML}
    github["runs"] = [TRIVIAL_RUN]
    with connect() as conn:
        done, receipt, surfaced = _complete_with_error(conn)
    assert not done, "a base branch the author chose certified the pull request"
    assert receipt["ok"] is False
    assert receipt["classification"] == "missing"
    assert receipt["required_source"] == "actions_runs"
    assert receipt["base_ref"] == "seed"
    assert receipt["default_branch"] == "main"
    assert "'seed'" in receipt["detail"]
    assert "'main'" in receipt["detail"]
    assert "not the repository default branch" in receipt["detail"]
    assert "No GitHub credential change can help" in receipt["recovery"]
    assert "No GitHub credential change can help" in surfaced
    assert not [check for check in receipt["checks"] if check["classification"] == "success"]


@pytest.mark.platforms("posix")
def test_retargeting_the_pr_at_an_author_branch_before_completion_is_refused(github):
    """A PR opened against the default branch and retargeted at an author-owned branch before
    completion: the base is read fresh, so the earlier target buys nothing — refused, and the
    receipt records the base that was actually used."""
    github["base_branch"] = "seed"
    github["base_workflows"] = [".github/workflows/ok.yml"]
    github["workflow_yaml"] = {".github/workflows/ok.yml": TRIVIAL_YAML}
    github["runs"] = [TRIVIAL_RUN]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert not done
    assert receipt["classification"] == "missing", "not a stale-read race: the base itself is wrong"
    assert receipt["base_ref"] == "seed"
    assert receipt["base_sha"] == BASE_SHA


@pytest.mark.platforms("posix")
def test_accepted_fallback_receipt_records_the_base_it_used(github):
    """A green PR on the default branch still completes, and the receipt names the base
    branch and base commit the required set was read from, so the acceptance is auditable."""
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert done, receipt
    assert receipt["ok"] is True and receipt["required_source"] == "actions_runs"
    assert receipt["base_ref"] == "main"
    assert receipt["default_branch"] == "main"
    assert receipt["base_sha"] == BASE_SHA
    assert "modified_workflows" not in receipt
    assert "trusts_head_workflow_content" not in receipt


@pytest.mark.platforms("posix")
def test_an_unreadable_default_branch_fails_closed(github):
    """An empty/renamed repository default (GraphQL returns null) cannot anchor the set:
    refuse rather than fall back to whatever branch the PR names."""
    github["default_branch"] = None
    github["runs"] = [
        _run(414479994, "CI", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
    ]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert not done
    assert receipt["classification"] == "missing"
    assert receipt["default_branch"] is None
    assert "could not resolve" in receipt["detail"]


@pytest.mark.platforms("posix")
def test_seed_base_is_refused_on_the_rules_path_too(github):
    """Parity control: with the rules API served and no rule on that branch, the same
    seed-base PR is refused there as well — the fallback must not be the weaker path."""
    github["base_branch"] = "seed"
    github["rules_status"] = 200
    github["rules_body"] = []
    github["base_workflows"] = [".github/workflows/ok.yml"]
    github["workflow_yaml"] = {".github/workflows/ok.yml": TRIVIAL_YAML}
    github["runs"] = [TRIVIAL_RUN]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert not done
    assert receipt["required_source"] == "rules"
    assert "No repository-required checks are configured" in receipt["detail"]
    assert receipt["base_ref"] == "seed"


@pytest.mark.platforms("posix")
def test_deleted_or_renamed_required_workflow_is_not_recorded_as_modified(github):
    """``modified_workflows`` is for a workflow that changed **but still runs at the head**.
    A required path the head deleted (or renamed) is ``missing``; it is not "modified"."""
    github["base_workflows"] = [".github/workflows/ci.yml", ".github/workflows/a11y.yml"]
    github["deleted_workflows"] = [".github/workflows/ci.yml"]
    github["runs"] = [
        _run(438623055, "a11y", "pull_request", "success", 1, "2026-12-05T08:12:01Z"),
        _run(414479994, "CI", "pull_request", "success", 2, "2026-12-05T08:12:02Z",
             path=".github/workflows/ci-renamed.yml"),
    ]
    with connect() as conn:
        done, receipt = _complete(conn)
    assert not done
    assert receipt["classification"] == "missing"
    assert "modified_workflows" not in receipt
    assert {"name": ".github/workflows/ci.yml", "classification": "missing",
            "head_sha": SHA, "reason": "deleted_at_head"} in receipt["checks"]
    assert receipt["ignored_workflows"] == [".github/workflows/ci-renamed.yml"]
