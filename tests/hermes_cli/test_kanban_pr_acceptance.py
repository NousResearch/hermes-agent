"""Two lifecycle invariants, using real SQLite and a local GitHub HTTP contract."""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect
from hermes_cli.kanban_pr_acceptance import collect_acceptance


@pytest.fixture
def github(tmp_path, monkeypatch):
    state = {"conclusion": "success", "head": "a" * 40, "reads": 0, "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"].append(self.path)
            sha = state["head"]
            if self.path == "/graphql":
                value = {"data": {"repository": {"pullRequest": {
                    "headRefOid": sha, "baseRefName": "main", "state": "OPEN",
                    "baseRef": {"branchProtectionRule": {"requiredStatusChecks": [
                        {"context": "required", "app": {"databaseId": state.get("required_app", 1)}}]}}}}}}
            elif "/rules/branches/" in self.path:
                value = [[]]
            elif "/check-runs" in self.path:
                run = {"id": 42, "name": "required", "head_sha": sha,
                       "app": {"id": 1}, "status": "in_progress" if state["conclusion"] == "pending" else "completed", "conclusion": state["conclusion"],
                       "html_url": "https://github.com/acme/repo/actions/runs/42"}
                if state.get("stale"):
                    run["head_sha"] = "b" * 40
                runs = state.get("runs", [] if state.get("missing") else [run])
                value = [{"total_count": 100 + len(runs), "check_runs": [
                    {**run, "id": 1000 + i, "name": "optional", "conclusion": "skipped"}
                    for i in range(100)]}, {"total_count": 100 + len(runs), "check_runs": runs}]
                if state.get("race"):
                    state["race"]()
                if state.get("head_change"):
                    state["head"] = "b" * 40
            elif state.get("broken") and state["broken"] in self.path:
                self.send_error(502)
                return
            elif "/actions/runs" in self.path:
                value = [{"total_count": len(state["workflows"]), "workflow_runs": [
                    {"check_suite_id": suite, "workflow_id": workflow, "event": event}
                    for suite, (workflow, event) in state["workflows"].items()]}]
            elif "/check-suites/" in self.path:
                value = {"conclusion": state.get("suites", {}).get(self.path.rsplit("/", 1)[1], "failure")}
            elif "/statuses" in self.path:
                value = [[]]
            elif "/pulls/" in self.path:
                value = {"head": {"sha": sha}, "base": {"ref": "main"}, "state": "open"}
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
                  "print(urllib.request.urlopen(u).read().decode())\n")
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


def _run(run_id, conclusion, suite, app=1, name="required", started="2026-11-10T21:00:00Z"):
    return {"id": run_id, "name": name, "head_sha": "a" * 40, "app": {"id": app}, "check_suite": {"id": suite},
            "status": "completed" if conclusion else "queued", "conclusion": conclusion, "started_at": started}


# Suites 101 and 102 are two runs of one workflow, 201 is another workflow of the same app, 301 a
# manual run of the first workflow. Suite 900 is in no workflow listing.
_WORKFLOWS = {101: (11, "pull_request"), 102: (11, "pull_request"), 201: (22, "pull_request"), 301: (11, "workflow_dispatch")}


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("runs, classification, judged, faults", [
    pytest.param([_run(41, "cancelled", 101), _run(42, "success", 102)], "success", [42], {}, id="green-rerun"),
    pytest.param([_run(42, "success", 102), _run(41, "cancelled", 101)], "success", [42], {}, id="page-order"),
    # Cancelled while queued: its start stamp postdates the replacement that cancelled it.
    pytest.param([_run(41, "cancelled", 101, started="2026-11-10T21:05:00Z"), _run(42, "success", 102)],
                 "success", [42], {}, id="late-cancel-stamp"),
    pytest.param([_run(41, "success", 101), _run(42, "failure", 102)], "failure", [42], {}, id="failed-rerun"),
    pytest.param([_run(41, "success", 101), _run(42, None, 102)], "pending", [42], {}, id="queued-rerun"),
    # One app, two workflows (or triggers) with the same job name: both are current.
    pytest.param([_run(41, "failure", 101), _run(42, "success", 201)], "failure", [41, 42], {}, id="other-workflow-failed"),
    pytest.param([_run(41, None, 101), _run(42, "success", 201)], "pending", [41, 42], {}, id="other-workflow-queued"),
    pytest.param([_run(41, "failure", 101), _run(42, "success", 301)], "failure", [41, 42], {}, id="manual-run"),
    # Workflow unknown: nothing is dropped, so the older result still refuses.
    pytest.param([_run(41, "failure", 101), _run(42, "success", 900)], "failure", [41, 42], {}, id="unknown-workflow"),
    pytest.param([_run(41, "cancelled", 101), _run(42, "success", 102)], "infra", [41, 42],
                 {"broken": "/actions/runs"}, id="workflow-lookup-failed"),
    # Unpinned context: one app's newer success never hides another app's failure.
    pytest.param([_run(41, "failure", 101), _run(42, "success", 900, app=2)], "failure", [41, 42],
                 {"required_app": None}, id="other-app-failed"),
    # A gate failing because its run was cancelled waits for the replacement; any other failure,
    # or one whose suite cannot be read, stays a failure.
    pytest.param([_run(42, "failure", 102)], "pending", [42], {"suites": {"102": "cancelled"}}, id="gate-cancelled"),
    pytest.param([_run(42, "failure", 102)], "failure", [42], {}, id="gate-failed"),
    pytest.param([_run(42, "failure", 102)], "failure", [42], {"broken": "/check-suites/"}, id="suite-lookup-failed"),
    pytest.param([_run(41, "failure", 201), _run(42, "failure", 102)], "failure", [41, 42],
                 {"suites": {"201": "cancelled"}}, id="cancelled-gate-beside-failure"),
])
def test_only_a_newer_run_of_the_same_workflow_supersedes(github, runs, classification, judged, faults):
    """A rerun on the same head supersedes its workflow's earlier attempt (#122688), and nothing else."""
    github.update(runs=runs, workflows=_WORKFLOWS, **faults)
    with connect() as conn:
        tid = kb.create_task(conn, title="rerun", completion_contract="acme/repo")
        accepted = kb.complete_task(conn, tid, result="done", metadata={
            "published_pr": "https://github.com/acme/repo/pull/7"})
        receipt = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0])
        assert (receipt["classification"], sorted(c["id"] for c in receipt["checks"])) == (classification, judged)
        assert accepted is (classification == "success")
        assert (kb.get_task(conn, tid).status == "done") is accepted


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


# --- #167148: a failed acceptance read names its cause instead of one generic "infra" ---

_PR_URL = "https://github.com/acme/repo/pull/7"


def _gh_shim(tmp_path, monkeypatch, body: str) -> None:
    """Install a ``gh`` on PATH that runs ``body`` (Python source) — no server needed.

    PATH is replaced outright, so an accidental real ``gh`` can never answer.
    """
    shim = tmp_path / "bin"
    shim.mkdir(exist_ok=True)
    gh = shim / "gh"
    gh.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(shim))


def _receipt(tmp_path, monkeypatch) -> dict:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    return collect_acceptance("acme/repo", _PR_URL)


@pytest.mark.platforms("posix")
def test_acceptance_without_gh_is_config_not_infra(tmp_path, monkeypatch):
    """A missing ``gh`` binary is a fixable install/config problem, not a blip to retry."""
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    receipt = _receipt(tmp_path, monkeypatch)
    assert receipt["ok"] is False
    assert receipt["classification"] == "config"
    assert "FileNotFoundError" in receipt["detail"] and "gh not on PATH" in receipt["detail"]
    assert "endpoint graphql" in receipt["detail"]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("exit_code", [0, 1])
def test_acceptance_graphql_error_envelope_names_the_error_type(tmp_path, monkeypatch, exit_code):
    """gh prints the GraphQL envelope even when it exits non-zero; its ``type`` must survive
    (with the endpoint) instead of the collapsed "evidence unavailable … retry" text."""
    _gh_shim(tmp_path, monkeypatch,
             "import json, sys\n"
             "print(json.dumps({'data': {'repository': None}, 'errors': [{'type': 'NOT_FOUND'}]}))\n"
             f"sys.exit({exit_code})")
    receipt = _receipt(tmp_path, monkeypatch)
    assert receipt["classification"] == "malformed_response"
    assert "GraphQL errors: NOT_FOUND" in receipt["detail"]
    assert "endpoint graphql" in receipt["detail"]
    assert "stderr" not in receipt["detail"]


@pytest.mark.platforms("posix")
def test_acceptance_shape_drift_names_the_exception_class_and_phase(tmp_path, monkeypatch):
    """``["data"]["repository"]`` missing is shape drift: a KeyError, not a transient blip."""
    _gh_shim(tmp_path, monkeypatch, "import json\nprint(json.dumps({'data': {}}))")
    receipt = _receipt(tmp_path, monkeypatch)
    assert receipt["classification"] == "malformed_response"
    assert "KeyError" in receipt["detail"] and "endpoint graphql" in receipt["detail"]


@pytest.mark.platforms("posix")
def test_acceptance_non_json_stdout_is_malformed_response(tmp_path, monkeypatch):
    _gh_shim(tmp_path, monkeypatch, "print('not json at all')")
    receipt = _receipt(tmp_path, monkeypatch)
    assert receipt["classification"] == "malformed_response"
    assert "JSONDecodeError" in receipt["detail"] and "endpoint graphql" in receipt["detail"]


@pytest.mark.platforms("posix")
def test_acceptance_empty_check_run_page_names_the_check_runs_phase(tmp_path, monkeypatch):
    """An empty pagination page (``pages[0]["total_count"]``) is an IndexError naming the
    phase that consumed it — the repository/PR read itself succeeded."""
    _gh_shim(tmp_path, monkeypatch,
             "import json, sys\n"
             "graphql = {'data': {'repository': {'pullRequest': {\n"
             "    'headRefOid': 'a' * 40, 'baseRefName': 'main', 'state': 'OPEN',\n"
             "    'baseRef': {'branchProtectionRule': {'requiredStatusChecks': [\n"
             "        {'context': 'required', 'app': {'databaseId': 1}}]}}}}}}\n"
             "endpoint = sys.argv[2]\n"
             "print(json.dumps(graphql if endpoint == 'graphql' else ([] if 'check-runs' in endpoint else [[]])))")
    receipt = _receipt(tmp_path, monkeypatch)
    assert receipt["classification"] == "malformed_response"
    assert "IndexError" in receipt["detail"] and "endpoint check-runs" in receipt["detail"]


@pytest.mark.platforms("posix")
def test_acceptance_unexpected_gh_exit_is_infra_with_the_class_and_phase(tmp_path, monkeypatch):
    """A non-auth, non-GraphQL gh failure stays retryable but names its class and endpoint."""
    _gh_shim(tmp_path, monkeypatch, "import sys\nsys.stderr.write('network unreachable')\nsys.exit(1)")
    receipt = _receipt(tmp_path, monkeypatch)
    assert receipt["classification"] == "infra"
    assert "CalledProcessError" in receipt["detail"] and "endpoint graphql" in receipt["detail"]
    # gh's stderr can carry host/credential detail and must never be persisted.
    assert "network unreachable" not in receipt["detail"]
