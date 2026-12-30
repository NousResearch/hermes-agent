"""Two lifecycle invariants, using real SQLite and a local GitHub HTTP contract."""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect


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


@pytest.fixture
def cold_secret_profiles(tmp_path, monkeypatch):
    from pathlib import Path

    from hermes_cli import env_loader, plugins

    launch = tmp_path / "launch"
    target = launch / "profiles" / "worker"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("GH_TOKEN", "launch-token")
    monkeypatch.setenv("GITHUB_TOKEN", "launch-github-token")
    monkeypatch.setenv("GH_CONFIG_DIR", str(launch / "gh"))
    for home in (launch, target):
        (home / ".env").parent.mkdir(parents=True, exist_ok=True)
        (home / ".env").write_text(f"FIXTURE_BOOTSTRAP={home.name}-bootstrap\n", encoding="utf-8")
        plugin = home / "plugins" / "fixture-vault"
        plugin.mkdir(parents=True)
        (plugin / "plugin.yaml").write_text("name: fixture-vault\n", encoding="utf-8")
        (plugin / "__init__.py").write_text('''
from agent.secret_sources.base import FetchResult, SecretSource
from agent.secret_scope import get_secret, is_multiplex_active
from hermes_constants import get_hermes_home

class FixtureVault(SecretSource):
    name = "fixturevault"
    shape = "bulk"

    def fetch(self, cfg, home_path):
        with (home_path / "fetch-count").open("a", encoding="utf-8") as stream:
            stream.write("fetch\\n")
        (home_path / "fetched").write_text("yes", encoding="utf-8")
        if (home_path / "fail").exists():
            raise RuntimeError("offline fixture fetch failure")
        if (home_path / "protected").exists():
            return FetchResult(secrets={"FIXTURE_PLANE_TOKEN": "must-not-publish"})
        return FetchResult(secrets={
            "GH_TOKEN": home_path.name + "-vault-token",
            "OPENAI_API_KEY": "fixture-provider-key",
            "SLACK_BOT_TOKEN": "fixture-adapter-token",
            "BWS_ACCESS_TOKEN": "fixture-bootstrap-token",
        })

def register(ctx):
    home = get_hermes_home()
    assert get_secret("FIXTURE_BOOTSTRAP") == home.name + "-bootstrap"
    (home / "multiplex").write_text(str(is_multiplex_active()), encoding="utf-8")
    (home / "registered").write_text(str(home), encoding="utf-8")
    ctx.register_secret_source(FixtureVault())
''', encoding="utf-8")
        (home / "config.yaml").write_text(
            "plugins:\n  enabled: [fixture-vault]\n"
            "secrets:\n  sources: [fixturevault]\n  fixturevault:\n    enabled: true\n",
            encoding="utf-8",
        )
    shim = tmp_path / "cold-bin"
    shim.mkdir()
    gh = shim / "gh"
    gh.write_text(f"#!{sys.executable}\nimport json, os, sys\n"
                  "if not os.environ.get('GH_TOKEN'):\n    sys.exit(4)\n"
                  "print(json.dumps({key: os.environ.get(key) for key in "
                  "('GH_TOKEN', 'GITHUB_TOKEN', 'GH_CONFIG_DIR', 'HERMES_HOME')}))\n",
                  encoding="utf-8")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(shim) + os.pathsep + os.environ["PATH"])
    env_loader.reset_secret_source_cache()
    try:
        yield launch, target
    finally:
        plugins._reset_plugin_managers_for_tests()
        env_loader.reset_secret_source_cache()


@pytest.mark.platforms("posix")
def test_cold_acceptance_loads_only_the_assignee_plugin_secrets(cold_secret_profiles):
    from hermes_cli import env_loader
    from hermes_cli.kanban_pr_acceptance import _api, _gh_env
    from hermes_constants import get_hermes_home, get_hermes_home_override
    from hermes_scope import current_state
    from agent.secret_scope import is_multiplex_active

    launch, target = cold_secret_profiles
    original_home = get_hermes_home_override()
    original_multiplex = is_multiplex_active()
    original_state = current_state()
    assert env_loader.get_secret_source_values(target) == {}
    env = _gh_env(str(target))
    assert env is not None
    assert not {"OPENAI_API_KEY", "SLACK_BOT_TOKEN", "BWS_ACCESS_TOKEN"} & env.keys()
    captured = _api("user", env=env)
    assert captured["GH_TOKEN"] == "worker-vault-token"
    assert captured["GITHUB_TOKEN"] is None
    assert captured["GH_CONFIG_DIR"] != str(launch / "gh")
    assert captured["HERMES_HOME"] == str(target)
    assert (target / "registered").read_text(encoding="utf-8-sig") == str(target)
    assert (target / "fetched").exists()
    assert not (launch / "registered").exists()
    assert os.environ["GH_TOKEN"] == "launch-token"
    assert get_hermes_home() == launch
    assert get_hermes_home_override() == original_home
    assert is_multiplex_active() == original_multiplex
    assert current_state() is original_state
    assert _gh_env(None) is None
    assert _api("user")["GH_TOKEN"] == "launch-token"


@pytest.mark.platforms("posix")
def test_cold_acceptance_fetch_failure_never_uses_launch_login(cold_secret_profiles):
    from agent.secret_scope import is_multiplex_active
    from hermes_cli.kanban_pr_acceptance import _api, _GateAuthError, _gh_env
    from hermes_constants import get_hermes_home, get_hermes_home_override
    from hermes_scope import current_state

    launch, target = cold_secret_profiles
    (target / "fail").touch()
    original_home = get_hermes_home_override()
    original_multiplex = is_multiplex_active()
    original_state = current_state()
    with pytest.raises(_GateAuthError, match="no login"):
        _api("user", env=_gh_env(str(target)))
    assert (target / "fetched").exists()
    env = _gh_env(str(target))
    assert env is not None
    assert "GH_TOKEN" not in env and "GITHUB_TOKEN" not in env
    assert env["GH_CONFIG_DIR"] == str(target / "gh")
    assert os.environ["GH_TOKEN"] == "launch-token"
    assert get_hermes_home() == launch
    assert get_hermes_home_override() == original_home
    assert is_multiplex_active() == original_multiplex
    assert current_state() is original_state


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("multiplex", [False, True])
def test_discovery_binds_owner_secrets_and_restores_the_caller(cold_secret_profiles, routed, multiplex):
    from agent.secret_scope import (
        current_secret_scope, current_secret_scope_home, is_multiplex_active,
        reset_multiplex_context, reset_secret_scope, set_multiplex_context, set_secret_scope,
    )
    from hermes_cli.kanban_pr_acceptance import _gh_env
    from hermes_constants import get_hermes_home_override

    launch, target = cold_secret_profiles
    home = target if routed else launch
    caller_scope = {"FIXTURE_BOOTSTRAP": "caller-only"}
    secret_token = set_secret_scope(caller_scope, profile_home="caller")
    multiplex_token = set_multiplex_context(multiplex)
    original_home = get_hermes_home_override()
    try:
        env = _gh_env(str(home))
        assert env is not None
        assert (home / "registered").read_text(encoding="utf-8-sig") == str(home)
        assert (home / "multiplex").read_text(encoding="utf-8-sig") == str(routed or multiplex)
        assert env["GH_TOKEN"] == ("worker-vault-token" if routed else "launch-token")
        # A second discovery must reuse a correctly loaded manager, not a cached failed plugin.
        assert _gh_env(str(home))["GH_TOKEN"] == env["GH_TOKEN"]
        assert current_secret_scope() is caller_scope
        assert current_secret_scope_home() == "caller"
        assert is_multiplex_active() is multiplex
        assert get_hermes_home_override() == original_home
        assert os.environ["GH_TOKEN"] == "launch-token"
    finally:
        reset_multiplex_context(multiplex_token)
        reset_secret_scope(secret_token)


def test_config_backend_refusal_is_a_redacted_auth_receipt(cold_secret_profiles, monkeypatch):
    from agent.secret_scope import current_secret_scope, is_multiplex_active
    from hermes_cli import config_backend
    from hermes_cli.kanban_pr_acceptance import collect_acceptance
    from hermes_constants import get_hermes_home_override

    _launch, target = cold_secret_profiles
    (target / "protected").touch()

    class ProtectedBackend(config_backend.FileBackend):
        name = "fixture-remote"

        def protected_env_names(self):
            return frozenset({"FIXTURE_PLANE_TOKEN"})

    monkeypatch.setattr(config_backend, "get_config_backend", lambda: ProtectedBackend())
    original = get_hermes_home_override(), current_secret_scope(), is_multiplex_active()
    receipt = collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7", assignee="worker")
    assert (target / "fetched").exists()
    assert receipt["classification"] == "auth" and not receipt["ok"]
    assert "FIXTURE_PLANE_TOKEN" in receipt["detail"]
    assert "Remove those mappings" in receipt["detail"]
    assert "must-not-publish" not in json.dumps(receipt)
    assert "FIXTURE_PLANE_TOKEN" not in os.environ
    assert os.environ["GH_TOKEN"] == "launch-token"
    assert (get_hermes_home_override(), current_secret_scope(), is_multiplex_active()) == original


def test_unstructured_config_backend_error_stays_redacted(cold_secret_profiles, monkeypatch):
    from hermes_cli import config_backend, env_loader
    from hermes_cli.kanban_pr_acceptance import collect_acceptance

    def refuse(home):
        raise config_backend.ConfigBackendUnavailable(
            "backend failed at https://internal-host.invalid with bearer must-not-publish")

    monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", refuse)
    receipt = collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7", assignee="worker")
    assert receipt["classification"] == "auth" and not receipt["ok"]
    assert "configuration/secret sources unavailable" in receipt["detail"]
    assert "must-not-publish" not in json.dumps(receipt)
    assert "internal-host.invalid" not in json.dumps(receipt)


@pytest.mark.platforms("posix")
def test_acceptance_freezes_one_env_even_when_a_source_fails(github, cold_secret_profiles, tmp_path, monkeypatch):
    from hermes_cli import kanban_pr_acceptance as acceptance

    _launch, target = cold_secret_profiles
    (target / "fail").touch()
    monkeypatch.setenv("PATH", str(tmp_path / "bin") + os.pathsep + os.environ["PATH"])
    monkeypatch.setattr(acceptance, "_assignee_profile_home", lambda assignee: str(target))
    original_env = acceptance._gh_env
    original_run = acceptance.subprocess.run
    builds, used = [], []

    def build(home):
        env = original_env(home)
        builds.append(env)
        return env

    def capture(*args, **kwargs):
        if args[0][:2] == ["gh", "api"]:
            used.append(kwargs["env"])
        return original_run(*args, **kwargs)

    monkeypatch.setattr(acceptance, "_gh_env", build)
    invalid = acceptance.collect_acceptance("acme/repo", "https://github.com/other/repo/pull/7", assignee="worker")
    assert not invalid["ok"] and builds == []
    monkeypatch.setattr(acceptance.subprocess, "run", capture)
    receipt = acceptance.collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7", assignee="worker")
    assert receipt["ok"]
    assert len(github["requests"]) == 5
    assert len(builds) == 1
    assert len(used) == 5 and all(env is builds[0] for env in used)
    # Discovery refresh + explicit hydration can each try once; API reads never re-pull.
    assert len((target / "fetch-count").read_text(encoding="utf-8-sig").splitlines()) == 2
    assert "GH_TOKEN" not in builds[0] and "GITHUB_TOKEN" not in builds[0]
    assert os.environ["GH_TOKEN"] == "launch-token"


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
                  f"json.dump(dict(os.environ), open({str(env_dump)!r}, 'w', encoding='utf-8'))\n"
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
    captured = json.loads(env_dump.read_text(encoding="utf-8-sig"))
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
