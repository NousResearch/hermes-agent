"""Plan-limited private repositories: GitHub refuses branch rules with a structured plan-feature
response instead of an auth error. Only that exact response, on a verified private repository,
may consult the operator's ``kanban.pr_acceptance.plan_limited_required_checks`` policy in Hermes
managed config (never a profile's config.yaml); every other 401/403/404/5xx stays fail-closed,
and the local policy only adds requirements to whatever GitHub still reports.

Exercises the native completion boundary with real SQLite, a real ``gh`` subprocess (a shim
replaying gh's stdout/stderr/exit shape, as observed from gh 2.106 against a plan-limited private
repository) and real managed and profile ``config.yaml`` files (written as JSON, a YAML subset;
the profile files exist only to prove they are never consulted).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import zlib
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect

PR = "https://github.com/acme/repo/pull/7"
HEAD = "a" * 40
PLAN_MESSAGE = "Upgrade to GitHub Pro or make this repository public to enable this feature."
SECRET = "ghp_leakcanary0123456789"
PLAN_BODY = json.dumps([{"message": PLAN_MESSAGE, "status": "403",
                         "documentation_url": "https://docs.github.com/rest/repos/rules"}])
REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.platforms("posix")


def _failure(status: int, body: str) -> dict:
    return {"exit": 1, "stdout": body, "stderr": f"gh: refused (HTTP {status}) token={SECRET}\n"}


def _run(name: str, *, conclusion: str | None = "success", app: int = 15368, sha: str = HEAD,
         status: str = "completed", run_id: int | None = None) -> dict:
    return {"id": zlib.crc32(name.encode()) if run_id is None else run_id, "name": name, "head_sha": sha, "app": {"id": app},
            "status": status, "conclusion": conclusion,
            "html_url": f"https://github.com/acme/repo/actions/runs/{name}"}


def _checks(*items, repo="acme/repo", base="main"):
    return {"kanban": {"pr_acceptance": {"plan_limited_required_checks": {
        repo: {base: [{"context": c, "app_id": a} for c, a in items]}}}}}


VALID = _checks(("ci/test", 15368))


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A launch home, an assignee profile ``b`` with its own gh login, a managed scope dir and a
    scripted gh."""
    launch = tmp_path / "home"
    launch.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(launch))
    assignee = launch / "profiles" / "b"
    assignee.mkdir(parents=True)
    (assignee / ".env").write_text("GH_TOKEN=b-token\n", encoding="utf-8")
    monkeypatch.setenv("GH_TOKEN", "launch-token")
    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))

    scenario_file = tmp_path / "scenario.json"
    log_file = tmp_path / "gh.log"
    shim = tmp_path / "bin"
    shim.mkdir()
    gh = shim / "gh"
    gh.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        f"s = json.load(open({str(scenario_file)!r}))\n"
        "endpoint = sys.argv[2]\n"
        f"with open({str(log_file)!r}, 'a') as f:\n"
        "    f.write(json.dumps({'endpoint': endpoint, 'token': os.environ.get('GH_TOKEN'),"
        " 'argv': sys.argv[1:]}) + '\\n')\n"
        "key = next(k for k in ('graphql', '/rules/branches/', '/check-runs', '/statuses', '/pulls/')"
        " if k in endpoint)\n"
        "r = s[key]\n"
        "if isinstance(r, dict) and 'exit' in r:\n"
        "    sys.stdout.write(r['stdout']); sys.stderr.write(r['stderr']); sys.exit(r['exit'])\n"
        "print(json.dumps(r))\n")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(shim) + os.pathsep + os.environ["PATH"])

    state = {"private": True, "remote_required": [], "rules": _failure(403, PLAN_BODY),
             "runs": [_run("ci/test")], "statuses": [], "base": "main", "pull_head": HEAD,
             "pull_base": None, "overrides": {}}

    def write_scenario():
        log_file.unlink(missing_ok=True)
        repository = {"pullRequest": {
            "headRefOid": HEAD, "baseRefName": state["base"], "state": "OPEN",
            "baseRef": {"branchProtectionRule": (
                {"requiredStatusChecks": state["remote_required"]} if state["remote_required"] else None)}}}
        if state["private"] is not None:
            repository["isPrivate"] = state["private"]
        scenario_file.write_text(json.dumps({
            "graphql": {"data": {"repository": repository}},
            "/rules/branches/": state["rules"],
            "/check-runs": [{"total_count": len(state["runs"]), "check_runs": state["runs"]}],
            "/statuses": [state["statuses"]],
            "/pulls/": {"head": {"sha": state["pull_head"]}, "base": {"ref": state["pull_base"] or state["base"]},
                        "state": "open"},
        } | state["overrides"]), encoding="utf-8")

    def policy(home, value):
        (home / "config.yaml").write_text(json.dumps(value), encoding="utf-8")

    def calls():
        return [json.loads(line) for line in log_file.read_text().splitlines()] if log_file.exists() else []

    def complete(assignee_name="b"):
        write_scenario()
        with connect() as conn:
            tid = kb.create_task(conn, title="Publish", completion_contract="acme/repo",
                                 assignee=assignee_name)
            ok = kb.complete_task(conn, tid, result="done", metadata={"published_pr": PR})
            task = kb.get_task(conn, tid)
            receipt = json.loads(conn.execute(
                "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance' "
                "ORDER BY id DESC", (tid,)).fetchone()[0])
        assert (task.status == "done") is ok
        # Whatever the outcome, gh's stderr (credential material) never reaches durable state.
        assert SECRET not in json.dumps(receipt) and SECRET not in (task.last_failure_error or "")
        return ok, receipt, task, calls()

    kb.init_db()
    return {"state": state, "launch": launch, "assignee": assignee, "managed": managed,
            "policy": policy, "complete": complete, "write_scenario": write_scenario}


def test_plan_limited_private_repo_without_policy_blocks_with_capability_recovery(world):
    ok, receipt, task, calls = world["complete"]()
    assert not ok and task.status != "done"
    assert receipt["classification"] == "plan_unavailable"
    assert "plan_limited_required_checks" in receipt["recovery"]
    assert "acme/repo" in receipt["detail"] and "'main'" in receipt["detail"]
    # Nothing was inferred from the green run that exists on the head.
    assert not any("/check-runs" in c["endpoint"] for c in calls)
    assert "plan_unavailable" in (task.last_failure_error or "")


def test_plan_limited_private_repo_with_policy_accepts_exact_head_evidence(world):
    world["policy"](world["managed"], VALID)
    ok, receipt, _task, calls = world["complete"]()
    assert ok, receipt
    assert receipt["classification"] == "success"
    assert receipt["required"] == [{"context": "ci/test", "app_id": 15368}]
    assert receipt["policy"]["rulesets"] == "plan_unavailable"
    assert receipt["policy"]["source"] == "managed config"
    assert receipt["policy"]["local_required"] == [{"context": "ci/test", "app_id": 15368}]
    # Every read ran as the assignee's own login; pagination stayed complete; the final
    # head/base re-read happened.
    assert {c["token"] for c in calls} == {"b-token"}
    paged = [c for c in calls if any(k in c["endpoint"] for k in ("/rules/", "/check-runs", "/statuses"))]
    assert paged and all({"--paginate", "--slurp"} <= set(c["argv"]) for c in paged)
    assert calls[-1]["endpoint"].startswith("repos/acme/repo/pulls/7")


@pytest.mark.parametrize("rules, expected", [
    # Ordinary auth/API refusals keep their existing fail-closed classification.
    (_failure(403, json.dumps([{"message": "Resource not accessible by integration", "status": "403"}])), "auth"),
    (_failure(401, json.dumps([{"message": "Bad credentials", "status": "401"}])), "auth"),
    (_failure(404, json.dumps([{"message": "Not Found", "status": "404"}])), "auth"),
    # The plan wording is only recognized as the exact structured 403 body.
    (_failure(404, PLAN_BODY), "auth"),
    (_failure(403, json.dumps([{"message": PLAN_MESSAGE + " ", "status": "403"}])), "auth"),
    (_failure(403, json.dumps([{"message": PLAN_MESSAGE, "status": "404"}])), "auth"),
    (_failure(403, json.dumps([{"message": PLAN_MESSAGE}])), "auth"),
    (_failure(403, json.dumps([{"message": PLAN_MESSAGE}, {"message": PLAN_MESSAGE}])), "auth"),
    (_failure(403, "[]"), "auth"),
    (_failure(403, "not json " + PLAN_MESSAGE), "auth"),
    # Without gh's HTTP status line the refusal is not an HTTP 403 at all.
    ({"exit": 1, "stdout": PLAN_BODY, "stderr": f"gh: {PLAN_MESSAGE} token={SECRET}\n"}, "infra"),
    ({"exit": 1, "stdout": json.dumps({"message": "Server Error"}),
      "stderr": f"gh: Server Error (HTTP 502) {SECRET}\n"}, "infra"),
])
def test_only_the_exact_plan_response_reaches_the_local_policy(world, rules, expected):
    world["policy"](world["managed"], VALID)
    world["state"]["rules"] = rules
    ok, receipt, _task, _calls = world["complete"]()
    assert not ok
    assert receipt["classification"] == expected
    assert "policy" not in receipt


@pytest.mark.parametrize("body", [
    json.dumps({"message": PLAN_MESSAGE, "status": "403"}),   # gh without --slurp: a bare object
    json.dumps([{"message": PLAN_MESSAGE, "status": 403}]),   # numeric status
])
def test_equivalent_plan_body_shapes_are_recognized(world, body):
    world["policy"](world["managed"], VALID)
    world["state"]["rules"] = _failure(403, body)
    ok, receipt, _task, _calls = world["complete"]()
    assert ok, receipt


@pytest.mark.parametrize("private", [False, None])
def test_repository_not_verified_private_never_uses_the_plan_fallback(world, private):
    world["policy"](world["managed"], VALID)
    world["state"]["private"] = private
    ok, receipt, _task, _calls = world["complete"]()
    assert not ok and receipt["classification"] == "auth"
    assert "policy" not in receipt


@pytest.mark.parametrize("endpoint", ["graphql", "/check-runs", "/statuses", "/pulls/"])
def test_plan_response_on_any_other_endpoint_stays_auth(world, endpoint):
    world["policy"](world["managed"], VALID)
    world["state"]["rules"] = [[]]
    world["state"]["remote_required"] = [{"context": "ci/test", "app": {"databaseId": 15368}}]
    world["state"]["overrides"] = {endpoint: _failure(403, PLAN_BODY)}
    ok, receipt, _task, _calls = world["complete"]()
    assert not ok and receipt["classification"] == "auth"
    assert "policy" not in receipt


@pytest.mark.parametrize("config", [
    {},
    {"kanban": {"pr_acceptance": {}}},
    _checks(("ci/test", 15368), repo="acme/other"),
    _checks(("ci/test", 15368), base="release"),
])
def test_policy_for_another_repo_or_base_is_missing(world, config):
    world["policy"](world["managed"], config)
    ok, receipt, _task, _calls = world["complete"]()
    assert not ok and receipt["classification"] == "plan_unavailable"
    assert "no local required-check policy" in receipt["detail"]


def test_repository_key_matches_case_insensitively(world):
    world["policy"](world["managed"], _checks(("ci/test", 15368), repo="ACME/Repo"))
    ok, receipt, _task, _calls = world["complete"]()
    assert ok, receipt


@pytest.mark.parametrize("node", [
    [],                                                 # empty list
    "ci/test",                                          # not a list
    [{"context": "ci/test"}],                           # no app pin
    [{"context": "ci/test", "app_id": None}],
    [{"context": "ci/test", "app_id": -1}],
    [{"context": "ci/test", "app_id": 0}],
    [{"context": "ci/test", "app_id": True}],
    [{"context": "ci/test", "app_id": "15368"}],
    [{"context": "", "app_id": 15368}],
    [{"context": "  ", "app_id": 15368}],
    [{"context": "ci/test", "app_id": 15368, "optional": True}],
    ["ci/test"],
])
def test_malformed_policy_blocks(world, node):
    world["policy"](world["managed"], {"kanban": {"pr_acceptance": {
        "plan_limited_required_checks": {"acme/repo": {"main": node}}}}})
    ok, receipt, _task, calls = world["complete"]()
    assert not ok and receipt["classification"] == "plan_unavailable"
    assert "invalid" in receipt["detail"]
    assert not any("/check-runs" in c["endpoint"] for c in calls)


@pytest.mark.parametrize("document", [
    "kanban: [unclosed\n",
    json.dumps({"kanban": ["pr_acceptance"]}),
    json.dumps({"kanban": {"pr_acceptance": {"plan_limited_required_checks": ["acme/repo"]}}}),
    json.dumps({"kanban": {"pr_acceptance": {"plan_limited_required_checks": {"acme/repo": ["main"]}}}}),
    json.dumps({"kanban": {"pr_acceptance": {"plan_limited_required_checks": {
        "acme/repo": {"main": [{"context": "a", "app_id": 1}]},
        "ACME/Repo": {"main": [{"context": "b", "app_id": 2}]}}}}}),
    # An unquoted YAML branch name that parses as a number is reported, not silently unmatched.
    "kanban:\n  pr_acceptance:\n    plan_limited_required_checks:\n      acme/repo:\n"
    "        1.0:\n          - {context: ci/test, app_id: 15368}\n",
])
def test_unreadable_or_ambiguous_policy_document_blocks(world, document):
    (world["managed"] / "config.yaml").write_text(document, encoding="utf-8")
    ok, receipt, _task, _calls = world["complete"]()
    assert not ok and receipt["classification"] == "plan_unavailable"
    assert "invalid" in receipt["detail"]


@pytest.mark.parametrize("run, expected", [
    (_run("ci/test", conclusion="failure"), "failure"),
    (_run("ci/test", conclusion="neutral"), "infra"),
    (_run("ci/test", conclusion="skipped"), "infra"),
    (_run("ci/test", conclusion="cancelled"), "infra"),
    (_run("ci/test", conclusion=None, status="in_progress"), "pending"),
    (_run("ci/test", app=999), "missing"),               # right name, wrong App
    (_run("ci/test", sha="b" * 40), "stale"),            # evidence for another head
    (_run("ci/other"), "missing"),                       # required context absent
])
def test_fallback_requirements_reject_negative_evidence(world, run, expected):
    world["policy"](world["managed"], VALID)
    world["state"]["runs"] = [run]
    ok, receipt, _task, _calls = world["complete"]()
    assert not ok and receipt["classification"] == expected


def test_fallback_pinned_context_is_not_satisfied_by_a_commit_status(world):
    world["policy"](world["managed"], VALID)
    world["state"]["runs"] = []
    world["state"]["statuses"] = [{"id": 5, "context": "ci/test", "state": "success",
                                   "target_url": "https://example.invalid"}]
    ok, receipt, _task, _calls = world["complete"]()
    assert not ok and receipt["classification"] == "unverifiable_app"


@pytest.mark.parametrize("change", [{"pull_head": "b" * 40}, {"pull_base": "release"}])
def test_fallback_rechecks_head_and_base(world, change):
    world["policy"](world["managed"], VALID)
    world["state"].update(change)
    ok, receipt, _task, _calls = world["complete"]()
    assert not ok and receipt["classification"] == "stale"


def test_local_policy_is_unioned_with_readable_remote_requirements(world):
    world["policy"](world["managed"], VALID)
    world["state"]["remote_required"] = [{"context": "remote/lint", "app": {"databaseId": 15368}}]
    ok, receipt, _task, _calls = world["complete"]()
    assert not ok, "the local policy must not replace the remote requirement"
    assert {r["context"] for r in receipt["required"]} == {"ci/test", "remote/lint"}
    world["state"]["runs"] = [_run("ci/test"), _run("remote/lint")]
    ok, receipt, _task, _calls = world["complete"]()
    assert ok, receipt


@pytest.mark.parametrize("base, declared", [("release/2026", "release/2026"), ("release/2026", "release")])
def test_base_branch_containing_a_slash_matches_only_its_exact_key(world, base, declared):
    world["policy"](world["managed"], _checks(("ci/test", 15368), base=declared))
    world["state"]["base"] = base
    ok, receipt, _task, calls = world["complete"]()
    assert ok is (base == declared), receipt
    if not ok:
        assert receipt["classification"] == "plan_unavailable"
    assert any("/rules/branches/release%2F2026" in c["endpoint"] for c in calls)


def test_same_context_pinned_to_different_apps_locally_and_remotely_requires_both(world):
    world["policy"](world["managed"], VALID)
    world["state"]["remote_required"] = [{"context": "ci/test", "app": {"databaseId": 4242}}]
    ok, receipt, _task, _calls = world["complete"]()
    assert not ok and receipt["classification"] == "missing"
    assert {(r["context"], r["app_id"]) for r in receipt["required"]} == {("ci/test", 4242),
                                                                          ("ci/test", 15368)}
    world["state"]["runs"] = [_run("ci/test", app=4242, run_id=1)]
    ok, receipt, _task, _calls = world["complete"]()
    assert not ok and receipt["classification"] == "missing"
    world["state"]["runs"] = [_run("ci/test", app=4242, run_id=1), _run("ci/test", run_id=2)]
    ok, receipt, _task, _calls = world["complete"]()
    assert ok, receipt


def test_credentials_follow_the_card_while_the_policy_stays_managed(world):
    world["policy"](world["managed"], VALID)
    ok, receipt, _task, calls = world["complete"](assignee_name=None)
    assert ok, receipt
    assert {c["token"] for c in calls} == {"launch-token"}
    assert receipt["policy"]["source"] == "managed config"


# --- trust boundary: only managed config, which agents cannot write, declares the policy -------

@pytest.mark.parametrize("profiles", [("assignee",), ("launch",), ("assignee", "launch")])
def test_profile_config_policy_is_never_honored(world, profiles):
    """Agents can write their own profile's config.yaml, so a policy declared there (by an agent
    or anyone else) must not open the fallback, for an assigned or an unassigned card."""
    for profile in profiles:
        world["policy"](world[profile], VALID)
    for assignee_name in ("b", None):
        ok, receipt, _task, calls = world["complete"](assignee_name=assignee_name)
        assert not ok and receipt["classification"] == "plan_unavailable"
        assert "no local required-check policy" in receipt["detail"]
        assert "managed config" in receipt["detail"]
        assert not any("/check-runs" in c["endpoint"] for c in calls)


@pytest.mark.parametrize("managed_base", ["main", "release"])
def test_profile_config_cannot_add_to_or_replace_a_managed_policy(world, managed_base):
    world["policy"](world["managed"], _checks(("ci/test", 15368), ("ci/security", 15368),
                                              base=managed_base))
    for profile in ("assignee", "launch"):
        world["policy"](world[profile], _checks(("ci/test", 15368), base="main"))
    ok, receipt, _task, _calls = world["complete"]()
    assert not ok
    if managed_base == "main":
        assert receipt["classification"] == "missing"
        assert {r["context"] for r in receipt["required"]} == {"ci/test", "ci/security"}
    else:
        assert receipt["classification"] == "plan_unavailable"


@pytest.mark.parametrize(("document", "detail"), [
    (None, "no local required-check policy"),
    ("", "no local required-check policy"),
    (json.dumps({"kanban": {"pr_acceptance": {}}}), "no local required-check policy"),
    # A strict managed load reports a non-mapping root as malformed rather than empty.
    ("- a\n- list\n", "malformed"),
    ('"a string"\n', "malformed"),
    ("42\n", "malformed"),
])
def test_absent_or_nonmapping_managed_config_refuses_with_no_weaker_source(world, document, detail):
    world["policy"](world["assignee"], VALID)
    world["policy"](world["launch"], VALID)
    if document is not None:
        (world["managed"] / "config.yaml").write_text(document, encoding="utf-8")
    ok, receipt, _task, calls = world["complete"]()
    assert not ok and receipt["classification"] == "plan_unavailable"
    assert detail in receipt["detail"]
    assert not any("/check-runs" in c["endpoint"] for c in calls)


@pytest.mark.parametrize("content", [b"kanban: [unclosed\n", b"\xff\xfe\xfa not utf-8"])
def test_unreadable_managed_config_fails_closed_with_no_weaker_source(world, content):
    world["policy"](world["assignee"], VALID)
    world["policy"](world["launch"], VALID)
    (world["managed"] / "config.yaml").write_bytes(content)
    ok, receipt, _task, _calls = world["complete"]()
    assert not ok and receipt["classification"] == "plan_unavailable"
    assert "invalid" in receipt["detail"]


def test_unreadable_managed_config_path_fails_closed(world):
    (world["managed"] / "config.yaml").mkdir()
    ok, receipt, _task, _calls = world["complete"]()
    assert not ok and receipt["classification"] == "plan_unavailable"
    assert "invalid" in receipt["detail"]


# --- a frozen-config managed worker completing a card ----------------------------------------

def test_frozen_worker_snapshot_never_supplies_the_policy(world):
    """A managed worker's frozen session config is that session's, not operator policy: its
    snapshot policy is ignored, and the live managed file is read."""
    world["write_scenario"]()
    script = textwrap.dedent(f"""
        import json
        from agent.safe_worker_policy import _bind_worker_config
        _bind_worker_config({json.dumps(VALID)})
        from hermes_cli import kanban_db as kb
        from hermes_cli.kanban_db_connect import connect
        from pathlib import Path

        def complete():
            with connect() as conn:
                tid = kb.create_task(conn, title="Publish", completion_contract="acme/repo", assignee="b")
                ok = kb.complete_task(conn, tid, result="done", metadata={{"published_pr": {PR!r}}})
                receipt = json.loads(conn.execute(
                    "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance' "
                    "ORDER BY id DESC", (tid,)).fetchone()[0])
            return ok, receipt["classification"]

        first = complete()
        Path({str(world["managed"] / "config.yaml")!r}).write_text({json.dumps(json.dumps(VALID))})
        second = complete()
        print(json.dumps([first, second]))
    """)
    result = subprocess.run([sys.executable, "-c", script], cwd=REPO_ROOT, capture_output=True,
                            text=True, timeout=120, env=dict(os.environ), check=False)
    assert result.returncode == 0, result.stderr[-2000:]
    first, second = json.loads(result.stdout.strip().splitlines()[-1])
    assert first == [False, "plan_unavailable"], "the worker's own snapshot must not relax the gate"
    assert second == [True, "success"], "the live managed policy applies inside a frozen worker"
