"""Which GitHub identity PR acceptance reads with, and how a refusal is reported.

``GITHUB_TOKEN`` in a profile's ``.env`` is the Skills Hub token; gh prefers a token env var over
its stored login, so re-adding it hid a working login behind a token that cannot see private repos.
Everything here is synthetic: fake tokens and a fake ``gh`` with real gh's identity precedence.
"""
import json
import logging
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_multiplex_active, set_secret_scope
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_pr_acceptance as acceptance
from hermes_cli.kanban import run_slash
from hermes_cli.kanban_db_connect import connect
from hermes_cli.kanban_db_respawn_guard import check_respawn_guard
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

SKILLS = "fake-skills-hub-token-000"  # cannot see the private repo
STORED = "fake-stored-login-111"
DELIBERATE = "fake-deliberate-token-222"
WEAK = "fake-weak-token-333"  # sees nothing it needs: 403
SECRETS = (SKILLS, STORED, DELIBERATE, WEAK)
URL = "https://github.com/acme/repo/pull/7"
INFRA_PREFIX = "GitHub acceptance evidence unavailable or incomplete; check gh and GitHub API access, then retry."
SKIPPED = "GITHUB_TOKEN skipped for the stored login; GH_TOKEN in the profile's .env overrides it"

FAKE_GH = r'''
import json, os, sys
state = json.load(open(STATE))
args, env = sys.argv[1:], os.environ
config = (env.get("GH_CONFIG_DIR")
          or (env.get("XDG_CONFIG_HOME") and os.path.join(env["XDG_CONFIG_HOME"], "gh"))
          or os.path.join(env.get("HOME", ""), ".config", "gh"))
try:
    stored = open(os.path.join(config, "hosts.yml")).read().strip() or None
except OSError:
    stored = None

def log(**entry):
    with open(LOG, "a") as handle:
        handle.write(json.dumps(entry) + "\n")

def die(stderr, stdout="", code=1):
    sys.stdout.write(stdout)
    sys.stderr.write(stderr + "\n")
    sys.exit(code)

if args[:2] == ["auth", "token"]:
    log(probe=True, tokens=[k for k in ("GH_TOKEN", "GITHUB_TOKEN") if k in env])
    broken = state.get("probe")
    if broken:
        if broken.get("signal"):
            os.kill(os.getpid(), 9)
        die(broken["stderr"], code=broken["code"])
    if not stored:
        die("no oauth token found for github.com")
    print(stored)
    sys.exit(0)

endpoint = args[1]
identity = env.get("GH_TOKEN") or env.get("GITHUB_TOKEN") or stored
log(identity=identity, endpoint=endpoint)
if not identity:
    die("To get started with GitHub CLI, please run:  gh auth login", code=4)
if identity == SKILLS:
    if endpoint == "graphql":
        die("gh: Could not resolve to a Repository with the name 'acme/repo'.",
            json.dumps({"data": {"repository": None}, "errors": [
                {"type": "NOT_FOUND", "path": ["repository"],
                 "message": "Could not resolve to a Repository with the name 'acme/repo'."}]}))
    die("gh: Not Found (HTTP 404)", json.dumps({"message": "Not Found"}))
if identity == WEAK:
    die("gh: Resource not accessible by personal access token (HTTP 403)")
if state.get("login_appears") and endpoint == "graphql":
    os.makedirs(config, exist_ok=True)
    with open(os.path.join(config, "hosts.yml"), "w") as handle:
        handle.write(state["login_appears"])
fault = state.get("fault")
if fault and fault.get("at", "graphql") in endpoint:
    die(fault.get("stderr", ""), fault.get("stdout", ""), code=fault.get("code", 1))

sha, policy = "a" * 40, state.get("policy", "classic")
classic = [{"context": "required", "app": {"databaseId": 1}}]
ruled = {"classic": [], "rulesets": ["required"], "both": ["extra"]}[policy]
names = ["required"] + (["extra"] if policy == "both" else [])
if endpoint == "graphql":
    rule = None if policy == "rulesets" else {"requiredStatusChecks": classic}
    pr = {"headRefOid": sha, "baseRefName": "main", "state": state.get("pr_state", "OPEN"),
          "baseRef": {"branchProtectionRule": rule}}
    value = {"data": {"repository": {"pullRequest": None if state.get("pr_missing") else pr}}}
elif "/rules/branches/" in endpoint:
    value = [[{"type": "required_status_checks", "parameters": {"required_status_checks": [
        {"context": c, "integration_id": 1} for c in ruled]}}] if ruled else []]
elif "/check-runs" in endpoint:
    runs = [{"id": i, "name": name, "head_sha": sha, "app": {"id": 1}, "status": "completed",
             "conclusion": "failure" if state.get("failing") == name else "success",
             "html_url": "https://github.com/acme/repo/actions/runs/%d" % i}
            for i, name in enumerate(names, 1)]
    value = [{"total_count": len(runs) + state.get("unlisted", 0), "check_runs": runs}]
elif "/statuses" in endpoint:
    value = [[]]
else:
    value = {"head": {"sha": sha}, "base": {"ref": "main"}, "state": "open"}
print(json.dumps(value))
'''


@pytest.fixture
def gh(tmp_path, monkeypatch):
    home = tmp_path / "os"
    hermes = home / ".hermes"
    hermes.mkdir(parents=True)
    state, log = tmp_path / "state.json", tmp_path / "gh.log"
    state.write_text("{}", encoding="utf-8")
    shim = tmp_path / "bin"
    shim.mkdir()
    binary = shim / "gh"
    binary.write_text(f"#!{sys.executable}\nSTATE={str(state)!r}\nLOG={str(log)!r}\nSKILLS={SKILLS!r}\n"
                      f"WEAK={WEAK!r}\n{FAKE_GH}", encoding="utf-8")
    binary.chmod(0o755)
    for name in ("GH_TOKEN", "GITHUB_TOKEN", "GH_CONFIG_DIR", "XDG_CONFIG_HOME", "GH_HOST",
                 "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN", "HERMES_REAL_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(hermes))
    monkeypatch.setenv("PATH", str(shim) + os.pathsep + os.environ["PATH"])
    kb.init_db()

    def login(token, config_dir=home / ".config" / "gh"):
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "hosts.yml").write_text(token, encoding="utf-8")

    def profile(dotenv="", name=None):
        directory = hermes / "profiles" / name if name else hermes
        directory.mkdir(parents=True, exist_ok=True)
        (directory / ".env").write_text(dotenv, encoding="utf-8")
        return directory

    def calls():
        return [json.loads(line) for line in log.read_text(encoding="utf-8-sig").splitlines()] if log.exists() else []

    return SimpleNamespace(
        home=home, hermes=hermes, shim=shim, login=login, profile=profile, calls=calls,
        set=lambda **values: state.write_text(json.dumps(values), encoding="utf-8"),
        identities=lambda: {c["identity"] for c in calls() if "identity" in c})


def _receipt(conn, task_id):
    return json.loads(conn.execute(
        "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance' ORDER BY id DESC LIMIT 1",
        (task_id,)).fetchone()[0])


def _complete(assignee=None):
    """Run the real completion boundary; a rejected card must never be done."""
    with connect() as conn:
        task_id = kb.create_task(conn, title="publish", completion_contract="acme/repo", assignee=assignee)
        ok = kb.complete_task(conn, task_id, result="done", metadata={"published_pr": URL})
        assert (kb.get_task(conn, task_id).status == "done") is ok
        return ok, _receipt(conn, task_id)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("assignee", [None, "default"])
def test_stored_login_with_no_env_vars_passes(gh, assignee):
    gh.login(STORED)
    ok, _ = _complete(assignee)
    assert ok and gh.identities() == {STORED}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("assignee", [None, "default"])
def test_auto_loaded_github_token_yields_to_the_stored_login(gh, monkeypatch, assignee):
    gh.login(STORED)
    gh.profile(f"GITHUB_TOKEN={SKILLS}\n")
    monkeypatch.setenv("GITHUB_TOKEN", SKILLS)  # what load_hermes_dotenv leaves in the process
    before = dict(os.environ)
    ok, receipt = _complete(assignee)
    assert ok, receipt
    assert gh.identities() == {STORED}
    assert dict(os.environ) == before
    assert all(c["tokens"] == [] for c in gh.calls() if c.get("probe"))


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("dotenv", ["", f"GITHUB_TOKEN={SKILLS}\n"], ids=["not-in-dotenv", "differs"])
def test_github_token_not_loaded_from_dotenv_stays(gh, monkeypatch, dotenv):
    """Startup overrides an exported token with the ``.env`` one; GH_TOKEN is the dependable override."""
    gh.login(STORED)
    gh.profile(dotenv)
    monkeypatch.setenv("GITHUB_TOKEN", DELIBERATE)
    ok, _ = _complete()
    assert ok and gh.identities() == {DELIBERATE}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("case", ["gh_token", "profile_config_dir", "no_stored_login", "ambient_gh_token"])
def test_deliberate_authorisation_is_the_one_used(gh, monkeypatch, case):
    assignee = "default"
    if case == "gh_token":
        gh.login(STORED)
        gh.profile(f"GH_TOKEN={DELIBERATE}\nGITHUB_TOKEN={SKILLS}\n")
    elif case == "profile_config_dir":
        assignee = "b"
        own = gh.hermes / "profiles" / "b" / "gh-own"
        gh.profile(f"GH_CONFIG_DIR={own}\nGITHUB_TOKEN={SKILLS}\n", name="b")
        gh.login(DELIBERATE, own)
    elif case == "no_stored_login":
        gh.profile(f"GITHUB_TOKEN={DELIBERATE}\n")
    else:
        assignee = None
        gh.login(STORED)
        gh.profile(f"GITHUB_TOKEN={SKILLS}\n")
        monkeypatch.setenv("GITHUB_TOKEN", SKILLS)
        monkeypatch.setenv("GH_TOKEN", DELIBERATE)
    ok, receipt = _complete(assignee)
    assert ok, receipt
    assert gh.identities() == {DELIBERATE}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("assignee,process", [("b", None), ("b", "b"), (None, "b")],
                         ids=["routed", "process-home", "unassigned-in-named-process"])
def test_named_profile_keeps_its_github_token_never_the_os_login(gh, monkeypatch, assignee, process):
    gh.login(STORED)
    named = gh.profile(f"GITHUB_TOKEN={SKILLS}\n", name="b")
    if process:
        monkeypatch.setenv("HERMES_HOME", str(named))
        monkeypatch.setenv("GITHUB_TOKEN", SKILLS)
    before = dict(os.environ)
    ok, receipt = _complete(assignee)
    assert not ok and receipt["classification"] == "auth"
    assert "GITHUB_TOKEN" in receipt["detail"]
    assert gh.identities() == {SKILLS} and dict(os.environ) == before


@pytest.mark.platforms("posix")
def test_routed_default_profile_is_not_switched_to_the_os_login(gh, monkeypatch):
    gh.login(STORED)
    named = gh.profile(name="b")
    gh.profile(f"GITHUB_TOKEN={SKILLS}\n")
    monkeypatch.setenv("HERMES_HOME", str(named))  # worker b completing a default-assigned card
    ok, receipt = _complete("default")
    assert not ok and receipt["classification"] == "auth"
    assert gh.identities() == {SKILLS}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("assignee", [None, "default"])
def test_no_login_at_all_is_auth(gh, assignee):
    ok, receipt = _complete(assignee)
    assert not ok and receipt["classification"] == "auth"
    assert "no login" in receipt["detail"] and "stored gh login" in receipt["detail"]
    assert URL in receipt["detail"]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("dotenv,stored,source", [
    (f"GH_TOKEN={WEAK}\nGITHUB_TOKEN={DELIBERATE}\n", STORED, "GH_TOKEN"),
    (f"GITHUB_TOKEN={DELIBERATE}\n", WEAK, "stored gh login"),
], ids=["gh-token", "stored"])
def test_insufficient_rights_never_retries_with_another_identity(gh, dotenv, stored, source):
    gh.login(stored)
    gh.profile(dotenv)
    ok, receipt = _complete("default")
    assert not ok and receipt["classification"] == "auth"
    assert "HTTP 403" in receipt["detail"] and f"credential source: {source}" in receipt["detail"]
    assert (SKIPPED in receipt["detail"]) is (source == "stored gh login")
    assert [c["identity"] for c in gh.calls() if "identity" in c] == [WEAK]


def _graphql_errors(kind, *path):
    return json.dumps({"data": None, "errors": [{"type": kind, "path": list(path), "message": "x"}]})


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("fault,classification,needle", [
    ({"stderr": "gh: Bad credentials (HTTP 401)"}, "auth", "HTTP 401"),
    ({"stderr": "gh: Must have admin rights (HTTP 403)", "at": "/rules/"}, "auth", "HTTP 403"),
    ({"stderr": "gh: Not Found (HTTP 404)", "at": "/check-runs"}, "auth", "HTTP 404"),
    ({"stderr": "gh: x", "stdout": _graphql_errors("NOT_FOUND", "repository")}, "auth", "NOT_FOUND"),
    ({"stderr": "gh: x", "stdout": _graphql_errors("FORBIDDEN", "repository")}, "auth", "FORBIDDEN"),
    ({"stderr": "gh: x", "stdout": _graphql_errors("INSUFFICIENT_SCOPES")}, "auth", "INSUFFICIENT_SCOPES"),
    ({"stderr": "gh: x", "stdout": _graphql_errors("NOT_FOUND", "repository", "pullRequest")},
     "infra", "PR not found"),
    ({"stderr": "gh: HTTP 502", "stdout": _graphql_errors("FORBIDDEN", "repository")}, "infra", "HTTP 502"),
    ({"stderr": "gh: x", "stdout": "[" * 200_000}, "infra", "network or unknown failure"),
    ({"stderr": "gh: x", "stdout": _graphql_errors("RATE_LIMITED")}, "infra", "rate limit"),
    ({"stderr": "gh: API rate limit exceeded for user ID 1. (HTTP 403)"}, "infra", "rate limit (HTTP 403)"),
    ({"stderr": "gh: You have exceeded a secondary rate limit (HTTP 429)"}, "infra", "rate limit (HTTP 429)"),
    ({"stderr": "gh: Too Many Requests (HTTP 429)"}, "infra", "HTTP 429"),
    ({"stderr": "gh: Bad gateway (HTTP 502)", "at": "/statuses"}, "infra", "HTTP 502"),
    ({"stderr": "error connecting to api.github.com\ncheck your internet connection"},
     "infra", "network or unknown failure"),
], ids=["401", "403", "404", "gql-not-found", "gql-forbidden", "gql-scopes", "gql-missing-pr",
        "status-beats-body", "nested-body", "gql-rate-limit", "403-rate-limit", "429-rate-limit", "429", "502", "network"])
def test_api_failures_are_classified(gh, fault, classification, needle):
    gh.login(STORED)
    gh.set(fault=fault)
    ok, receipt = _complete("default")
    assert not ok and receipt["classification"] == classification
    assert needle in receipt["detail"]
    if classification == "infra":
        assert receipt["detail"].startswith(INFRA_PREFIX)
    else:
        assert "credential source: stored gh login" in receipt["detail"]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("mode,needle", [("api_timeout", "timeout"), ("probe_timeout", "timeout"),
                                         ("gh_missing", "gh not found on PATH")])
def test_local_gh_failures_are_infra_with_a_cause(gh, monkeypatch, tmp_path, mode, needle):
    gh.login(STORED)
    gh.profile(f"GITHUB_TOKEN={SKILLS}\n")
    if mode == "gh_missing":
        monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    else:
        real_run = subprocess.run
        verb = "api" if mode == "api_timeout" else "auth"

        def run(command, *args, **kwargs):
            if command[:2] == ["gh", verb]:
                raise subprocess.TimeoutExpired(command, kwargs.get("timeout"))
            return real_run(command, *args, **kwargs)

        monkeypatch.setattr(subprocess, "run", run)
    ok, receipt = _complete("default")
    assert not ok and receipt["classification"] == "infra"
    assert receipt["detail"].startswith(INFRA_PREFIX) and needle in receipt["detail"]
    assert gh.identities() == set()  # an unanswered probe never picks an identity


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("policy,failing,contexts", [
    ("classic", "required", ["required"]),
    ("rulesets", "required", ["required"]),
    ("both", "required", ["extra", "required"]),
    ("both", "extra", ["extra", "required"]),
])
def test_rulesets_and_classic_protection_are_both_enforced(gh, policy, failing, contexts):
    gh.login(STORED)
    gh.set(policy=policy)
    ok, receipt = _complete()
    assert ok and [r["context"] for r in receipt["required"]] == contexts
    gh.set(policy=policy, failing=failing)
    ok, receipt = _complete()
    assert not ok and receipt["classification"] == "failure"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("assignee", [None, "default"])
def test_acceptance_after_importing_the_cli_entry_point(gh, assignee):
    """The regression as it happened: ``hermes_cli.main`` loads ``.env`` into ``os.environ``."""
    gh.login(STORED)
    gh.profile(f"GITHUB_TOKEN={SKILLS}\n")
    code = ("import json, os\n"
            "import hermes_cli.main\n"
            "from hermes_cli.kanban_pr_acceptance import collect_acceptance\n"
            "loaded = os.environ.get('GITHUB_TOKEN')\n"
            f"receipt = collect_acceptance('acme/repo', {URL!r}, assignee={assignee!r})\n"
            "print(json.dumps([loaded, os.environ.get('GITHUB_TOKEN'), receipt]))\n")
    repo = Path(__file__).resolve().parents[2]
    env = {"HOME": str(gh.home), "HERMES_HOME": str(gh.hermes), "HERMES_DISABLE_LAZY_INSTALLS": "1",
           "PATH": f"{gh.shim}{os.pathsep}/usr/bin{os.pathsep}/bin",
           "PYTHONPATH": os.pathsep.join(filter(None, [str(repo), os.environ.get("PYTHONPATH")]))}
    result = subprocess.run([sys.executable, "-c", code], env=env, cwd=gh.home, capture_output=True,
                            text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    loaded, after, receipt = json.loads(result.stdout.splitlines()[-1])
    assert loaded == after == SKILLS
    assert receipt["ok"], receipt
    assert gh.identities() == {STORED}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("status", [401, 502], ids=["auth", "infra"])
def test_no_secret_reaches_receipt_stamp_logs_or_cli_output(gh, caplog, capfd, status):
    caplog.set_level(logging.DEBUG)
    gh.login(STORED)
    gh.profile(f"GITHUB_TOKEN={SKILLS}\n")
    leak = " ".join(SECRETS)
    gh.set(fault={"stderr": f"gh: {leak} (HTTP {status})", "stdout": leak})
    with connect() as conn:
        task_id = kb.create_task(conn, title="publish", completion_contract="acme/repo", assignee="default")
    output = run_slash(f"complete {task_id} --result done --metadata '{json.dumps({'published_pr': URL})}'")
    output += run_slash(f"show {task_id} --json")
    with connect() as conn:
        task = kb.get_task(conn, task_id)
        assert task.status != "done" and task.last_failure_error
        stored = task.last_failure_error + "".join(
            str(row[0]) for row in conn.execute("SELECT payload FROM task_events"))
    captured = capfd.readouterr()
    everything = output + stored + caplog.text + captured.out + captured.err
    assert not [secret for secret in SECRETS if secret in everything]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("status", [401, 502], ids=["auth", "infra"])
def test_rejected_card_recovers_through_block_and_unblock_without_a_respawn(gh, status):
    gh.login(STORED)
    with connect() as conn:
        parent = kb.create_task(conn, title="publish", completion_contract="acme/repo", assignee="default")
        child = kb.create_task(conn, title="follow up", parents=[parent])
        gh.set(fault={"stderr": f"gh: x (HTTP {status})"})
        assert not kb.complete_task(conn, parent, result="done", metadata={"published_pr": URL})
        assert kb.get_task(conn, parent).status != "done"
        assert kb.get_task(conn, child).status == "todo"
        assert kb.block_task(conn, parent, reason="GitHub access")
        assert kb.unblock_task(conn, parent)
        assert kb.get_task(conn, parent).status == "ready"
        kb.add_comment(conn, parent, "worker", f"Published {URL}")
        assert check_respawn_guard(conn, parent) == "active_pr"
        assert kb.get_task(conn, child).status == "todo"
        gh.set()
        assert kb.complete_task(conn, parent, result="done", metadata={"published_pr": URL})
        assert kb.get_task(conn, parent).status == "done"
        assert kb.get_task(conn, child).status == "ready"
        assert not conn.execute("SELECT 1 FROM task_events WHERE task_id=? AND kind='claimed'", (parent,)).fetchone()


@pytest.mark.platforms("posix")
def test_one_identity_per_collection_even_if_the_login_changes(gh):
    gh.profile(f"GITHUB_TOKEN={DELIBERATE}\n")
    gh.set(login_appears=STORED)  # `gh auth login` lands after the first read
    ok, receipt = _complete("default")
    assert ok, receipt
    assert gh.identities() == {DELIBERATE}
    assert len([c for c in gh.calls() if c.get("probe")]) == 1


@contextmanager
def _multiplexed_turn(home, *, override, scope):
    """A turn of *home* inside a multiplexing gateway, bound by override and/or secret scope."""
    set_multiplex_active(True)
    home_token = set_hermes_home_override(home) if override else None
    scope_token = set_secret_scope(build_profile_secret_scope(home), profile_home=str(home)) if scope else None
    try:
        yield
    finally:
        if scope_token:
            reset_secret_scope(scope_token)
        if home_token:
            reset_hermes_home_override(home_token)
        set_multiplex_active(False)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("assignee", [None, "default"])
def test_default_profiles_own_multiplexed_turn_uses_the_stored_login(gh, monkeypatch, assignee):
    gh.login(STORED)
    gh.profile(f"GITHUB_TOKEN={SKILLS}\n")
    monkeypatch.setenv("GITHUB_TOKEN", SKILLS)
    with _multiplexed_turn(gh.hermes, override=True, scope=True):
        ok, receipt = _complete(assignee)
    assert ok, receipt
    assert gh.identities() == {STORED}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("token", [SKILLS, None], ids=["github-token", "loginless"])
@pytest.mark.parametrize("assignee", [None, "default"])
@pytest.mark.parametrize("bound", ["override", "scope"])
def test_a_turn_serving_another_profile_never_gets_the_os_login(gh, monkeypatch, bound, assignee, token):
    gh.login(STORED)
    gh.profile(f"GITHUB_TOKEN={token}\n" if token else "")
    if token:
        monkeypatch.setenv("GITHUB_TOKEN", token)
    named = gh.profile(name="b")
    with _multiplexed_turn(named, override=bound == "override", scope=bound == "scope"):
        ok, receipt = _complete(assignee)
    assert not ok and receipt["classification"] == "auth"
    assert gh.identities() == {token}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("bound", [False, True], ids=["unscoped", "own-scope-bound"])
def test_unassigned_card_in_a_named_process_uses_its_own_gh_config(gh, monkeypatch, bound):
    own = gh.hermes / "profiles" / "b" / "gh-own"
    named = gh.profile(f"GH_CONFIG_DIR={own}\nGITHUB_TOKEN={SKILLS}\n", name="b")
    gh.login(DELIBERATE, own)
    for key, value in (("HERMES_HOME", named), ("GH_CONFIG_DIR", own), ("GITHUB_TOKEN", SKILLS)):
        monkeypatch.setenv(key, str(value))  # as startup loads b's .env
    token = set_secret_scope(build_profile_secret_scope(named), profile_home=str(named)) if bound else None
    try:
        ok, receipt = _complete()
    finally:
        if token:
            reset_secret_scope(token)
    assert ok, receipt
    assert gh.identities() == {DELIBERATE}


@pytest.mark.platforms("posix")
def test_loginless_named_profile_as_process_home_is_pinned_away_from_the_os_login(gh, monkeypatch):
    gh.login(STORED)
    monkeypatch.setenv("HERMES_HOME", str(gh.profile(name="b")))
    ok, receipt = _complete("b")
    assert not ok and receipt["classification"] == "auth"
    assert "no login" in receipt["detail"] and "credential source: GH_CONFIG_DIR" in receipt["detail"]
    assert gh.identities() == {None}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("probe", [
    {"code": 1, "stderr": "failed to read configuration: yaml: line 1"},
    {"code": 1, "stderr": "error refreshing token"},
    {"code": 2, "stderr": "no oauth token found for github.com"},
    {"signal": True},
], ids=["broken-config", "failed-refresh", "other-exit", "signal"])
def test_an_unclear_probe_answer_never_picks_an_identity(gh, probe):
    gh.login(STORED)
    gh.profile(f"GITHUB_TOKEN={DELIBERATE}\n")
    gh.set(probe=probe)
    ok, receipt = _complete("default")
    assert not ok and receipt["classification"] == "infra"
    assert "gh login probe failed" in receipt["detail"]
    assert gh.identities() == set()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("assignee", [None, "ghost"])
def test_an_invalid_published_url_is_never_stored_or_echoed(gh, assignee):
    with connect() as conn:
        task_id = kb.create_task(conn, title="publish", completion_contract="acme/repo", assignee=assignee)
        assert not kb.complete_task(conn, task_id, result="done", metadata={"published_pr": URL + "?token=fake"})
        receipt = _receipt(conn, task_id)
        stored = kb.get_task(conn, task_id).last_failure_error + json.dumps(receipt)
    assert receipt["pr_url"] is None and receipt["classification"] == "missing"
    assert "token=fake" not in stored


@pytest.mark.platforms("posix")
def test_a_card_reassigned_during_collection_is_refused(gh, monkeypatch):
    gh.login(STORED)
    gh.profile(name="b")
    with connect() as conn:
        task_id = kb.create_task(conn, title="publish", completion_contract="acme/repo", assignee="default")
        real_api = acceptance._api

        def reassigning_api(endpoint, **kwargs):
            if endpoint == "graphql":
                with connect() as rival:
                    assert kb.assign_task(rival, task_id, "b")
            return real_api(endpoint, **kwargs)

        monkeypatch.setattr(acceptance, "_api", reassigning_api)
        assert not kb.complete_task(conn, task_id, result="done", metadata={"published_pr": URL})
        assert kb.get_task(conn, task_id).status != "done"
        assert not conn.execute("SELECT 1 FROM task_events WHERE task_id=? AND kind='pr_acceptance'",
                                (task_id,)).fetchone()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("status,guard", [(502, None), (401, "blocker_auth")], ids=["infra", "auth"])
def test_only_an_auth_failure_parks_a_never_run_card(gh, status, guard):
    gh.login(STORED)
    gh.set(fault={"stderr": f"gh: x (HTTP {status})"})
    with connect() as conn:
        task_id = kb.create_task(conn, title="publish", completion_contract="acme/repo")
        assert not kb.complete_task(conn, task_id, result="done", metadata={"published_pr": URL})
        assert check_respawn_guard(conn, task_id) == guard


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("state,cause", [
    ({"pr_state": "CLOSED"}, "PR is closed or its head is unavailable"),
    ({"pr_missing": True}, "PR not found"),
    ({"unlisted": 1}, "incomplete evidence"),
    ({"fault": {"code": 0, "stdout": '{"errors": [{"message": "x"}]}'}}, "incomplete evidence"),
    ({"fault": {"code": 0, "stdout": "<html>"}}, "unexpected response"),
    ({"fault": {"code": 0, "stdout": "{}"}}, "unexpected response"),
    ({"fault": {"code": 0, "stdout": "[" * 200_000}}, "unexpected response"),
], ids=["closed", "pr-null", "pagination", "partial-graphql", "not-json", "wrong-shape", "nested"])
def test_unusable_evidence_has_a_truthful_cause(gh, state, cause):
    gh.login(STORED)
    gh.set(**state)
    ok, receipt = _complete()
    assert not ok and receipt["classification"] == "infra"
    assert receipt["detail"] == f"{INFRA_PREFIX} Cause: {cause}."
