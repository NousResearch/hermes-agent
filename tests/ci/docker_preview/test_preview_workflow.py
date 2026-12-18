"""The ``/preview`` workflow: who can start it, what each job may hold, and the order of trust.

The real ``docker-preview.yml`` is parsed and its ``if:``, ``concurrency``, ``name`` and
``run-name`` strings are evaluated with the repository's Actions-expression evaluator. A job's
``if:`` without a status function is evaluated as ``success() && (<if>)``, which is what GitHub
does, so a condition that leans on the implicit ``success()`` is tested as GitHub runs it.

The inline bash steps (the trusted fetch, the PR fetch and the image build) run here against a
fake ``git``/``docker`` that only records its arguments: nothing is fetched or built.
"""
from __future__ import annotations

import itertools
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterator, Mapping

import pytest
from ruamel.yaml import YAML

from scripts.ci.docker_preview import gate
from tests.ci import _gha_expr as gha

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW_PATH = ROOT / ".github/workflows/docker-preview.yml"
REPOSITORY = "NousResearch/hermes-agent"
PR = 1234
HEAD_SHA = "1a2b3c4" + "deadbeef" * 4 + "d"
WORKFLOW_SHA = "f" * 40
RESULTS = ("success", "failure", "cancelled", "skipped")

CHECKOUT = "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1"
SETUP_PYTHON = "actions/setup-python@5fda3b95a4ea91299a34e894583c3862153e4b97"
UPLOAD = "actions/upload-artifact@043fb46d1a93c77aae656e7c1c64a875d1fc6a0a"
DOWNLOAD = "actions/download-artifact@3e5f45b2cfb9172054b4087a40e8e0b5a5461e7c"
BUILDX = "docker/setup-buildx-action@8d2750c68a42422c14e847fe6c8ac0403b4cbd6f"
APP_TOKEN = "actions/create-github-app-token@bcd2ba49218906704ab6c1aa796996da409d3eb1"

# Step id -> CLI subcommand, per job. These are the steps that decide or write.
GUARDS = {
    "auth": {"gate": "gate", "membership": "membership", "resolve": "resolve-pr"},
    "admit": {"admit": "admit"},
    "ack": {"ack": "ack"},
    "notify": {"notify": "notify"},
    "plan": {"plan": "plan"},
    "build": {"prepare": "prepare-context"},
    "publish": {"validate": "validate", "publish": "publish"},
    "report": {"report": "report", "verdict": "verdict"},
    "finish": {"finish": "finish"},
}


def out(job_name: str, name: str) -> str:
    return f"${{{{ needs.{job_name}.outputs.{name} }}}}"


def result(job_name: str) -> str:
    return f"${{{{ needs.{job_name}.result }}}}"


GH_TOKEN = {"GH_TOKEN": "${{ github.token }}"}
PLAN_ENV = {"BASE": out("plan", "base"), "VERSION": out("plan", "version")}
# The env of every guard step: exactly what its subcommand reads (besides the runner's GITHUB_*).
GUARD_ENV = {
    ("auth", "gate"): {},
    ("auth", "membership"): {"MEMBERS_TOKEN": "${{ steps.members-token.outputs.token }}"},
    ("auth", "resolve"): {**GH_TOKEN, "PR": "${{ steps.gate.outputs.pr }}",
                          "COMMIT": "${{ steps.gate.outputs.commit }}"},
    ("plan", "plan"): {"PR": out("auth", "pr"), "HEAD_SHA": out("auth", "head-sha")},
    ("build", "prepare"): {
        "SOURCE_DIR": "${{ runner.temp }}/src", "PR": out("auth", "pr"), "HEAD_SHA": out("auth", "head-sha"),
        **PLAN_ENV, "DISTANCE": out("plan", "distance"), "COMMIT_DATE": out("plan", "commit-date"),
        "VARIANT": "${{ matrix.variant }}"},
    ("publish", "validate"): {"PR": out("auth", "pr"), "HEAD_SHA": out("auth", "head-sha"), **PLAN_ENV,
                              "VARIANTS": out("plan", "variants")},
    ("publish", "publish"): {
        "DOCKERHUB_USERNAME": "${{ secrets.DOCKERHUB_USERNAME }}", "DOCKERHUB_TOKEN": "${{ secrets.DOCKERHUB_TOKEN }}",
        **GH_TOKEN,
        "PR": out("auth", "pr"), "HEAD_SHA": out("auth", "head-sha"), **PLAN_ENV, "VARIANTS": out("plan", "variants")},
    ("report", "report"): {
        **{f"{name.upper()}_RESULT": result(name) for name in ("auth", "admit", "ack", "plan", "build", "publish")},
        **{name.upper().replace("-", "_"): out("auth", name)
           for name in ("pr", "head-sha", "head-repo", "comment-id", "requester-login", "requester-id", "refusal")},
        "DECISION": out("admit", "decision"), "ACTIVE_RUN_ID": out("admit", "active-run-id"),
        "ACK_COMMENT_ID": out("ack", "comment-id"),
        **{name.upper().replace("-", "_"): out("plan", name)
           for name in ("base", "version", "distance", "commit-date", "slim-tag", "desktop-tag", "variants")},
        **{f"{v.upper()}_{f.upper()}": out("publish", f"{v}-{f}")
           for v in ("slim", "desktop") for f in ("outcome", "digest", "detail")}},
    ("report", "verdict"): {},
}


def workflow() -> dict:
    return YAML(typ="safe").load(WORKFLOW_PATH.read_text(encoding="utf-8")) or {}


def jobs() -> dict:
    return workflow().get("jobs") or {}


def job(name: str) -> dict:
    return jobs().get(name) or {}


def steps(job_name: str) -> list[dict]:
    return job(job_name).get("steps") or []


def step(job_name: str, step_id: str) -> dict:
    return next((s for s in steps(job_name) if s.get("id") == step_id), {})


def step_ids(job_name: str) -> list[str | None]:
    return [s.get("id") for s in steps(job_name)]


def needs_of(spec: Mapping[str, Any]) -> list[str]:
    declared = spec.get("needs") or []
    return [declared] if isinstance(declared, str) else list(declared)


def strings(node: Any, path: tuple = ()) -> Iterator[tuple[tuple, str]]:
    """Every string in the parsed workflow (keys included), with where it sits."""
    if isinstance(node, Mapping):
        for key, value in node.items():
            yield path + (key,), str(key)
            yield from strings(value, path + (key,))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from strings(value, path + (index,))
    elif isinstance(node, str):
        yield path, node


def located(path: tuple) -> tuple:
    """``(job, step id, key...)`` for a path inside a job's steps, else the path itself."""
    if len(path) >= 4 and path[0] == "jobs" and path[2] == "steps":
        return (path[1], steps(path[1])[path[3]].get("id"), *path[4:])
    return path


def github(**overrides: Any) -> dict:
    """The ``github`` context of an ``issue_comment`` run on PR #1234 of the upstream repository."""
    base = {
        "event_name": "issue_comment", "repository": REPOSITORY, "repository_owner": "NousResearch",
        "run_id": 77, "run_attempt": "1", "workflow_sha": WORKFLOW_SHA, "token": "***",
        "event": {"action": "created", "comment": {"body": f"/preview {HEAD_SHA}", "user": {"login": "octocat"}},
                  "issue": {"number": PR, "pull_request": {"url": "https://api.github.com/x"}},
                  "repository": {"full_name": REPOSITORY, "name": "hermes-agent"}},
    }
    base.update(overrides)
    return base


STATUS_FUNCTIONS = ("always(", "success(", "failure(", "cancelled(")


def job_if(spec: Mapping[str, Any]) -> str:
    """The job condition GitHub evaluates: absent means ``success()``, and one that names no
    status function is ``success() && (<if>)``."""
    text = spec.get("if")
    if text is None:
        return "success()"
    text = str(text)
    return text if any(fn in text for fn in STATUS_FUNCTIONS) else f"success() && ({text})"


def runs(spec: Mapping[str, Any], results: Mapping[str, str], *, outputs: Mapping[str, Mapping] | None = None,
         cancelled: bool = False, ancestors_failed: bool | None = None, ctx: Mapping[str, Any] | None = None) -> bool:
    """Whether a job with these ``needs`` results starts.

    ``success()`` is true when every needed job succeeded and the run was not cancelled;
    ``failure()`` when an ancestor failed (default: a needed job failed).
    """
    needed = needs_of(spec)
    failed = any(results.get(n) == "failure" for n in needed) if ancestors_failed is None else ancestors_failed
    status = {
        "always": True,
        "cancelled": cancelled,
        "failure": failed,
        "success": not cancelled and all(results.get(n) == "success" for n in needed),
    }
    needs = {n: {"result": results.get(n, "skipped"), "outputs": dict((outputs or {}).get(n, {}))} for n in needed}
    scope = {"github": github(), **(ctx or {}), "needs": needs, "__status__": status}
    return gha.condition(job_if(spec), scope)


def test_a_condition_without_a_status_function_still_needs_every_job_it_needs_to_succeed():
    # GitHub adds success() to it: a failed auth skips the job even though the output matches.
    spec = {"needs": ["auth", "admit"], "if": "needs.admit.outputs.decision == 'proceed'"}
    outputs = {"admit": {"decision": "proceed"}}
    assert runs(spec, {"auth": "failure", "admit": "success"}, outputs=outputs) is False
    assert runs(spec, {"auth": "success", "admit": "success"}, outputs=outputs) is True


def test_a_condition_with_a_status_function_is_evaluated_as_written():
    spec = {"needs": ["auth"], "if": "always() && needs.auth.result == 'failure'"}
    assert runs(spec, {"auth": "failure"}) is True


# --- trigger, identity, permissions ---------------------------------------------------------

def test_only_a_newly_created_comment_starts_the_workflow():
    assert workflow().get("on") == {"issue_comment": {"types": ["created"]}}


def test_the_workflow_token_has_no_permission_unless_a_job_asks():
    assert "permissions" in workflow() and workflow()["permissions"] == {}


def test_no_job_can_mint_an_oidc_token():
    assert not [path for path, text in strings(workflow()) if "id-token" in text]


def test_the_build_job_runs_with_no_token_permission():
    assert "permissions" in job("build") and job("build")["permissions"] == {}


def test_only_auth_and_publish_use_an_environment():
    assert {name: spec.get("environment") for name, spec in jobs().items() if "environment" in spec} == {
        "auth": "trusted-automation", "publish": "container-publish"}


def test_pr_code_is_built_only_on_the_blacksmith_runner():
    runners = {name: spec.get("runs-on") for name, spec in jobs().items()}
    assert runners.get("build") == "blacksmith-8vcpu-ubuntu-2404"
    assert runners and {name: r for name, r in runners.items() if name != "build"} == {
        name: "ubuntu-24.04" for name in runners if name != "build"}


def test_every_job_is_time_bounded():
    timeouts = {name: spec.get("timeout-minutes") for name, spec in jobs().items()}
    assert timeouts and all(isinstance(t, int) and 0 < t <= 60 for t in timeouts.values()), timeouts
    assert (timeouts.get("build"), timeouts.get("publish")) == (60, 45)


# --- secrets and credentials ----------------------------------------------------------------

def test_secrets_appear_only_in_the_members_token_step_and_the_publish_step():
    found = {(*located(path), name) for path, text in strings(workflow())
             for name in re.findall(r"\bsecrets\b(?:\.(\w+))?", text)}
    assert found == {
        ("auth", "members-token", "with", "private-key", "APP_PRIVATE_KEY"),
        ("publish", "publish", "env", "DOCKERHUB_USERNAME", "DOCKERHUB_USERNAME"),
        ("publish", "publish", "env", "DOCKERHUB_TOKEN", "DOCKERHUB_TOKEN"),
    }


def test_variables_appear_only_as_the_app_client_id():
    found = {(*located(path), name) for path, text in strings(workflow())
             for name in re.findall(r"\bvars\b(?:\.(\w+))?", text)}
    assert found == {("auth", "members-token", "with", "client-id", "APP_CLIENT_ID")}


def test_the_members_token_reaches_only_the_membership_step():
    found = {located(path) for path, text in strings(workflow()) if "steps.members-token" in text}
    assert found == {("auth", "membership", "env", "MEMBERS_TOKEN")}


def test_the_members_token_is_a_members_read_app_token_with_no_fallback():
    token = step("auth", "members-token")
    assert token.get("uses") == APP_TOKEN
    # Exactly these inputs: no other permission-*, no skip-token-revoke, no `||` default.
    assert token.get("with") == {
        "client-id": "${{ vars.APP_CLIENT_ID }}",
        "private-key": "${{ secrets.APP_PRIVATE_KEY }}",
        "owner": "NousResearch",
        "permission-members": "read",
    }


def test_the_fallback_app_token_action_is_never_used():
    assert not [path for path, text in strings(workflow()) if "get-app-token" in text]


def test_no_value_is_set_for_the_whole_workflow_or_a_whole_job():
    # Such an env reaches every step of a job, including those of build, which builds PR code.
    # Each step gets exactly its own values instead.
    assert "env" not in workflow()
    assert jobs()
    assert [name for name, spec in jobs().items() if "env" in spec] == []


# --- checkouts and fetches ------------------------------------------------------------------

def checkouts() -> list[tuple[str, dict]]:
    return [(name, s) for name in jobs() for s in steps(name)
            if str(s.get("uses", "")).startswith(("actions/checkout@", "useblacksmith/checkout@"))]


def test_every_checkout_is_the_event_workflow_commit_without_a_stored_token():
    found = checkouts()
    assert {name for name, _ in found} == {"auth", "plan", "publish", "report"}
    for name, s in found:
        assert s.get("uses") == CHECKOUT, name
        assert (s.get("with") or {}).get("ref") == "${{ github.workflow_sha }}", name
        assert (s.get("with") or {}).get("persist-credentials") is False, name


def test_build_fetches_by_commit_with_no_credential_in_its_env():
    assert step_ids("build")[:1] == ["fetch"]
    assert step("build", "fetch").get("env") == {
        "WORKFLOW_SHA": "${{ github.workflow_sha }}", "HEAD_SHA": out("auth", "head-sha")}


def test_build_prepares_the_context_with_the_trusted_tools():
    # `python3 -m` imports scripts.ci.docker_preview from its working directory, and the PR's
    # own copy sits in $RUNNER_TEMP/src: from anywhere but the trusted checkout it would run
    # PR code on the runner, outside BuildKit.
    prepare = step("build", "prepare")
    assert prepare.get("run") == "python3 -m scripts.ci.docker_preview prepare-context"
    assert prepare.get("working-directory") == "${{ runner.temp }}/trusted"


FAKE_GIT = r"""#!/usr/bin/env bash
# Records argv; plays init/fetch/checkout/rev-parse on directories, never the network.
printf '%s\n' "$*" >> "$FAKE_LOG"
dir=.
while [ $# -gt 0 ]; do
  case "$1" in
    -C) dir="$2"; shift 2 ;;
    -c) shift 2 ;;
    -q) shift ;;
    *) break ;;
  esac
done
cmd="$1"; shift
case "$cmd" in
  init) for a in "$@"; do [ "$a" = -q ] || dir="$a"; done; mkdir -p "$dir/.git" ;;
  fetch) for a in "$@"; do last="$a"; done; echo "$last" > "$dir/.git/FETCHED" ;;
  checkout) cp "$dir/.git/FETCHED" "$dir/.git/HEAD_SHA" ;;
  rev-parse)
    if [ -n "$FAKE_WRONG_HEAD_IN" ] && [ "$(basename "$dir")" = "$FAKE_WRONG_HEAD_IN" ]; then
      echo 0000000000000000000000000000000000000000
    else
      cat "$dir/.git/HEAD_SHA"
    fi ;;
  *) exit 3 ;;
esac
"""

FAKE_DOCKER = r"""#!/usr/bin/env bash
printf '%s\0' "$@" > "$FAKE_DOCKER_ARGV"
"""


def run_bash(script: str, env: Mapping[str, str], tmp_path: Path, cwd: Path | None = None
             ) -> subprocess.CompletedProcess:
    """A ``run:`` step as GitHub's default Linux shell runs it, with fake git/docker first on PATH."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name, body in (("git", FAKE_GIT), ("docker", FAKE_DOCKER)):
        (bin_dir / name).write_text(body, encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    full_env = {"PATH": f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin", "HOME": str(tmp_path),
                "RUNNER_TEMP": str(tmp_path / "rt"), "GITHUB_SERVER_URL": "https://github.com",
                "GITHUB_REPOSITORY": REPOSITORY, "FAKE_LOG": str(tmp_path / "git.log"),
                "FAKE_DOCKER_ARGV": str(tmp_path / "docker.argv"), **env}
    (tmp_path / "rt").mkdir(exist_ok=True)
    return subprocess.run([shutil.which("bash") or "/bin/bash", "--noprofile", "--norc", "-eo", "pipefail", "-c",
                           script],
                          cwd=cwd or tmp_path, env=full_env, capture_output=True, text=True, timeout=60,
                          check=False)


def git_calls(tmp_path: Path) -> list[str]:
    log = tmp_path / "git.log"
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


FETCH_FLAGS = "-c core.hooksPath=/dev/null -c protocol.file.allow=never fetch -q --depth=1 --no-tags"


def test_build_fetches_the_trusted_tools_and_the_pr_head_and_drops_the_pr_git_metadata(tmp_path):
    ran = run_bash(step("build", "fetch").get("run", "exit 9"),
                   {"WORKFLOW_SHA": WORKFLOW_SHA, "HEAD_SHA": HEAD_SHA}, tmp_path)
    assert ran.returncode == 0, ran.stderr
    rt = tmp_path / "rt"
    calls = git_calls(tmp_path)
    upstream = "https://github.com/" + REPOSITORY
    assert f"-C {rt}/trusted {FETCH_FLAGS} {upstream} {WORKFLOW_SHA}" in calls
    assert f"-C {rt}/src {FETCH_FLAGS} {upstream} {HEAD_SHA}" in calls
    assert all("token" not in call.lower() and "@github.com" not in call for call in calls)
    assert (rt / "trusted/.git").is_dir()
    assert not (rt / "src/.git").exists()


@pytest.mark.parametrize("wrong", ["trusted", "src"])
def test_build_stops_when_a_fetched_checkout_is_not_the_requested_commit(tmp_path, wrong):
    ran = run_bash(step("build", "fetch").get("run", "exit 0"),
                   {"WORKFLOW_SHA": WORKFLOW_SHA, "HEAD_SHA": HEAD_SHA, "FAKE_WRONG_HEAD_IN": wrong}, tmp_path)
    assert ran.returncode != 0


# The release pipeline's profile-export guard (docker.yml, "Reject profile exports in the build
# context") runs on the PR tree before Buildx, from the trusted checkout: the PR's own copy of the
# script, or its ignore files, decide nothing.
PROFILE_GUARD = "python3 scripts/ci/check_profile_archive_boundary.py --root \"$SOURCE_DIR\""


def test_build_rejects_profile_exports_with_the_trusted_guard_before_buildx():
    guard = step("build", "profile-archives")
    assert guard.get("run") == PROFILE_GUARD
    assert guard.get("working-directory") == "${{ runner.temp }}/trusted"
    assert guard.get("env") == {"SOURCE_DIR": "${{ runner.temp }}/src"}
    order = step_ids("build")
    assert order.index("prepare") < order.index("profile-archives") < order.index("buildx-setup")


def run_profile_guard(tmp_path: Path, pr_files: Mapping[str, str]) -> subprocess.CompletedProcess:
    rt = tmp_path / "rt"
    guard = Path("scripts/ci/check_profile_archive_boundary.py")
    (rt / "trusted" / guard).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / guard, rt / "trusted" / guard)
    for name, text in {"Dockerfile": "FROM scratch\n", **pr_files}.items():
        (rt / "src" / name).parent.mkdir(parents=True, exist_ok=True)
        (rt / "src" / name).write_text(text, encoding="utf-8")
    s = step("build", "profile-archives")
    ctx = {"runner": {"temp": str(rt)}}
    env = {name: gha.to_string(gha.render(value, ctx)) for name, value in (s.get("env") or {}).items()}
    cwd = Path(gha.to_string(gha.render(s.get("working-directory", "."), ctx)))
    return run_bash(s.get("run", "exit 0"), env, tmp_path, cwd=cwd)


# The PR's own copy of the guard would let everything through: it must not be the one that runs.
PR_GUARD = {"scripts/ci/check_profile_archive_boundary.py": "raise SystemExit(0)\n"}


@pytest.mark.parametrize("archive", ["exports/profile.tar.gz", "work.TGZ", "deep/a/b/backup.tar.gz"])
def test_a_profile_export_in_the_pr_tree_stops_the_build(tmp_path, archive):
    ran = run_profile_guard(tmp_path, {archive: "not really gzip", **PR_GUARD})
    assert ran.returncode == 1, ran.stdout + ran.stderr
    assert archive in ran.stdout


def test_a_pr_tree_without_profile_exports_passes_the_guard(tmp_path):
    ran = run_profile_guard(tmp_path, {"src/app.py": "print('hi')\n", "data/image.tar": "x", **PR_GUARD})
    assert ran.returncode == 0, ran.stdout + ran.stderr


# --- step order, commands, shell ------------------------------------------------------------

@pytest.mark.parametrize("job_name,order", [
    ("auth", ["checkout", "setup-python", "gate", "members-token", "membership", "resolve"]),
    ("plan", ["checkout", "setup-python", "plan"]),
    ("build", ["fetch", "setup-python", "prepare", "profile-archives", "buildx-setup", "build", "upload"]),
    ("publish", ["checkout", "setup-python", "download-slim", "download-desktop", "validate", "publish"]),
    ("report", ["checkout", "setup-python", "report", "upload", "verdict"]),
])
def test_steps_run_in_the_order_of_trust(job_name, order):
    assert step_ids(job_name) == order


def test_each_guard_step_runs_exactly_its_subcommand():
    for job_name, guards in GUARDS.items():
        for step_id, subcommand in guards.items():
            assert step(job_name, step_id).get("run") == f"python3 -m scripts.ci.docker_preview {subcommand}", (
                job_name, step_id)


@pytest.mark.parametrize("where", sorted(GUARD_ENV), ids="/".join)
def test_each_guard_step_gets_exactly_the_values_its_subcommand_reads(where):
    assert (step(*where).get("env") or {}) == GUARD_ENV[where]


def test_no_expression_is_expanded_inside_a_script():
    runs_ = [(name, s.get("id")) for name in jobs() for s in steps(name) if "run" in s]
    assert runs_
    assert not [(name, sid) for name in jobs() for s in steps(name)
                for sid in [s.get("id")] if "${{" in str(s.get("run", ""))]


# The only step conditions: each variant's artifact is downloaded only when it was planned.
CONDITIONAL_STEPS = {("publish", "download-slim"), ("publish", "download-desktop")}


def test_no_shell_override_no_defaults_no_continue_on_error_and_no_other_step_conditions():
    wf = workflow()
    assert "defaults" not in wf
    assert "continue-on-error" not in wf
    for name, spec in jobs().items():
        assert {"defaults", "continue-on-error"}.isdisjoint(spec), name
        for s in spec.get("steps") or []:
            assert {"shell", "continue-on-error"}.isdisjoint(s), (name, s.get("id"))
            assert "if" not in s or (name, s.get("id")) in CONDITIONAL_STEPS, (name, s.get("id"))


def test_every_step_has_an_id():
    assert jobs() and all(s.get("id") for name in jobs() for s in steps(name))


def test_every_setup_python_is_the_pinned_3_14_with_no_cache_or_token_input():
    found = [(name, s) for name in jobs() for s in steps(name) if str(s.get("uses", "")).startswith(
        "actions/setup-python@")]
    assert {name for name, _ in found} == set(jobs()) and set(jobs())
    for name, s in found:
        assert s.get("uses") == SETUP_PYTHON and s.get("with") == {"python-version": "3.14"}, name


# --- conditions -----------------------------------------------------------------------------

def auth_runs(**gh: Any) -> bool:
    assert job("auth"), "no job auth"
    return runs(job("auth"), {}, ctx={"github": github(**gh)})


def event(**changes: Any) -> dict:
    ev = github()["event"]
    return {**ev, **changes}


def test_auth_runs_for_a_preview_comment_on_an_upstream_pull_request():
    assert job("auth").get("if") and auth_runs() is True


@pytest.mark.parametrize("gh", [
    pytest.param({"event": event(issue={"number": PR})}, id="issue, not a pull request"),
    pytest.param({"repository": "someone/hermes-agent", "repository_owner": "someone",
                  "event": event(repository={"full_name": "someone/hermes-agent", "name": "hermes-agent"})},
                 id="fork repository"),
    pytest.param({"repository": "NousResearch/other", "repository_owner": "NousResearch",
                  "event": event(repository={"full_name": "NousResearch/other", "name": "other"})},
                 id="other upstream repository"),
    pytest.param({"event": event(comment={"body": "looks good", "user": {"login": "octocat"}})}, id="other comment"),
])
def test_auth_is_skipped_for_anything_that_cannot_be_a_request(gh):
    assert auth_runs(**gh) is False


# body -> (auth's prefilter lets it through, gate's verdict). The prefilter is `startsWith(body,
# '/preview ')` or `body == '/preview'` in an Actions expression, and Actions compares strings
# ignoring case; gate is exact and case-sensitive. "bound" names the commit, "unbound" is a request
# in another form (its author is told the accepted form once membership is confirmed), "ignored"
# is not a request.
OTHER = "f" * 40
PREFILTER_AND_GATE = {
    f"/preview {HEAD_SHA}": (True, "bound"),
    f"/preview {OTHER}": (True, "bound"),
    "/preview": (True, "unbound"),
    "/preview ": (True, "unbound"),
    f"/preview {HEAD_SHA[:7]}": (True, "unbound"),
    f"/preview {HEAD_SHA.upper()}": (True, "unbound"),
    f"/preview {HEAD_SHA}\n": (True, "bound"),
    f"/preview {HEAD_SHA}\r\n": (True, "bound"),
    f"/preview {HEAD_SHA} ": (True, "bound"),
    f"/preview {HEAD_SHA}\u00a0": (True, "unbound"),
    f"/preview {HEAD_SHA} please": (True, "unbound"),
    f"/preview {HEAD_SHA}\n/preview {HEAD_SHA}": (True, "unbound"),
    "/preview please": (True, "unbound"),
    "/preview now": (True, "unbound"),
    f"/Preview {HEAD_SHA}": (True, "ignored"),
    f"/PREVIEW {HEAD_SHA}": (True, "ignored"),
    "/Preview": (True, "ignored"),
    "/PREVIEW": (True, "ignored"),
    "https://example.com/preview/x": (False, "ignored"),
    "see https://github.com/NousResearch/hermes-agent/pull/1/preview": (False, "ignored"),
    f"see /preview {HEAD_SHA}": (False, "ignored"),
    "please /preview": (False, "ignored"),
    "/preview\n": (False, "ignored"),
    "/preview\r\n": (False, "ignored"),
    f"/preview\n{HEAD_SHA}": (False, "ignored"),
    f"/preview\t{HEAD_SHA}": (False, "ignored"),
    f"/preview\u00a0{HEAD_SHA}": (False, "ignored"),
    f" /preview {HEAD_SHA}": (False, "ignored"),
    f"\t/preview {HEAD_SHA}": (False, "ignored"),
    "/preview\n/preview": (False, "ignored"),
    f"/previews {HEAD_SHA}": (False, "ignored"),
    "/previews": (False, "ignored"),
    "": (False, "ignored"),
}


def gate_verdict(body: str) -> str:
    comment = {"id": 1, "body": body, "user": {"login": "octocat", "id": 2, "type": "User"}}
    request = {**github()["event"], "comment": comment}
    try:
        checked = gate.check(event_name="issue_comment", event=request, repository=REPOSITORY, run_attempt="1")
    except gate.Refused:
        return "ignored"
    return "unbound" if checked.commit is None else "bound"


@pytest.mark.parametrize("body", sorted(PREFILTER_AND_GATE))
def test_only_a_comment_that_starts_with_the_command_starts_auth_and_gate_binds_only_the_exact_form(body):
    prefilter, verdict = PREFILTER_AND_GATE[body]
    assert auth_runs(event=event(comment={"body": body, "user": {"login": "octocat"}})) is prefilter
    assert gate_verdict(body) == verdict


BODY_ALPHABET = ("/preview", "/Preview", " ", "\n", "\t", HEAD_SHA, HEAD_SHA[:7], HEAD_SHA.upper(), "x", "")


def test_auth_prefilter_is_a_superset_of_the_gate():
    # gate decides the exact form; the prefilter must never skip a body gate treats as a request.
    bodies = set(PREFILTER_AND_GATE) | {"".join(parts) for parts in itertools.product(BODY_ALPHABET, repeat=3)}
    verdicts = {body: gate_verdict(body) for body in bodies}
    assert {"bound", "unbound", "ignored"} <= set(verdicts.values())
    skipped = [body for body, verdict in verdicts.items() if verdict != "ignored"
               and not auth_runs(event=event(comment={"body": body, "user": {"login": "octocat"}}))]
    assert skipped == []


def test_a_rerun_is_not_skipped_by_the_prefilter_so_gate_refuses_it_loudly():
    assert auth_runs(run_attempt="2") is True
    assert "run_attempt" not in str(job("auth").get("if"))


def test_auth_never_starts_after_the_run_was_cancelled():
    assert job("auth") and runs(job("auth"), {}, cancelled=True) is False


def test_the_prefilter_names_no_status_function():
    # A plain prefilter gets GitHub's implicit success(); always() would start auth after a
    # cancel, and a status function of its own would replace success() for any future need.
    condition = str(job("auth").get("if", ""))
    assert condition and not [fn for fn in ("always(", "success(", "failure(", "cancelled(") if fn in condition]


@pytest.mark.parametrize("auth,plan,build", list(itertools.product(RESULTS, RESULTS, RESULTS)))
@pytest.mark.parametrize("cancelled", [False, True])
def test_publish_runs_only_after_auth_and_plan_succeeded_and_the_build_did_not_fail(auth, plan, build, cancelled):
    results = {"auth": auth, "admit": "success", "plan": plan, "build": build}
    expected = (not cancelled and auth == "success" and plan == "success" and build in ("success", "skipped"))
    assert job("publish") and runs(job("publish"), results, cancelled=cancelled) is expected


@pytest.mark.parametrize("auth", RESULTS)
@pytest.mark.parametrize("others", ["success", "failure", "cancelled", "skipped"])
@pytest.mark.parametrize("cancelled", [False, True])
def test_report_runs_whenever_auth_ran(auth, others, cancelled):
    results = {name: others for name in needs_of(job("report"))}
    results["auth"] = auth
    assert job("report") and runs(job("report"), results, cancelled=cancelled) is (auth != "skipped")


# --- build ----------------------------------------------------------------------------------

def test_build_runs_one_leg_per_missing_variant():
    spec = job("build")
    assert spec.get("strategy", {}).get("fail-fast") is False
    matrix = (spec.get("strategy") or {}).get("matrix") or {}
    assert set(matrix) == {"variant"}
    for variants in ('["slim","desktop"]', '["desktop"]'):
        ctx = {"needs": {"plan": {"outputs": {"variants": variants}}}}
        assert gha.render(matrix["variant"], ctx) == gha.evaluate(f"fromJSON('{variants}')", {})


def test_buildx_uses_a_plain_docker_container_builder():
    assert step("build", "buildx-setup").get("uses") == BUILDX
    assert step("build", "buildx-setup").get("with") == {"driver": "docker-container"}


# Git must never treat the PR's tree as a repository: a PR can commit `HEAD`, `config` and
# `objects/` at its root, which git would otherwise discover as an implicit bare repository.
NO_IMPLICIT_BARE_REPO = {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.bareRepository",
                         "GIT_CONFIG_VALUE_0": "explicit"}
BUILD_ENV = {"SOURCE_DIR": "${{ runner.temp }}/src", "VARIANT": "${{ matrix.variant }}",
             "DESKTOP": "${{ matrix.variant == 'desktop' && '1' || '0' }}",
             "PR": out("auth", "pr"), "HEAD_SHA": out("auth", "head-sha"), **PLAN_ENV,
             **NO_IMPLICIT_BARE_REPO}


def test_git_on_the_build_runner_never_reads_a_bare_repository_planted_by_the_pr():
    env = step("build", "build").get("env") or {}
    assert {k: env.get(k) for k in NO_IMPLICIT_BARE_REPO} == NO_IMPLICIT_BARE_REPO


def build_argv(variant: str, tmp_path: Path) -> list[str]:
    s = step("build", "build")
    assert s.get("env") == BUILD_ENV
    ctx = {"runner": {"temp": str(tmp_path / "rt")}, "matrix": {"variant": variant},
           "needs": {"auth": {"outputs": {"pr": str(PR), "head-sha": HEAD_SHA}},
                     "plan": {"outputs": {"base": "0.23.3", "version": "0.23.3+2.g1a2b3c4"}}}}
    env = {name: gha.to_string(gha.render(value, ctx)) for name, value in s["env"].items()}
    ran = run_bash(s.get("run", ""), env, tmp_path)
    assert ran.returncode == 0, ran.stderr
    return (tmp_path / "docker.argv").read_text(encoding="utf-8").split("\0")[:-1]


@pytest.mark.parametrize("variant,desktop", [("slim", "0"), ("desktop", "1")])
def test_the_image_is_built_offline_into_an_oci_archive_with_the_trusted_labels(tmp_path, variant, desktop):
    rt = tmp_path / "rt"
    labels = {
        "org.opencontainers.image.revision": HEAD_SHA,
        "org.opencontainers.image.source": "https://github.com/" + REPOSITORY,
        "org.opencontainers.image.version": "0.23.3+2.g1a2b3c4",
        "com.nousresearch.hermes-agent.preview.pr": str(PR),
        "com.nousresearch.hermes-agent.preview.variant": variant,
        "com.nousresearch.hermes-agent.preview.base": "0.23.3",
    }
    # Exactly this argv: no --allow, --network, --secret, --ssh, --build-context, cache, --push, --load.
    assert build_argv(variant, tmp_path) == [
        "buildx", "build", "--platform", "linux/amd64", "--file", f"{rt}/src/Dockerfile",
        "--build-arg", f"HERMES_BOT_DESKTOP={desktop}", "--provenance=false", "--sbom=false",
        *itertools.chain.from_iterable(("--label", f"{k}={v}") for k, v in labels.items()),
        "--output", f"type=oci,dest={rt}/out/{variant}.oci.tar", f"{rt}/src",
    ]


def test_the_build_script_names_no_entitlement_secret_cache_or_push():
    text = str(step("build", "build").get("run", ""))
    assert "docker buildx build" in text
    for flag in ("--allow", "--network", "--secret", "--ssh", "--build-context", "--cache-from", "--cache-to",
                 "--push", "--load"):
        assert flag not in text, flag


def test_nothing_is_cached_between_runs():
    uses = [str(s.get("uses", "")) for name in jobs() for s in steps(name)]
    assert uses and not [u for u in uses if u.startswith(("actions/cache", "useblacksmith/"))]
    assert not [(name, s.get("id")) for name in jobs() for s in steps(name) if "cache" in (s.get("with") or {})]
    assert not [path for path, text in strings(workflow()) if "cache-from" in text or "cache-to" in text]


def test_no_job_token_can_restore_or_save_an_actions_cache():
    # The build runner runs PR code inside BuildKit: its runtime token gets no cache access.
    assert workflow().get("cache-mode") == "none"
    assert jobs() and not [name for name, spec in jobs().items() if "cache-mode" in spec]


def test_every_action_is_one_of_the_pinned_commits():
    uses = {str(s.get("uses")) for name in jobs() for s in steps(name) if "uses" in s}
    assert uses == {CHECKOUT, SETUP_PYTHON, UPLOAD, DOWNLOAD, BUILDX, APP_TOKEN}
    assert all(re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u) for u in uses)


# --- artifacts and outputs ------------------------------------------------------------------

def artifact_steps() -> dict:
    return {(name, s.get("id")): s.get("with") for name in jobs() for s in steps(name)
            if str(s.get("uses", "")).startswith(("actions/upload-artifact@", "actions/download-artifact@"))}


def test_artifacts_are_the_two_images_and_the_trusted_result_only():
    assert artifact_steps() == {
        ("build", "upload"): {"name": "preview-image-${{ matrix.variant }}",
                              "path": "${{ runner.temp }}/out/${{ matrix.variant }}.oci.tar",
                              "retention-days": 1, "compression-level": 0, "if-no-files-found": "error"},
        # By name, each into its own directory: with `name` the pinned action extracts into
        # `path` itself, for one artifact as for two (src/download-artifact.ts L185-196).
        ("publish", "download-slim"): {"name": "preview-image-slim",
                                       "path": "${{ runner.temp }}/in/preview-image-slim"},
        ("publish", "download-desktop"): {"name": "preview-image-desktop",
                                          "path": "${{ runner.temp }}/in/preview-image-desktop"},
        ("report", "upload"): {"name": "preview-result", "path": "${{ runner.temp }}/preview-result.json",
                               "overwrite": True, "retention-days": 30, "if-no-files-found": "error"},
    }


PLANS = [[], ["slim"], ["desktop"], ["slim", "desktop"]]


def step_runs(spec: Mapping[str, Any], ctx: Mapping[str, Any]) -> bool:
    """Whether a step of a running job starts: no ``if`` is ``success()``, and an ``if`` naming no
    status function is ``success() && (<if>)``; every earlier step succeeded here."""
    status = {"always": True, "cancelled": False, "failure": False, "success": True}
    return gha.condition(job_if(spec), {**ctx, "__status__": status})


@pytest.mark.parametrize("planned", PLANS, ids=lambda planned: "+".join(planned) or "none")
def test_publish_downloads_exactly_the_planned_variants(planned):
    ctx = {"github": github(), "needs": {"plan": {"outputs": {"variants": json.dumps(planned)}}}}
    names = [(s.get("with") or {}).get("name") for s in steps("publish")
             if str(s.get("uses", "")).startswith("actions/download-artifact@") and step_runs(s, ctx)]
    assert names == [f"preview-image-{variant}" for variant in planned]


def outputs_of(job_name: str) -> dict:
    return job(job_name).get("outputs") or {}


def test_auth_outputs_the_identity_it_checked():
    gate = {name: f"${{{{ steps.gate.outputs.{name} }}}}" for name in
            ("pr", "comment-id", "requester-login", "requester-id")}
    # head-sha is the commit the member named, once it equals the PR head; refusal and
    # current-head are written only by resolve, which runs only after membership succeeded.
    resolve = {name: f"${{{{ steps.resolve.outputs.{name} }}}}" for name in
               ("head-sha", "head-repo", "refusal", "current-head")}
    assert outputs_of("auth") == {**gate, **resolve}


def test_plan_outputs_the_trusted_build_values():
    names = ("base", "version", "distance", "commit-date", "slim-tag", "desktop-tag", "variants")
    assert outputs_of("plan") == {name: f"${{{{ steps.plan.outputs.{name} }}}}" for name in names}


def test_publish_outputs_one_outcome_digest_and_detail_per_variant():
    names = [f"{v}-{f}" for v in ("slim", "desktop") for f in ("outcome", "digest", "detail")]
    assert outputs_of("publish") == {name: f"${{{{ steps.publish.outputs.{name} }}}}" for name in names}


def test_build_and_report_output_nothing():
    assert "outputs" not in job("build") and "outputs" not in job("report") and job("build") and job("report")


# --- retired concepts -----------------------------------------------------------------------

# Exact retired names: the publish concurrency group docker-preview-publish-pr-<N> is not one.
RETIRED_IN_PREVIEW = re.compile(
    r"labeled|'preview-image'|preview-image([^-s]|$)|preview-publish-approval|docker-preview-cleanup"
    r"|azurecr|hermesagentpreviews|\bACR_|PREVIEW_AUTH_|(?<![\w-])preview-auth(?![\w-])"
    r"|(?<![\w-])preview-publish(?![\w-])", re.IGNORECASE)
# Docker Hub's lowercase image name; the GitHub repository NousResearch/hermes-agent is fine.
DOCKER_HUB_IMAGE = re.compile(r"nousresearch/hermes-agent")


def test_the_preview_workflow_names_no_retired_mechanism_and_the_image_only_in_comments():
    lines = WORKFLOW_PATH.read_text(encoding="utf-8").splitlines()
    assert lines and not [line for line in lines if RETIRED_IN_PREVIEW.search(line) or (
        DOCKER_HUB_IMAGE.search(line) and not line.strip().startswith("#"))]


def test_the_retired_names_do_not_match_the_publish_concurrency_group():
    assert RETIRED_IN_PREVIEW.search("      group: docker-preview-publish-pr-${{ github.event.issue.number }}") is None


def test_no_workflow_file_keeps_the_label_approval_cleanup_or_publish_follower():
    retired = re.compile(r"'preview-image'|\bpreview-image\b[^-]|preview-publish-approval|docker-preview-cleanup"
                         r"|docker-preview-publish\.yml|Docker preview publish|workflows: \[?\"?Docker preview image")
    hits = [(path.name, line) for path in sorted((ROOT / ".github/workflows").iterdir()) if path.is_file()
            for line in path.read_text(encoding="utf-8").splitlines() if retired.search(line)]
    assert not hits


# --- maintainer documentation ---------------------------------------------------------------

README_PATH = ROOT / ".github/workflows/README.md"


def preview_section() -> str:
    """The README section on /preview: its heading up to the next ``## `` heading."""
    lines = README_PATH.read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("## Preview images")), None)
    assert start is not None, "README has no 'Preview images' section"
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start:end])


@pytest.mark.parametrize("needle", [
    "`/preview`", "`trusted-automation`", "`container-publish`", "`APP_CLIENT_ID`", "`APP_PRIVATE_KEY`",
    "`DOCKERHUB_USERNAME`", "`DOCKERHUB_TOKEN`", "Members: Read-only", "`all-of-nous`",
    "`blacksmith-8vcpu-ubuntu-2404`",
])
def test_the_setup_section_names_each_thing_a_maintainer_configures(needle):
    assert needle in preview_section()


SETUP_SENTENCES = [
    # Using it.
    "comment `/preview <sha>` on the open PR (forks included), where `<sha>` is that commit's full 40-character SHA"
    " in lowercase",
    "The comment must be exactly `/preview`, one space and the SHA, with nothing else: no other text or link and"
    " no space or line break before it. Spaces or line breaks after the SHA are ignored, so pressing Enter before"
    " posting is fine.",
    "The commit must be the PR's head when `auth` reads it: an older commit of the PR, or any commit that is not"
    " the PR's, builds nothing.",
    "A member's comment that starts with `/preview` in any other form (a short SHA, uppercase, extra text or"
    " lines, or `/preview` alone), or that names a commit that is not the PR's head, builds nothing and gets one"
    " short reply naming the PR's current head SHA and the command for it.",
    "Only one preview runs per PR at a time: a `/preview` while one is running is ignored with a short reply"
    " linking the running one; comment again after it finishes.",
    "The run builds only the commit named in the comment: if the head moved after the member reviewed it, `auth`"
    " refuses the request before anything is built.",
    "Comments from others get no reply and start nothing.",
    "Re-running a run is refused and posts nothing; comment again.",
    "cancel a stuck run to free the PR",
    "members of child teams of all-of-nous are admitted",
    "Preview tags stay until someone deletes them",
    "This is the step that switches `/preview` on",
    # Maintainer setup: fork previews.
    "The member's comment is the only gate: it names the commit the member reviewed, and only that commit is"
    " built.",
    # After merge.
    "A member's `/preview`, `/preview <sha7>`, `/preview <SHA>` in uppercase, or `/preview <sha>` of a commit that"
    " is not the head (an older commit of the PR, or one pushed over): one reply naming the current head, no"
    " build.",
    "No job of this workflow can restore or save Actions caches (`cache-mode: none`); `issue_comment` runs are"
    " read-only on main's caches by default anyway.",
    # Limitations.
    "L2: `notify` reads `admit`'s outputs after `admit` failed, and `auth`'s `refusal` and `current-head` after"
    " `auth` failed.",
    "L6: No exactly-once POST.",
    'A cancel during the ack POST can leave a "started" comment unedited.',
    "L8: GitHub does not document that the jobs API shows the first `admit`'s result before the next `admit` of"
    " the same PR reads it. A view that still shows that job running fails closed ('could not start'); only a"
    " view that does not list it at all could let two runs build, and then `publish` stays serialized and"
    " write-once.",
    "L9: `GITHUB_TOKEN` 1,000 requests/hour/repository is shared with all workflows",
    'Exhaustion, or more than 100 runs of one PR, makes a member\'s request "could not start". That is never an'
    " unsafe proceed and never a cancel of an active run.",
    "L10: The `build` runner runs PR code inside BuildKit. A sandbox escape there would expose that job's runtime"
    " token, which can upload artifacts to the same run. `publish` validates them before any credential is"
    " present. The token has no cache access (`cache-mode: none`).",
    "A writer of the same tag inside that window would be overwritten by this run, unnoticed, or overwrite it"
    " (then the HEAD after the copy serves another digest and the variant ends `error`).",
    "`publish` pushes the layers and the manifest by digest first, with no tag (minutes for desktop), then"
    " rechecks that the tag is absent and that the PR is open at the same head, and only then writes the tag."
    " This copy reuses the staged layers.",
    "GitHub's PR check and Docker Hub's tag write aren't atomic: a push or close after the final PR check can"
    " still leave a tag for the old head.",
    "A run stopped before the tag leaves its staged manifest in the repository with no tag, reachable only by its"
    " digest; no job deletes it.",
    # Publish.
    "A tag that already exists is never overwritten: it is `existing` when it holds the manifest digest this run"
    " built, or, for a variant this run did not build, when its platform and its six build metadata values"
    " (revision, source, version, PR, variant and base) are this head's (a metadata match, not a byte"
    " comparison); anything else is `conflict`.",
]


@pytest.mark.parametrize("sentence", SETUP_SENTENCES)
def test_the_setup_section_states_how_it_behaves_and_where_github_limits_it(sentence):
    # Line wrapping in the README does not matter.
    assert sentence in " ".join(preview_section().split())


@pytest.mark.parametrize("word", ["approval", "label", "portal"])
def test_the_setup_section_has_no_retired_or_unrelated_instructions(word):
    assert word not in preview_section().lower()


@pytest.mark.parametrize("retired", [
    r"azurecr", r"hermesagentpreviews", r"acr purge", r"\bACR_", r"PREVIEW_AUTH_", r"(?<![\w-])preview-auth(?![\w-])",
    r"(?<![\w-])preview-publish(?![\w-])",
])
def test_the_setup_section_names_no_retired_registry_environment_or_secret(retired):
    assert re.findall(retired, preview_section(), re.IGNORECASE) == []
