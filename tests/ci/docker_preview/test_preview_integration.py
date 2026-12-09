"""The preview workflow, its CLI and its modules agree with one another.

Each module and the workflow have their own tests; these check the seams between them: the
names admission looks for are the ones the workflow renders, the login grammar of the gate and
of the comments is one grammar, the final PR comment says "published" exactly when the run's
report does, every output a job reads is one its step writes, the env a comment step gets is
enough for its subcommand, and every subcommand the workflow runs is one ``__main__`` serves with
the env its contract names.
"""
from __future__ import annotations

import collections
import fnmatch
import itertools
import json
import os
import re
from pathlib import Path

import pytest

from scripts.ci.docker_preview import __main__ as cli
from scripts.ci.docker_preview import admission, comments, gate, github, oci, pr, report
from tests.ci import _gha_expr as gha
from tests.ci.docker_preview import comment_fakes as fakes
from tests.ci.docker_preview import test_oci as oci_fixtures
from tests.ci.docker_preview.comment_fakes import Canned, admit, job, jobs_path, list_routes, run
from tests.ci.docker_preview.test_preview_workflow import github as github_context
from tests.ci.docker_preview.test_preview_workflow import PLANS, jobs, runs, step_runs, steps, workflow

PR = 1234
BASE = "0.23.3"
RUN_ID = 4242
ACTIVE_RUN_ID = 77
COMMENT_ID = 987
REPO_API = "/repos/NousResearch/hermes-agent"
COMMAND = re.compile(r"python3 -m scripts\.ci\.docker_preview (\S+)")
STEP_OUTPUT = re.compile(r"\$\{\{ steps\.([A-Za-z0-9_-]+)\.outputs\.([A-Za-z0-9_-]+) \}\}")

SUBCOMMANDS = ("gate", "membership", "resolve-pr", "plan", "prepare-context", "validate", "publish", "report",
               "verdict", "admit", "ack", "notify", "finish")

# Set by the runner, never by a step's env.
RUNNER = frozenset({"GITHUB_EVENT_NAME", "GITHUB_EVENT_PATH", "GITHUB_REPOSITORY", "GITHUB_RUN_ATTEMPT",
                    "GITHUB_RUN_ID", "GITHUB_SERVER_URL", "GITHUB_WORKFLOW_SHA", "RUNNER_TEMP"})
_AUTH = ("PR", "COMMENT_ID", "REQUESTER_LOGIN", "REQUESTER_ID", "HEAD_SHA", "HEAD_REPO", "REFUSAL")
_PLAN = ("BASE", "VERSION", "DISTANCE", "COMMIT_DATE", "SLIM_TAG", "DESKTOP_TAG", "VARIANTS")
_PUBLISH = tuple(f"{v}_{f}" for v in ("SLIM", "DESKTOP") for f in ("OUTCOME", "DIGEST", "DETAIL"))
# The CLI contract: each subcommand's env in, runner variables included.
CONTRACT_ENV = {
    "gate": {"GITHUB_EVENT_NAME", "GITHUB_EVENT_PATH", "GITHUB_REPOSITORY", "GITHUB_RUN_ATTEMPT"},
    "membership": {"MEMBERS_TOKEN", "GITHUB_EVENT_PATH"},
    "resolve-pr": {"GH_TOKEN", "PR", "COMMIT"},
    "plan": {"PR", "HEAD_SHA", "RUNNER_TEMP"},
    "prepare-context": {"SOURCE_DIR", "PR", "HEAD_SHA", "BASE", "VERSION", "DISTANCE", "COMMIT_DATE", "VARIANT",
                        "RUNNER_TEMP"},
    "validate": {"PR", "HEAD_SHA", "BASE", "VERSION", "VARIANTS", "RUNNER_TEMP", "GITHUB_RUN_ATTEMPT"},
    "publish": {"DOCKERHUB_USERNAME", "DOCKERHUB_TOKEN", "GH_TOKEN", "PR", "HEAD_SHA", "BASE", "VERSION", "VARIANTS",
                "RUNNER_TEMP", "GITHUB_RUN_ATTEMPT", "GITHUB_REPOSITORY"},
    "report": {"AUTH_RESULT", "PLAN_RESULT", "BUILD_RESULT", "PUBLISH_RESULT", *_AUTH, *_PLAN, *_PUBLISH,
               "ADMIT_RESULT", "DECISION", "ACTIVE_RUN_ID", "ACK_RESULT", "ACK_COMMENT_ID",
               "GITHUB_EVENT_PATH", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_SERVER_URL", "GITHUB_REPOSITORY",
               "GITHUB_WORKFLOW_SHA", "RUNNER_TEMP"},
    "verdict": {"RUNNER_TEMP"},
    "admit": {"GH_TOKEN", "PR", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_REPOSITORY"},
    "ack": {"GH_TOKEN", "PR", "HEAD_SHA", "REQUESTER_LOGIN", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT",
            "GITHUB_REPOSITORY"},
    "notify": {"GH_TOKEN", "PR", "REQUESTER_LOGIN", "HEAD_SHA", "AUTH_RESULT", "REFUSAL", "CURRENT_HEAD",
               "ADMIT_RESULT", "DECISION", "ACTIVE_RUN_ID", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_REPOSITORY"},
    "finish": {"GH_TOKEN", "COMMENT_ID", "PR", "HEAD_SHA", "REQUESTER_LOGIN", "SLIM_TAG", "DESKTOP_TAG",
               "SLIM_OUTCOME", "SLIM_DIGEST", "DESKTOP_OUTCOME", "DESKTOP_DIGEST", "PLAN_RESULT", "BUILD_RESULT",
               "PUBLISH_RESULT", "REPORT_RESULT", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_REPOSITORY"},
}

# A value for every env key a comment step may carry; a key missing here fails the test.
SAMPLES = {
    "GH_TOKEN": "token-for-tests",
    "PR": str(PR),
    "HEAD_SHA": fakes.HEAD_SHA,
    "REQUESTER_LOGIN": fakes.LOGIN,
    "AUTH_RESULT": "success",
    "REFUSAL": "",
    "CURRENT_HEAD": "",
    "ADMIT_RESULT": "failure",
    "DECISION": "busy",
    "ACTIVE_RUN_ID": str(ACTIVE_RUN_ID),
    "COMMENT_ID": str(COMMENT_ID),
    "SLIM_TAG": fakes.SLIM_TAG,
    "DESKTOP_TAG": fakes.DESKTOP_TAG,
    "SLIM_OUTCOME": "published",
    "SLIM_DIGEST": fakes.SLIM_DIGEST,
    "DESKTOP_OUTCOME": "published",
    "DESKTOP_DIGEST": fakes.DESKTOP_DIGEST,
    "PLAN_RESULT": "success",
    "BUILD_RESULT": "success",
    "PUBLISH_RESULT": "success",
    "REPORT_RESULT": "success",
}

OUTCOME_GRID = ("published", "existing", "conflict", "stale-head", "closed", "missing", "error", "not-attempted",
                "unknown")


@pytest.fixture(autouse=True)
def _no_unexpected_requests():
    Canned.instances.clear()
    yield
    assert [call for fetch in Canned.instances for call in fetch.unexpected] == []


def command_steps() -> list[tuple[str, dict, str]]:
    """``(job, step, subcommand)`` for every step that runs the preview CLI."""
    found = []
    for job_name in jobs():
        for spec in steps(job_name):
            for match in COMMAND.finditer(str(spec.get("run", ""))):
                found.append((job_name, spec, match.group(1)))
    return found


def step_of(subcommand: str) -> dict:
    matches = [spec for _, spec, name in command_steps() if name == subcommand]
    assert len(matches) == 1, f"{subcommand}: {len(matches)} steps"
    return matches[0]


def read_outputs(job_name: str) -> dict[str, tuple[str, str]]:
    """A job's ``outputs``: output name -> (step id, step output key) it is read from."""
    read = {}
    for name, value in (jobs()[job_name].get("outputs") or {}).items():
        match = STEP_OUTPUT.fullmatch(str(value).strip())
        assert match, f"{job_name}.outputs.{name} is not one step output: {value!r}"
        read[name] = (match.group(1), match.group(2))
    return read


# ── IT-1: names ──────────────────────────────────────────────────────────────


def test_it1_run_and_admit_job_names_render_to_what_admission_looks_for():
    context = {"github": github_context()}
    assert github_context()["event"]["issue"]["number"] == PR
    assert gha.render(workflow()["run-name"], context) == admission.RUN_NAME_FORMAT.format(pr=PR)
    assert gha.render(jobs()["admit"]["name"], context) == admission.ADMIT_JOB_FORMAT.format(pr=PR)


# ── IT-2: login grammar ──────────────────────────────────────────────────────


def test_it2_gate_and_comments_share_one_login_grammar():
    assert gate.LOGIN_PATTERN.pattern == comments.LOGIN_PATTERN.pattern
    assert gate.LOGIN_PATTERN.flags == comments.LOGIN_PATTERN.flags


# ── IT-3: the final comment against the report ───────────────────────────────


def report_status(slim: str, desktop: str) -> tuple[str, dict]:
    env = {
        "AUTH_RESULT": "success", "ADMIT_RESULT": "success", "DECISION": "proceed", "ACK_RESULT": "success",
        "PLAN_RESULT": "success", "BUILD_RESULT": "success", "PUBLISH_RESULT": "success",
        "PR": str(PR), "HEAD_SHA": fakes.HEAD_SHA, "BASE": BASE, "VARIANTS": '["slim","desktop"]',
        "SLIM_OUTCOME": slim, "SLIM_DIGEST": fakes.SLIM_DIGEST,
        "DESKTOP_OUTCOME": desktop, "DESKTOP_DIGEST": fakes.DESKTOP_DIGEST,
        "GITHUB_REPOSITORY": fakes.REPOSITORY, "GITHUB_RUN_ID": str(RUN_ID), "GITHUB_RUN_ATTEMPT": "1",
    }
    data = report.build_result(env)
    return data["status"], data["variants"]


@pytest.mark.parametrize(("slim", "desktop"), list(itertools.product(OUTCOME_GRID, repeat=2)))
def test_it3_the_final_comment_is_success_or_half_exactly_when_the_report_is(slim, desktop):
    status, variants = report_status(slim, desktop)
    checked = comments.check_variants(
        comments.Reported(variants["slim"]["tag"], slim, fakes.SLIM_DIGEST),
        comments.Reported(variants["desktop"]["tag"], desktop, fakes.DESKTOP_DIGEST),
        pr=PR, sha7=fakes.SHA7)
    state = comments.final_state(*checked, {name: "success" for name in comments.RESULT_JOBS})
    assert (state is comments.State.SUCCESS) == (status in report.GREEN), (state, status)
    assert (state is comments.State.HALF) == (status == "partial"), (state, status)


# ── IT-4: step outputs against the job outputs the workflow reads ────────────


def admit_world(*others: dict, jobs_by_run: dict | None = None, rereads: dict | None = None) -> Canned:
    routes = list_routes({"in_progress": [run(RUN_ID), *others]})
    for run_id, run_jobs in {RUN_ID: [job("auth"), admit(status="in_progress", conclusion=None)],
                             **(jobs_by_run or {})}.items():
        routes[("GET", jobs_path(run_id))] = (200, {"total_count": len(run_jobs), "jobs": run_jobs})
    for run_id, data in (rereads or {}).items():
        routes[("GET", fakes.run_path(run_id))] = (200, data)
    return Canned(routes)


def written(tmp_path, name: str, call) -> dict:
    folder = tmp_path / name
    folder.mkdir()
    env = fakes.base_env(folder, GITHUB_RUN_ID=str(RUN_ID))
    call(env)
    return fakes.outputs(env)


def test_it4_every_output_read_is_written_and_every_output_written_is_read(tmp_path):
    busy_world = admit_world(run(ACTIVE_RUN_ID), jobs_by_run={ACTIVE_RUN_ID: [job("auth"), admit()]},
                             rereads={ACTIVE_RUN_ID: run(ACTIVE_RUN_ID)})
    ack_fetch = Canned({("POST", f"{REPO_API}/issues/{PR}/comments"): (201, {"id": COMMENT_ID})})
    scenarios = {
        ("admit", "proceed"): written(tmp_path, "proceed", lambda env: admission.main(env, admit_world(), fakes.Clock())),
        ("admit", "busy"): written(tmp_path, "busy", lambda env: admission.main(env, busy_world, fakes.Clock())),
        ("ack", "201"): written(tmp_path, "ack", lambda env: comments.main_ack(env, ack_fetch)),
    }
    needed = {("admit", "proceed"): {"decision"}, ("admit", "busy"): {"decision", "active-run-id"},
              ("ack", "201"): {"comment-id"}}
    assert scenarios[("admit", "busy")]["active-run-id"] == str(ACTIVE_RUN_ID)
    for job_name in ("admit", "ack"):
        read = read_outputs(job_name)
        assert {step_id for step_id, _ in read.values()} == {job_name}
        keys = {key for _, key in read.values()}
        for (scenario_job, scenario), outputs in scenarios.items():
            if scenario_job != job_name:
                continue
            assert set(outputs) <= keys, (scenario, set(outputs) - keys)
            assert needed[(scenario_job, scenario)] <= keys, (scenario, needed[(scenario_job, scenario)] - keys)
            assert needed[(scenario_job, scenario)] <= set(outputs), scenario


# ── IT-5: the step env is enough for its subcommand ──────────────────────────


def run_cli(monkeypatch, tmp_path, subcommand: str, fetch: Canned) -> tuple[int, dict]:
    keys = set(step_of(subcommand).get("env") or {})
    missing = keys - set(SAMPLES)
    assert not missing, f"{subcommand}: no sample value for {sorted(missing)}"
    env = {key: SAMPLES[key] for key in keys}
    env.update(fakes.env_files(tmp_path), GITHUB_RUN_ID=str(RUN_ID), GITHUB_RUN_ATTEMPT="1",
               GITHUB_REPOSITORY=fakes.REPOSITORY)
    tokens = []

    def transport(base, token=None):
        tokens.append((base, token))
        return fetch

    monkeypatch.setattr(github, "http_fetch", transport)
    for key in list(os.environ):
        monkeypatch.delenv(key)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    code = cli.main([subcommand])
    assert tokens == [(cli.API, env.get("GH_TOKEN"))]
    return code, env


def test_it5_admit_gets_enough_from_its_step_env(monkeypatch, tmp_path):
    fetch = admit_world()
    code, env = run_cli(monkeypatch, tmp_path, "admit", fetch)
    assert code == 0
    assert fakes.outputs(env) == {"decision": "proceed"}
    assert {method for method, _, _ in fetch.calls} == {"GET"}


def test_it5_ack_gets_enough_from_its_step_env(monkeypatch, tmp_path):
    fetch = Canned({("POST", f"{REPO_API}/issues/{PR}/comments"): (201, {"id": COMMENT_ID})})
    code, _ = run_cli(monkeypatch, tmp_path, "ack", fetch)
    assert code == 0
    assert [(method, path) for method, path, _ in fetch.calls] == [("POST", f"{REPO_API}/issues/{PR}/comments")]


def test_it5_notify_gets_enough_from_its_step_env(monkeypatch, tmp_path):
    fetch = Canned({("POST", f"{REPO_API}/issues/{PR}/comments"): (201, {"id": 1})})
    code, _ = run_cli(monkeypatch, tmp_path, "notify", fetch)
    assert code == 0
    assert [(method, path) for method, path, _ in fetch.calls] == [("POST", f"{REPO_API}/issues/{PR}/comments")]
    assert comments.run_url(ACTIVE_RUN_ID) in (fetch.calls[0][2] or {})["body"]


def test_it5_finish_gets_enough_from_its_step_env(monkeypatch, tmp_path):
    path = f"{REPO_API}/issues/comments/{COMMENT_ID}"
    fetch = Canned({("PATCH", path): (200, {"id": COMMENT_ID})})
    code, _ = run_cli(monkeypatch, tmp_path, "finish", fetch)
    assert code == 0
    assert [(method, call_path) for method, call_path, _ in fetch.calls] == [("PATCH", path)]


# ── IT-6: CLI coverage ───────────────────────────────────────────────────────


def test_it6_the_workflow_runs_each_subcommand_once_and_main_serves_each():
    used = collections.Counter(name for _, _, name in command_steps())
    assert set(used) <= set(cli.COMMANDS), set(used) - set(cli.COMMANDS)
    assert used == collections.Counter(SUBCOMMANDS)
    assert set(cli.COMMANDS) == set(SUBCOMMANDS)


@pytest.mark.parametrize("subcommand", SUBCOMMANDS)
def test_it6_each_step_env_is_its_contract_env(subcommand):
    assert set(step_of(subcommand).get("env") or {}) == CONTRACT_ENV[subcommand] - RUNNER


# ── IT-7: the downloaded artifacts are the layout validate accepts ───────────

# actions/download-artifact at the pinned 3e5f45b2cfb9172054b4087a40e8e0b5a5461e7c, from
# src/download-artifact.ts: `name` selects that one artifact and fails when it is absent (L85-95);
# `pattern` keeps the run's artifacts whose name matches (L157-160); each selected artifact is
# extracted into `path` itself for a `name` download, with merge-multiple, or when exactly one
# was selected, else into `path/<artifact name>` (L185-196).
def download_artifact(inputs: dict[str, str], uploaded: dict[str, str]) -> dict[str, Path]:
    """Artifact name -> the directory the pinned action extracts it into."""
    if "name" in inputs:
        assert inputs["name"] in uploaded, f"artifact {inputs['name']} not found: the step fails"
        selected = [inputs["name"]]
    else:
        selected = [name for name in uploaded if fnmatch.fnmatchcase(name, inputs.get("pattern", "*"))]
    into_path = "name" in inputs or inputs.get("merge-multiple") == "true" or len(selected) == 1
    return {name: Path(inputs["path"]) if into_path else Path(inputs["path"]) / name for name in selected}


def downloaded(tmp_path, planned: list[str]) -> Path:
    """Run publish's download steps against the artifacts the build legs of ``planned`` upload
    (each one file, ``<variant>.oci.tar``), and return the directory validate reads."""
    runner_temp = tmp_path / "rt"
    uploaded = {f"preview-image-{variant}": variant for variant in planned}
    ctx = {"github": github_context(), "runner": {"temp": str(runner_temp)},
           "needs": {"plan": {"outputs": {"variants": json.dumps(planned)}}}}
    for spec in steps("publish"):
        if not str(spec.get("uses", "")).startswith("actions/download-artifact@") or not step_runs(spec, ctx):
            continue
        inputs = {key: gha.to_string(gha.render(value, ctx)) for key, value in (spec.get("with") or {}).items()}
        for name, directory in download_artifact(inputs, uploaded).items():
            variant = uploaded[name]
            oci_fixtures.build(directory / f"{variant}.oci.tar", variant)
    return runner_temp / "in"


@pytest.mark.parametrize("planned", PLANS, ids=lambda planned: "+".join(planned) or "none")
def test_it7_the_downloaded_artifacts_are_exactly_what_validate_accepts(tmp_path, planned):
    # One missing variant (a retry after a partial publish) downloads one artifact: it must land
    # in its variant directory as two do, or validate refuses every later request on that head.
    validated = oci.validate_artifacts(downloaded(tmp_path, planned), planned, oci_fixtures.EXPECTED)
    assert list(validated) == planned


def test_it7_the_model_reproduces_the_single_pattern_match_of_the_pinned_action(tmp_path):
    # The layout a `pattern: preview-image-*` download leaves for one planned variant.
    dirs = download_artifact({"pattern": "preview-image-*", "path": str(tmp_path / "in")},
                             {"preview-image-desktop": "desktop"})
    assert dirs == {"preview-image-desktop": tmp_path / "in"}
    oci_fixtures.build(tmp_path / "in" / "desktop.oci.tar", "desktop")
    with pytest.raises(oci.ArchiveRefused, match="not exactly the planned variants"):
        oci.validate_artifacts(tmp_path / "in", ["desktop"], oci_fixtures.EXPECTED)


# ── IT-8: the commit a member named is the only commit built ─────────────────

REVIEWED = fakes.HEAD_SHA
PUSHED = "e" * 40
PULL_PATH = f"{REPO_API}/pulls/{PR}"


def pull(head: str) -> dict:
    return {"number": PR, "state": "open", "base": {"repo": {"full_name": fakes.REPOSITORY}},
            "head": {"sha": head, "repo": {"full_name": "someone/hermes-agent"}}}


def auth_steps(monkeypatch, tmp_path, body: str, head_now: str) -> tuple[str, dict]:
    """``gate`` then ``resolve-pr`` with the env their steps get, as one ``auth`` job: the job's
    result and its outputs (membership is taken as passed)."""
    event = {"action": "created", "repository": {"full_name": fakes.REPOSITORY},
             "issue": {"number": PR, "pull_request": {"url": "x"}},
             "comment": {"id": COMMENT_ID, "body": body, "user": {"login": fakes.LOGIN, "id": 1, "type": "User"}}}
    (tmp_path / "event.json").write_text(json.dumps(event), encoding="utf-8")
    runner = {"GITHUB_EVENT_NAME": "issue_comment", "GITHUB_EVENT_PATH": str(tmp_path / "event.json"),
              "GITHUB_REPOSITORY": fakes.REPOSITORY, "GITHUB_RUN_ATTEMPT": "1"}
    step_outputs: dict[str, dict] = {}
    monkeypatch.setattr(github, "http_fetch", lambda base, token=None: Canned({("GET", PULL_PATH): (200, pull(head_now))}))
    for step_id, main in (("gate", gate.main), ("resolve", pr.main)):
        spec = next(spec for spec in steps("auth") if spec.get("id") == step_id)
        ctx = {"github": github_context(), "steps": {key: {"outputs": value} for key, value in step_outputs.items()}}
        env = {key: gha.to_string(gha.render(value, ctx)) for key, value in (spec.get("env") or {}).items()}
        folder = tmp_path / step_id
        folder.mkdir()
        env.update(runner, **fakes.env_files(folder))
        code = main(env)
        step_outputs[step_id] = fakes.outputs(env)
        if code != 0:
            break
    ctx = {"steps": {key: {"outputs": value} for key, value in step_outputs.items()}}
    outputs = {name: gha.to_string(gha.render(value, ctx)) for name, value in jobs()["auth"]["outputs"].items()}
    return ("success" if code == 0 else "failure"), outputs


def downstream(auth_result: str, auth_outputs: dict) -> dict[str, bool]:
    results = {"auth": auth_result, "admit": "skipped"}
    outputs = {"auth": auth_outputs}
    return {name: runs(jobs()[name], results, outputs=outputs) for name in ("admit", "notify")}


def test_it8_the_reviewed_commit_is_built_when_it_is_the_head(monkeypatch, tmp_path):
    result, outputs = auth_steps(monkeypatch, tmp_path, f"/preview {REVIEWED}", REVIEWED)
    assert result == "success"
    assert outputs["head-sha"] == REVIEWED and outputs["refusal"] == ""
    assert runs(jobs()["admit"], {"auth": "success"}) is True


@pytest.mark.parametrize("body", [f"/preview {REVIEWED}", f"/preview {REVIEWED[:7]}", "/preview",
                                  f"/preview {REVIEWED.upper()}", f"/preview {REVIEWED}\n",
                                  f"/preview {REVIEWED} please"])
def test_it8_a_push_after_the_review_builds_nothing_and_the_member_is_told_the_new_head(monkeypatch, tmp_path, body):
    result, outputs = auth_steps(monkeypatch, tmp_path, body, PUSHED)
    assert result == "failure"
    assert outputs["head-sha"] == "" and outputs["current-head"] == PUSHED
    assert downstream(result, outputs) == {"admit": False, "notify": True}

    spec = step_of("notify")
    ctx = {"github": github_context(),
           "needs": {"auth": {"result": result, "outputs": outputs}, "admit": {"result": "skipped", "outputs": {}}}}
    env = {key: gha.to_string(gha.render(value, ctx)) for key, value in (spec.get("env") or {}).items()}
    env.update(fakes.env_files(tmp_path), GITHUB_RUN_ID=str(RUN_ID), GITHUB_RUN_ATTEMPT="1",
               GITHUB_REPOSITORY=fakes.REPOSITORY)
    fetch = Canned({("POST", f"{REPO_API}/issues/{PR}/comments"): (201, {"id": 1})})
    assert comments.main_notify(env, fetch) == 0
    reply = fetch.calls[0][2]["body"]
    assert f"`/preview {PUSHED}`" in reply
    assert REVIEWED not in reply and REVIEWED[:7] not in reply and "please" not in reply
