"""Canary E2E is manual-only now that Stable Release runs the canary suites directly;
Stable Release's own track-canary-red job updates the install-e2e-red tracker on every
canary completion (avoiding GitHub Actions' workflow_run suppression on GITHUB_TOKEN
dispatches), while install-e2e-red.yml remains manual-only for preview/replay.

The real workflow files are evaluated with the repo's Actions-expression evaluator
for each way a run starts, and the commit step is replayed in Bash.
"""
import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from scripts.releases import lanes as lane_set
from tests.ci import _gha_expr as gha
from tests.ci import workflow_steps

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github/workflows"
CANARY_COMMIT = "0123456789abcdef0123456789abcdef01234567"
MAIN_TIP = "fedcba9876543210fedcba9876543210fedcba98"
UPSTREAM = "NousResearch/hermes-agent"
RUN_ID = 4242


def load(name: str) -> dict:
    return YAML(typ="base").load((WORKFLOWS / name).read_text(encoding="utf-8"))


def dispatched(commit: str = "") -> dict:
    return {"github": {"event_name": "workflow_dispatch", "repository": UPSTREAM, "sha": MAIN_TIP, "run_id": RUN_ID,
                       "event": {}},
            "inputs": {"commit": commit}}


def resolved_commit(ctx: dict) -> str:
    step = next(s for s in load("canary-e2e.yml")["jobs"]["resolve"]["steps"] if s.get("id") == "commit")
    return workflow_steps.outputs(step, ctx)["commit"]


def test_canary_e2e_and_red_tracker_replay_are_manual_only():
    canary_e2e = load("canary-e2e.yml")
    # Daily canaries run ci, install-e2e, and windows-live inside Stable Release;
    # keeping workflow_run on canary-e2e.yml would run the ~1,400-minute set twice.
    assert set(canary_e2e["on"]) == {"workflow_dispatch"}
    # Canary Release dispatches Stable Release with GITHUB_TOKEN, so GitHub Actions
    # suppresses downstream workflow_run events; Stable Release runs track-canary-red
    # directly and install-e2e-red.yml stays manual-only for dry-run preview/replay.
    assert set(load("install-e2e-red.yml")["on"]) == {"workflow_dispatch"}


@pytest.mark.parametrize(("ctx", "commit"), [
    (dispatched(CANARY_COMMIT), CANARY_COMMIT),
    (dispatched(), MAIN_TIP),
])
def test_the_commit_under_test_is_the_dispatched_commit_or_head(ctx, commit):
    assert resolved_commit(ctx) == commit
    assert gha.render(load("canary-e2e.yml")["run-name"], ctx) == f"Canary E2E on {commit}"
    assert gha.render(load("canary-e2e.yml")["concurrency"]["group"], ctx) == f"canary-e2e-{RUN_ID}"
    assert load("canary-e2e.yml")["concurrency"]["cancel-in-progress"] == "false"


def test_a_dispatched_commit_must_be_a_full_sha():
    with pytest.raises(AssertionError, match="full 40-hex SHA"):
        resolved_commit(dispatched("main"))


def test_every_call_is_the_claims_call_on_the_dispatched_commit():
    canary_jobs = load("canary-e2e.yml")["jobs"]
    claim_jobs = load("stable-release.yml")["jobs"]
    calls = {name: job for name, job in canary_jobs.items() if "uses" in job}
    # The claim's whole E2E set: a dropped call is a suite manual dispatches stop covering.
    assert {job["uses"] for job in calls.values()} == {
        "./.github/workflows/ci.yaml",
        "./.github/workflows/install-e2e.yml",
        "./.github/workflows/windows-venv-e2e.yml",
    }
    for name, job in calls.items():
        assert job["needs"] == "resolve", name
        assert job["with"]["commit"] == "${{ needs.resolve.outputs.commit }}", name
        claim = [c for c in claim_jobs.values() if c.get("uses") == job["uses"]]
        assert len(claim) == 1, f"{name}: stable-release.yml calls {job['uses']} {len(claim)} times"
        # The claim tag and a retry's test overlay are the inputs a manual commit dispatch has no
        # value for.
        expected = {k: v for k, v in claim[0]["with"].items() if k not in {"commit", "exclude-ref", "tested-commit"}}
        assert {k: v for k, v in job["with"].items() if k != "commit"} == expected, name
        # A nested job asking for more than the caller grants fails the run at startup.
        assert job.get("permissions") == claim[0].get("permissions"), name
        assert job.get("secrets") == claim[0].get("secrets"), name


@pytest.mark.parametrize(("dry_run", "shared"), [(False, True), (True, False)])
def test_a_live_tracker_replay_queues_with_automatic_runs(dry_run, shared):
    """Two runs that can write the issue at once could both create one; a preview writes nothing."""
    ctx = {"github": {"event_name": "workflow_dispatch", "run_id": RUN_ID, "event": {}},
           "inputs": {"run-id": "1", "dry-run": dry_run}}
    group = gha.render(load("install-e2e-red.yml")["concurrency"]["group"], ctx)
    assert group == ("install-e2e-red-tracker-auto" if shared else f"install-e2e-red-tracker-{RUN_ID}")


def _call_closure(rel: str, seen: set[str]) -> None:
    if rel in seen:
        return
    seen.add(rel)
    for job in load(rel)["jobs"].values():
        uses = job.get("uses", "")
        if uses.startswith("./.github/workflows/"):
            _call_closure(uses.removeprefix("./.github/workflows/"), seen)


def test_artifacts_are_named_for_the_commit_under_test():
    """Under a commit-pinned dispatch github.sha is main's tip, so a name built from it labels the wrong commit."""
    called: set[str] = set()
    for job in load("canary-e2e.yml")["jobs"].values():
        if "uses" in job:
            _call_closure(job["uses"].removeprefix("./.github/workflows/"), called)
    ctx = {"github": {"sha": MAIN_TIP}, "inputs": {"commit": CANARY_COMMIT}}
    uploads = [(rel, step) for rel in sorted(called) for job in load(rel)["jobs"].values()
               for step in job.get("steps", []) if "upload-artifact@" in str(step.get("uses", ""))]
    assert uploads
    for rel, step in uploads:
        name = step["with"].get("name", "")  # unset: upload-artifact's default, "artifact"
        assert MAIN_TIP not in str(gha.render(name, ctx)), f"{rel}: {name}"


@pytest.mark.parametrize(("admit_result", "policy", "cancelled", "tracks"), [
    ("success", "canary", False, True),
    ("success", "stable", False, False),
    ("failure", "canary", False, False),
    ("skipped", "canary", False, False),
    ("success", "canary", True, False),
])
def test_stable_release_tracks_only_completed_admitted_canary_runs(admit_result, policy, cancelled, tracks):
    stable = load("stable-release.yml")
    job = stable["jobs"]["track-canary-red"]
    assert job["needs"] == ["admit", "complete"]
    assert str(job.get("continue-on-error")).lower() == "true"
    assert job["permissions"] == {"contents": "read", "actions": "read", "issues": "write"}
    assert job["concurrency"]["cancel-in-progress"] == "false"
    ctx = {
        "github": {"run_id": RUN_ID},
        "needs": {
            "admit": {"result": admit_result, "outputs": {"policy": policy}},
            "complete": {"result": "failure"},
        },
        "__status__": {
            "always": True,
            "cancelled": cancelled,
            "success": not cancelled and admit_result in {"success", "skipped"},
            "failure": not cancelled and admit_result == "failure",
        },
    }
    assert gha.condition(job["if"], ctx) is tracks
    # Canary tracking shares the exact lock group as live manual replays so both cannot open a tracker.
    expected_group = "install-e2e-red-tracker-auto" if policy == "canary" else f"install-e2e-red-tracker-{RUN_ID}"
    assert gha.render(job["concurrency"]["group"], ctx) == expected_group
    # red-tracker.mjs drops this job by name: a failed tracker run is not a red release.
    assert job["name"] == "Update the install-e2e-red tracker"
    # Diagnostic calls must keep the "Build diagnostic " prefix so red-tracker.mjs ignores them.
    for call in lane_set.DIAGNOSTIC_CALLS:
        assert stable["jobs"][call]["name"].startswith("Build diagnostic "), call


def _discord_context(tag: str, complete: str, webhook: str = "", cancelled: bool = False, attempt: int = 1) -> dict:
    return {
        "github": {"run_id": RUN_ID, "run_attempt": attempt, "repository": UPSTREAM, "token": "t",
                   "server_url": "https://github.com"},
        "inputs": {"tag": tag},
        "secrets": {"DISCORD_WEBHOOK_URL": webhook},
        # A refused claim has no policy output, and complete still runs (always()) and fails.
        "needs": {"admit": {"result": "failure", "outputs": {}}, "complete": {"result": complete}},
        "__status__": {"always": True, "cancelled": cancelled, "success": False, "failure": not cancelled},
    }


@pytest.mark.parametrize(("tag", "cancelled", "attempt", "posts"), [
    ("canary.20261229T064713Z-v1.1.2", False, 1, True),
    ("canary.20261229T064713Z-v1.1.2", False, 2, False),
    ("canary.20261229T064713Z-v1.1.2", True, 1, False),
    ("rc.1-v1.1.2", False, 1, False),
    ("commit.20261229T064713Z-v1.1.2", False, 1, False),
])
def test_discord_hears_about_every_finished_canary_and_nothing_else(tag, cancelled, attempt, posts):
    jobs = load("stable-release.yml")["jobs"]
    job = jobs["notify-canary-discord"]
    assert gha.condition(job["if"], _discord_context(tag, "failure", cancelled=cancelled, attempt=attempt)) is posts
    # A Discord outage must not turn a green canary red.
    assert job["continue-on-error"] == "true"
    assert not [name for name, other in jobs.items() if "notify-canary-discord" in other.get("needs", [])]


CANARY_TAG = "canary.20261229T064713Z-v1.1.2"


def _post_discord_status(tmp_path, complete: str, *, provisioned: bool = True, runs: tuple = ()) -> tuple[str, list]:
    """Run the real step against a local webhook; ``runs`` are the workflow's (tag, id, conclusion)."""
    received = []

    class Webhook(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *_args):
            pass

    listing = [{"display_title": f"Canary release {tag}", "id": run, "conclusion": conclusion}
               for tag, run, conclusion in ((CANARY_TAG, RUN_ID, None), *runs)]
    (tmp_path / "runs.json").write_text(json.dumps({"workflow_runs": listing}), encoding="utf-8")
    # gh applies --jq (its last argument) to the response; real jq stands in for it.
    gh = tmp_path / "gh"
    gh.write_text(f'#!/bin/sh\nfor filter; do :; done\nexec jq -r "$filter" "{tmp_path}/runs.json"\n', encoding="utf-8")
    gh.chmod(0o755)
    (step,) = load("stable-release.yml")["jobs"]["notify-canary-discord"]["steps"]
    with HTTPServer(("127.0.0.1", 0), Webhook) as server:
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/webhook" if provisioned else ""
        ctx = _discord_context(CANARY_TAG, complete, url)
        env = {name: gha.to_string(gha.render(value, ctx)) for name, value in step["env"].items()}
        subprocess.run(["bash", "-e", "-c", step["run"]], check=True, timeout=30,
                       env={"PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "GITHUB_REPOSITORY": UPSTREAM,
                            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"), **env})
        server.shutdown()
    return (tmp_path / "summary").read_text(encoding="utf-8"), [message["content"] for message in received]


@pytest.mark.parametrize(("complete", "status"), [
    ("success", "✅ Canary checks succeeded"),
    ("failure", "❌ Canary checks failed"),
    ("cancelled", "❌ Canary checks failed"),  # complete itself timed out
])
@pytest.mark.parametrize("provisioned", [True, False])
def test_the_discord_status_is_one_line_linking_the_build(tmp_path, complete, status, provisioned):
    summary, posted = _post_discord_status(tmp_path, complete, provisioned=provisioned)
    line = f"{status}: [{CANARY_TAG}](https://github.com/{UPSTREAM}/actions/runs/{RUN_ID})"
    assert summary == f"{line}\n"
    assert posted == ([line] if provisioned else [])


@pytest.mark.parametrize(("runs", "messages"), [
    (((CANARY_TAG, RUN_ID - 1, "failure"),), 0),  # a retry, or a nightly resuming the claim
    (((CANARY_TAG, RUN_ID - 1, "cancelled"),), 1),  # that run posted nothing
    (((CANARY_TAG, RUN_ID + 1, None),), 1),  # a later run queued behind this one
    ((("canary.20261228T065539Z-v1.1.2", RUN_ID - 1, "failure"),), 1),
])
def test_a_canary_gets_one_discord_message_across_all_its_runs(tmp_path, runs, messages):
    assert len(_post_discord_status(tmp_path, "success", runs=runs)[1]) == messages
