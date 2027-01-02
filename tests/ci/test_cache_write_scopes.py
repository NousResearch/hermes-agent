"""Which runs may write the caches that main's CI and every release restore.

A pull request runs in its own cache scope and only restores main's entries; every
non-PR event on main (push, the dispatched Stable Release and its CI call) restores
and saves the same entries. These contracts keep PR-controlled and out-of-history
code from saving into a scope it does not belong to, and keep PR image builds on
the layer disk main writes.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from tests.ci import _gha_expr as gha

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "0123456789abcdef0123456789abcdef01234567"
MAIN_TIP = "fedcba9876543210fedcba9876543210fedcba98"
EVENTS = ("pull_request", "push", "workflow_dispatch")


def load(rel: str) -> dict:
    return YAML(typ="base").load((ROOT / rel).read_text(encoding="utf-8"))


def step(steps: list[dict], name: str) -> dict:
    return next(s for s in steps if s.get("name") == name)


# --- canary-e2e.yml: a dispatched commit must be in the dispatched ref's history ---

def _history_step() -> dict:
    return step(load(".github/workflows/canary-e2e.yml")["jobs"]["resolve"]["steps"],
                "Require the commit to be in the dispatched ref's history")


def _run_history_check(tmp_path: Path, status: str | None) -> subprocess.CompletedProcess:
    gh = tmp_path / "gh"
    # A missing commit makes the compare API fail; the step must fail closed.
    gh.write_text("#!/bin/sh\n" + ('exit 1\n' if status is None else
                  f'echo "$@" > "{tmp_path}/argv"\necho {status}\n'), encoding="utf-8")
    gh.chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "REPOSITORY": "NousResearch/hermes-agent",
           "COMMIT": COMMIT, "HEAD_SHA": MAIN_TIP, "REF_NAME": "main", "GH_TOKEN": "x"}
    return subprocess.run(["bash", "-eo", "pipefail", "-c", _history_step()["run"]], cwd=tmp_path,
                          env=env, capture_output=True, text=True, check=False)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("status", "allowed"), [
    ("ahead", True), ("identical", True), ("behind", False), ("diverged", False), (None, False),
])
def test_canary_e2e_runs_only_commits_in_the_dispatched_refs_history(tmp_path, status, allowed):
    result = _run_history_check(tmp_path, status)
    assert (result.returncode == 0) is allowed, result.stdout + result.stderr
    if status is not None:
        assert (tmp_path / "argv").read_text().split()[:2] == [
            "api", f"repos/NousResearch/hermes-agent/compare/{COMMIT}...{MAIN_TIP}"]
    if not allowed and status is not None:
        assert "--ref <branch>" in result.stdout


def test_canary_e2e_checks_history_before_any_call_and_only_for_a_pinned_commit():
    workflow = load(".github/workflows/canary-e2e.yml")
    resolve = workflow["jobs"]["resolve"]["steps"]
    assert resolve.index(_history_step()) > next(i for i, s in enumerate(resolve) if s.get("id") == "commit")
    for name, job in workflow["jobs"].items():
        if "uses" in job:
            assert job["needs"] == "resolve", name
    ctx = {"github": {"sha": MAIN_TIP}, "steps": {"commit": {"outputs": {"commit": MAIN_TIP}}}}
    assert not gha.condition(_history_step()["if"], ctx)
    ctx["steps"]["commit"]["outputs"]["commit"] = COMMIT
    assert gha.condition(_history_step()["if"], ctx)


# --- js-tests.yml: the installed tree is saved by main-scope runs, before any check ---

def test_node_modules_tree_is_saved_outside_prs_from_the_install_not_the_checks():
    steps = load(".github/workflows/js-tests.yml")["jobs"]["check"]["steps"]
    names = [s.get("name") for s in steps]
    restore, save = step(steps, "Restore node_modules"), step(steps, "Save node_modules")
    assert restore["uses"].startswith("actions/cache/restore@")
    assert save["with"]["path"] == restore["with"]["path"]
    assert save["with"]["key"] == "${{ steps.node-modules-cache.outputs.cache-primary-key }}"
    # After the Electron dist is prepared inside the tree, before checks write vitest history.
    assert (names.index("Prepare locked Electron runtime before parallel checks")
            < names.index("Save node_modules") < names.index("Run all workspace checks"))
    for event in EVENTS:
        # A complete miss leaves cache-hit unset; only an exact hit sets 'true'.
        for outputs, miss in (({}, True), ({"cache-hit": ""}, True), ({"cache-hit": "true"}, False)):
            ctx = {"github": {"event_name": event}, "steps": {"node-modules-cache": {"outputs": outputs}}}
            assert gha.condition(save["if"], ctx) is (event != "pull_request" and miss), (event, outputs)


# --- setup-windows-build-deps: follows setup-pm's save-python-cache ---

def _windows_save_runs(event: str, outputs: dict, save_python: str | None = None) -> bool:
    setup_pm = load(".github/actions/setup-pm/action.yml")
    nested = step(setup_pm["runs"]["steps"], "Set up native ARM64 build dependencies")
    action = load(".github/actions/setup-windows-build-deps/action.yml")
    ctx = {"github": {"event_name": event}}
    if save_python is None:  # the caller left setup-pm's event-aware default
        save_python = gha.render(setup_pm["inputs"]["save-python-cache"]["default"], ctx)
    save_cache = gha.render(nested["with"]["save-cache"], {**ctx, "inputs": {"save-python-cache": save_python}})
    restore = next(s for s in action["runs"]["steps"] if s.get("id") == "openssl")
    assert restore["uses"].startswith("actions/cache/restore@")
    save = step(action["runs"]["steps"], "Save ARM64 OpenSSL development files")
    assert save["with"]["path"] == restore["with"]["path"]
    return gha.condition(save["if"], {"inputs": {"save-cache": save_cache}, "steps": {"openssl": {"outputs": outputs}}})


@pytest.mark.parametrize("event", EVENTS)
def test_windows_openssl_cache_saves_only_when_setup_pm_saves_python(event):
    assert _windows_save_runs(event, {}) is (event != "pull_request")
    assert _windows_save_runs(event, {"cache-hit": "true"}) is False
    assert _windows_save_runs(event, {}, save_python="false") is False


# --- image builds: PRs build on the layer disk main writes ---

@pytest.mark.parametrize(("rel", "steps", "events"), [
    (".github/workflows/docker.yml", ("Set up Docker Buildx", "Set up Docker Buildx (retry)"), EVENTS),
    (".github/workflows/sandbox-image.yml", ("Set up Docker Buildx",),
     ("pull_request", "workflow_run", "schedule", "workflow_dispatch")),
])
def test_image_builds_share_one_layer_disk_per_image_across_events(rel, steps, events):
    job = load(rel)["jobs"]["build"]
    matrix = job["strategy"]["matrix"]
    # docker.yml crosses variant x arch (its include only adds runners); sandbox lists arches.
    combos = ([{"variant": v, "arch": a} for v in matrix["variant"] for a in matrix["arch"]]
              if "variant" in matrix else matrix["include"])
    disks = {}
    for combo in combos:
        keys = {gha.render(step(job["steps"], name)["with"]["cache-key"],
                           {"github": {"event_name": event}, "matrix": combo})
                for name in steps for event in events}
        # One nonempty disk for every event and attempt of this image ...
        assert len(keys) == 1 and "" not in keys, (rel, combo, keys)
        disks[tuple(sorted(combo.items()))] = keys.pop()
    # ... and a separate disk for every image.
    assert len(set(disks.values())) == len(disks), (rel, disks)


# --- docker.yml: cached apt layers expire weekly ---

def _image_build_args(tmp_path: Path, day: str) -> dict[tuple[str, str], str]:
    """APT_REFRESH as each image build receives it when docker.yml starts on ``day``."""
    date = tmp_path / "date"
    date.write_text(f'#!/bin/sh\nexec /usr/bin/date -d {day} "$@"\n', encoding="utf-8")
    date.chmod(0o755)
    output = tmp_path / f"output-{day}"
    jobs = load(".github/workflows/docker.yml")["jobs"]
    resolve = next(s for s in jobs["mode"]["steps"] if s.get("id") == "resolve")
    subprocess.run(["bash", "-eo", "pipefail", "-c", resolve["run"]], check=True,
                   env={"PATH": f"{tmp_path}:/usr/bin:/bin", "PHASE": "", "GITHUB_OUTPUT": str(output)})
    resolved = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
    ctx = {"steps": {"resolve": {"outputs": resolved}, "gate": {"outputs": {}}}}
    mode = {name: gha.render(value, ctx) for name, value in jobs["mode"]["outputs"].items()}
    refresh = {}
    for job in ("build", "publish"):
        build = next(s for s in jobs[job]["steps"] if "build-push-action@" in s.get("uses", ""))
        for variant in jobs[job]["strategy"]["matrix"]["variant"]:
            text = gha.render(build["with"]["build-args"],
                              {"matrix": {"variant": variant}, "needs": {"mode": {"outputs": mode}}})
            refresh[job, variant] = dict(line.split("=", 1) for line in text.split())["APT_REFRESH"]
    return refresh


@pytest.mark.platforms("linux")
def test_image_builds_reuse_apt_layers_within_a_week_only(tmp_path):
    last_sunday, monday, sunday = (_image_build_args(tmp_path, day)
                                   for day in ("2026-12-27", "2026-12-28", "2027-01-03"))
    assert len(set(monday.values())) == 1 and "" not in monday.values()
    assert sunday == monday  # one ISO week, across the new year
    assert set(last_sunday.values()).isdisjoint(monday.values())
