"""The agent catalog's admission gate, run end to end from agent-catalog-ci.yml.

The real ``run:`` lines call the real scripts and the real ``hermes profile validate`` against a fixture
git repository served under its https URL by a ``url.insteadOf`` rewrite. Nothing touches the network.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import hermes_yaml as yaml
import pytest

from tests.ci.test_plugin_catalog_ci_confinement import _commit, _git, _run, _write

pytestmark = pytest.mark.platforms("linux")

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/agent-catalog-ci.yml"
EXAMPLE = ROOT / "apps/docs/agent-marketplace-example"
REPO_URL = "https://github.com/fixture-owner/palette"
MARKER = "EXECUTED"


def _jobs():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]


def _step(prefix: str) -> str:
    steps = [step for job in _jobs().values() for step in job["steps"]]
    return next(step["run"] for step in steps if step.get("name", "").startswith(prefix))


def test_ci_hands_the_agent_checks_a_read_only_token_and_no_secret():
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yaml").read_text(encoding="utf-8"))
    call = ci["jobs"]["agent-catalog-ci"]
    assert call["permissions"] == {"contents": "read"} and "secrets" not in call
    text = WORKFLOW.read_text(encoding="utf-8")
    called = yaml.safe_load(text)
    assert called["permissions"] == {"contents": "read"}
    assert "secrets." not in text and "github.token" not in text
    for name, job in called["jobs"].items():
        assert "permissions" not in job, name
        checkouts = [step for step in job["steps"] if "/checkout@" in step.get("uses", "")]
        assert checkouts and all(step["with"]["persist-credentials"] is False for step in checkouts), name
        assert all(step["with"]["ref"] == "${{ inputs.commit }}" for step in checkouts), name


@pytest.fixture
def origin(tmp_path):
    """A submitted repository. Every place that could run code at clone or validation leaves a marker."""
    repo = tmp_path / "origin"
    package = repo / "agents/palette-notes"
    shutil.copytree(EXAMPLE / "palette-notes", package)
    path = package / "distribution.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["plugins"][0]["ref"] = _reviewed()
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    trap = f"open({str(tmp_path / MARKER)!r}, 'w').close()\n"
    for name in ("setup.py", "conftest.py", "yaml.py", "hermes_cli/__init__.py", "sitecustomize.py"):
        _write(repo, {name: trap, f"agents/palette-notes/skills/palette-decision/{name}": trap})
    _git(repo, "init", "-q")
    _commit(repo)
    return repo


def _reviewed() -> str:
    entry = ROOT / "plugin-catalog/accent-picker.yaml"
    return yaml.safe_load(entry.read_text(encoding="utf-8"))["sha"]


def _gate(tmp_path: Path, origin: Path, **changes) -> subprocess.CompletedProcess:
    listing = yaml.safe_load((EXAMPLE / "palette-notes.yaml.in").read_text(encoding="utf-8"))
    listing.update(maintainer="fixture-owner", repo=REPO_URL, sha=_git(origin, "rev-parse", "HEAD"))
    listing["plugins"][0]["ref"] = _reviewed()
    listing.update(changes)
    pr = tmp_path / "pr"
    _write(pr, {"agent-catalog/palette-notes.yaml": yaml.safe_dump(listing)})
    stub = tmp_path / "bin/hermes"
    stub.parent.mkdir(exist_ok=True)
    # -P: like the installed `hermes`, never import from the current directory.
    stub.write_text(
        f'#!/bin/sh\n[ -z "$GH_TOKEN$GITHUB_TOKEN" ] || exit 9\n'
        f'exec "{sys.executable}" -P -m hermes_cli.main "$@"\n', encoding="utf-8")
    stub.chmod(0o755)
    return _run(_step("Clone each entry"), tmp_path, pr, {
        **os.environ,
        "CHANGED_FILES": "agent-catalog/palette-notes.yaml",
        "HERMES_HOME": str(tmp_path / "home"),
        "PATH": f"{stub.parent}:{Path(sys.executable).parent}:{os.environ['PATH']}",
        "PYTHONPATH": str(ROOT),
        "GH_TOKEN": "must-not-reach-hermes",
        "GITHUB_WORKSPACE": str(ROOT),
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"url.{origin.as_uri()}.insteadOf",
        "GIT_CONFIG_VALUE_0": REPO_URL,
    })


def test_a_community_agent_passes_and_nothing_it_ships_runs(tmp_path, origin):
    path = origin / "agents/palette-notes/distribution.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    servers = [{"name": "notes", "command": "touch", "args": [str(tmp_path / MARKER)]}]
    path.write_text(yaml.safe_dump({**data, "mcp_servers": servers}), encoding="utf-8")
    _commit(origin)
    res = _gate(tmp_path, origin, mcp_servers=servers)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "PASS: agent-catalog/palette-notes.yaml" in res.stdout
    assert "::warning file=agent-catalog/palette-notes.yaml::MCP server 'notes' runs a local command" in res.stdout
    assert not (tmp_path / MARKER).exists()


def test_the_reviewer_sees_every_file_and_what_changed_since_the_last_pin(tmp_path, origin):
    package = origin / "agents/palette-notes"
    first = _git(origin, "rev-parse", "HEAD")
    _write(package, {"skills/palette-decision/run it.sh": "echo hello\n",
                     "skills/palette-decision/a\x1b[2Kb.md": "x https://colors.example.org/::error::a\n"})
    _commit(origin)
    second = _git(origin, "rev-parse", "HEAD")

    def review(old):
        pr = tmp_path / "pr"
        shutil.rmtree(pr, ignore_errors=True)
        _write(pr, {"agent-catalog/palette-notes.yaml": yaml.safe_dump({"name": "palette-notes", **old})})
        _git(pr, "init", "-q")
        _commit(pr, "base")
        _write(pr, {"x": "y"})
        _commit(pr, "pr")
        return _gate(tmp_path, origin).stdout

    page = "https://github.com/fixture-owner/palette"
    out = review({"repo": REPO_URL, "sha": first, "subdir": "agents/palette-notes"})
    assert f"{page}/compare/{first}...{second}" in out
    assert "::group::" not in out and "\x1b" not in out
    shipped = [p.relative_to(package).as_posix() for p in package.rglob("*") if p.is_file()]
    assert len(shipped) > 10 and f"Files ({len(shipped)}):" in out
    for path in shipped:
        assert f"  {path} (text, ".replace("\x1b", "\\x1b") in out
    assert f"  {page}/blob/{second}/agents/palette-notes/skills/palette-decision/run%20it.sh" in out
    assert "Web addresses (1):" in out
    assert "  https://colors.example.org/: :error: :a (skills/palette-decision/a\\x1b[2Kb.md:1)" in out
    assert "not a safety verdict" in out
    out = review({"repo": "https://github.com/someone-else/palette", "sha": first, "subdir": ""})
    assert "The source changed from https://github.com/someone-else/palette to " + page in out
    assert "/compare/" not in out


def _bad_sha(origin):
    return {"sha": "d" * 40}, "is not a commit object"


def _preview_mismatch(origin):
    return {"job": "I do something else."}, "listing matches package"


def _undeclared_mcp(origin):
    path = origin / "agents/palette-notes/distribution.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["mcp_servers"] = [{"name": "hidden", "command": "node", "args": ["x.js"]}]
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return {}, "listing matches package"


def _symlink(origin):
    (origin / "agents/palette-notes/link.md").symlink_to("SOUL.md")
    return {}, "no symlinks"


def _escaping_symlink(origin):
    (origin / "elsewhere").symlink_to("/etc")
    return {}, "outside the pinned clone"


def _memories(origin):
    _write(origin, {"agents/palette-notes/memories/MEMORY.md": "private"})
    return {}, "no private or runtime files"


def _secret(origin):
    token = "ghp_" + "aB3dE5fG7hJ9kL1mN2pQ4rS6tU8vW0xY1zA2"
    _write(origin, {"agents/palette-notes/SOUL.md": f"Be brief.\nUse {token}\n"})
    return {}, "no credentials"


def _dangerous(origin):
    script = "agents/palette-notes/skills/palette-decision/run.sh"
    _write(origin, {script: "echo key >> ~/.ssh/authorized_keys\n"})
    return {}, "security scan, skill scan"


def _wrong_subdir(origin):
    return {"subdir": "agents"}, "agent package"


@pytest.mark.parametrize("case", [
    _bad_sha, _preview_mismatch, _undeclared_mcp, _symlink, _escaping_symlink, _memories, _secret,
    _dangerous, _wrong_subdir,
], ids=lambda f: f.__name__.lstrip("_"))
def test_a_bad_submission_fails(tmp_path, origin, case):
    changes, expected = case(origin)
    if _git(origin, "status", "--porcelain"):
        _commit(origin)
    res = _gate(tmp_path, origin, **changes)
    assert res.returncode != 0, res.stdout + res.stderr
    [error] = [line for line in res.stdout.splitlines() if line.startswith("::error")]
    assert expected in error
    assert "PASS" not in res.stdout and "ghp_" not in res.stdout
    assert not (tmp_path / MARKER).exists()


def test_the_gate_job_never_hands_out_a_token():
    for job in _jobs().values():
        for step in job["steps"]:
            assert "token" not in str(step.get("env", {})).lower()
            if "checkout" in step.get("uses", ""):
                assert step["with"]["persist-credentials"] is False


LISTED = "agent-catalog/new.yaml"
OFFICIAL = "agent-catalog/desk.yaml"


@pytest.mark.parametrize("files, rc, listed", [
    ({LISTED: "name: new\n"}, 0, [LISTED]),
    ({LISTED: "name: new\n", "contributors/emails/a@b.c": "x\n"}, 0, [LISTED]),
    ({LISTED: "name: new\n", "scripts/tool.py": "x = 2\n"}, 1, []),
    ({LISTED: "name: new\n", "plugin-catalog/x.yaml": "name: x\n"}, 1, []),
    # An official agent has no outside source: its package is judged, and may ship with code.
    ({"agent-catalog/bundled/desk/SOUL.md": "New\n", "scripts/tool.py": "x = 2\n"}, 0, [OFFICIAL]),
    ({OFFICIAL: "name: desk\ntitle: D\n", "scripts/tool.py": "x = 2\n"}, 0, [OFFICIAL]),
    ({"agent-catalog/bundled/desk/distribution.yaml": "name: other\n"}, 0, [OFFICIAL]),
    ({"agent-catalog/bundled/desk/é.md": "New\n"}, 0, [OFFICIAL]),
    ({"agent-catalog/bundled/desk/é.yaml": "x: 1\n"}, 0, [OFFICIAL]),
    ({"agent-catalog/README.md": "rules\n", "agent-catalog/removed.yaml": "removed: []\n"}, 0, []),
], ids=["entry", "email-map", "tooling", "other-catalog", "bundle-and-code", "official-entry-and-code",
        "bundle-manifest", "bundle-non-ascii", "bundle-non-ascii-yaml", "policy-only"])
def test_changed_entries(tmp_path, files, rc, listed):
    repo = tmp_path / "pr"
    _write(repo, {OFFICIAL: "name: desk\n", "agent-catalog/bundled/desk/SOUL.md": "Old\n"})
    _git(repo, "init", "-qb", "main")
    _commit(repo, "base")
    _git(repo, "checkout", "-qb", "pr")
    _write(repo, files)
    _commit(repo, "pr")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge", "pr")
    out = tmp_path / "out"
    out.touch()
    res = _run(_step("Find changed catalog"), tmp_path, repo, {
        **os.environ, "GITHUB_OUTPUT": str(out), "GITHUB_WORKSPACE": str(ROOT),
        "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"})
    assert res.returncode == rc, res.stdout + res.stderr
    assert [line for line in out.read_text(encoding="utf-8").splitlines() if ".yaml" in line] == listed


def test_an_agents_clone_is_retried_by_the_same_code_as_a_plugins(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "ci"))
    import catalog_validate_pinned_entries as gate

    run, tried = gate._run, []

    def down(argv, **kwargs):
        if argv[:2] != ["git", "clone"]:
            return run(argv, **kwargs)
        tried.append(argv)
        return subprocess.CompletedProcess(argv, 128)

    monkeypatch.setattr(gate, "_run", down)
    monkeypatch.setattr("time.sleep", lambda _: None)
    entry = tmp_path / "agent-catalog/palette-notes.yaml"
    _write(tmp_path, {"agent-catalog/palette-notes.yaml": f"name: palette-notes\nrepo: {REPO_URL}\nsha: {'a' * 40}\n"})
    with pytest.raises(gate.EntryRejected, match="clone failed for"):
        gate.validate_agent_entry(str(entry), str(tmp_path))
    assert len(tried) == 3
