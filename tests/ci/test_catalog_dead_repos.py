"""scripts/ci/catalog_dead_repos.py: which catalog entries get delisted, from canned GitHub answers."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ci"))

import catalog_dead_repos as dead_repos

# repo name -> what GitHub knows: GraphQL node (None = NOT_FOUND) and REST status of /repos/o/<name>
GITHUB = {
    "live": ({"object": {"oid": "x"}}, 200),
    "gone": (None, 404),
    "force-pushed": ({"object": None}, 200),
    "old-name": (None, 200),  # renamed: GraphQL misses it, REST follows the redirect, pin is there
}


def _catalog(tmp_path: Path) -> Path:
    for name in GITHUB:
        (tmp_path / f"{name}.yaml").write_text(
            f'name: {name}\nrepo: https://github.com/o/{name}\nsha: "{"a" * 40}"\n', encoding="utf-8")
    (tmp_path / "removed.yaml").write_text("removed: []\n", encoding="utf-8")
    return tmp_path


def _fetch(extra_errors: list[dict] | None = None):
    def fetch(method, url, body):
        if url.endswith("/graphql"):
            aliases = dict(re.findall(r'(r\d+): repository\(owner: "o", name: "([^"]+)"\)', body["query"]))
            data = {alias: GITHUB[name][0] for alias, name in aliases.items()}
            errors = [{"type": "NOT_FOUND"} for node in data.values() if node is None]
            return 200, {"data": data, "errors": errors + (extra_errors or [])}
        name = url.split("/repos/o/")[1].split("/")[0]
        return GITHUB[name][1], {}
    return fetch


def test_only_deleted_repos_and_vanished_pins_are_delisted(tmp_path):
    dead = dead_repos.find_dead(dead_repos.load_entries(_catalog(tmp_path)), _fetch())
    assert {(d.entry.path.stem, d.reason) for d in dead} == {
        ("gone", dead_repos.REPO_GONE), ("force-pushed", dead_repos.PIN_GONE)}


def test_an_unclear_lookup_delists_nothing(tmp_path):
    with pytest.raises(dead_repos.LookupFailed):
        dead_repos.find_dead(dead_repos.load_entries(_catalog(tmp_path)), _fetch([{"type": "RATE_LIMITED"}]))


@pytest.mark.parametrize(("host", "error", "gone"), [
    ("gitlab.com", "fatal: Authentication failed for 'https://gitlab.com/o/p.git/'", True),
    ("gitlab.com.example.org", "fatal: Authentication failed for 'https://gitlab.com.example.org/o/p'", False),
    ("gitlab.com", "fatal: The requested URL returned error: 503", False),
    ("codeberg.org", "remote: repository not found", True),
])
def test_anonymous_remote_failures(monkeypatch, tmp_path, host, error, gone):
    entry = dead_repos.Entry(tmp_path / "p.yaml", f"https://{host}/o/p", "a" * 40)
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: subprocess.CompletedProcess(args, 128, stderr=error))
    if gone:
        assert dead_repos.check_other_host(entry) == dead_repos.Dead(entry, dead_repos.REPO_GONE)
    else:
        with pytest.raises(dead_repos.LookupFailed):
            dead_repos.check_other_host(entry)


def test_agents_are_delisted_and_bundled_ones_are_never_looked_up(tmp_path, monkeypatch, capsys):
    plugins, agents = tmp_path / "plugin-catalog", tmp_path / "agent-catalog"
    for folder in (plugins, agents):
        folder.mkdir()
        _catalog(folder)
    for name, tier in (("desk", "official"), ("paper", "community")):
        (agents / f"{name}.yaml").write_text(f"name: {name}\ntier: {tier}\nbundled: true\n", encoding="utf-8")
    monkeypatch.setenv("GH_TOKEN", "x")
    monkeypatch.setattr(dead_repos, "github_fetch", lambda token: _fetch())
    report = tmp_path / "body.md"
    argv = ["--catalog", str(plugins), "--catalog", str(agents), "--delete", "--report", str(report)]
    assert dead_repos.main(argv) == 0
    for folder in (plugins, agents):
        left = {path.stem for path in folder.glob("*.yaml")}
        assert left == {"live", "old-name", "removed"} | ({"desk", "paper"} if folder == agents else set())
    text = report.read_text(encoding="utf-8")
    assert "`agent-catalog/gone`" in text and "`plugin-catalog/gone`" in text
