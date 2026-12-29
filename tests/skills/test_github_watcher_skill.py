"""The GitHub issues endpoint mixes issues and pull requests."""

import io
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "optional-skills" / "devops" / "watchers" / "scripts"


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--repo", "example/repo", "--scope", "issues"], ["Bug report"]),
        (["--search", "repo:example/repo"], ["New patch", "Bug report"]),
    ],
)
def test_github_watcher_respects_scope_before_deduplication(args, expected, monkeypatch, tmp_path, capsys):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import watch_github

    monkeypatch.setenv("WATCHER_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["watch_github.py", "--name", "test", *args])
    rows = []

    def respond(request, *, timeout):
        payload = {"items": rows} if "--search" in args else rows
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(watch_github.urllib.request, "urlopen", respond)
    assert watch_github.main() == 0
    assert not capsys.readouterr().out

    rows.extend([
        {"id": 1, "title": "New patch", "pull_request": {"url": "https://example.org/pulls/1"}},
        {"id": 2, "title": "Bug report"},
    ])
    assert watch_github.main() == 0
    output = capsys.readouterr().out
    assert [row["title"] for row in rows if row["title"] in output] == expected
    assert watch_github.main() == 0
    assert not capsys.readouterr().out
