"""Replay the weekly PR step without pushing or contacting GitHub."""

import subprocess
from pathlib import Path

import pytest
from ruamel.yaml import YAML

WORKFLOW = (
    Path(__file__).resolve().parents[2] / ".github/workflows/catalog-dead-repos.yml"
)


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("has_deletions", [False, True])
@pytest.mark.parametrize(
    "open_pr", ["", "42", None]
)  # None: App unavailable with an open PR
def test_only_current_deletions_have_a_fresh_app_pr(tmp_path, has_deletions, open_pr):
    steps = YAML(typ="safe").load(WORKFLOW.read_text(encoding="utf-8"))["jobs"][
        "delist"
    ]["steps"]
    step = next(s for s in steps if "BOT_BRANCH" in s.get("env", {}))
    stubs = r"""
    git() {
      case "$1" in
        diff) return "$DIFF" ;;
        push) echo push >> events ;;
      esac
    }
    gh() {
      if [[ "$1" == api && "$*" == *"head=NousResearch:bot/catalog-dead-repos"* ]]; then
        echo "$OPEN_PR"
        return
      fi
      case "$1 $2" in
        'pr list') echo "$OPEN_PR" ;;
        'pr close') echo "close $3" >> events ;;
        'pr create') echo create >> events ;;
        'pr edit') echo edit >> events ;;
        *) exit 2 ;;
      esac
    }
    """
    result = subprocess.run(
        ["bash", "-ec", stubs + step["run"]],
        cwd=tmp_path,
        check=False,
        env={
            "GITHUB_REPOSITORY_OWNER": "NousResearch",
            "APP_CLIENT_ID": "" if open_pr is None else "configured",
            "DIFF": str(int(has_deletions)),
            "OPEN_PR": "42" if open_pr is None else open_pr,
            "RUNNER_TEMP": ".",
            "BOT_BRANCH": step["env"]["BOT_BRANCH"],
        },
    )
    events = tmp_path / "events"
    actual = events.read_text(encoding="utf-8").splitlines() if events.exists() else []
    if open_pr is None:
        assert result.returncode != 0 and not actual
        return
    result.check_returncode()
    expected = ["close 42"] if open_pr else []
    if has_deletions:
        expected += ["push", "create"]
    assert actual == expected
