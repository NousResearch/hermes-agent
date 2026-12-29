"""Replay the Greptile cap step: the label it adds must be the one Greptile is told to skip."""

import json
import subprocess
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from tests.ci import _gha_expr as gha

REPO = Path(__file__).resolve().parents[2]
JOB = YAML(typ="safe").load(
    (REPO / ".github/workflows/greptile-review-cap.yml").read_text(encoding="utf-8")
)["jobs"]["cap"]
SKIP_LABELS = json.loads((REPO / ".greptile/config.json").read_text(encoding="utf-8"))["disabledLabels"]


def _footer(count):
    return f"Summary quoting <sub>Reviews (99)\n\n<sub>Reviews ({count}) · Last reviewed commit</sub>"


@pytest.mark.platforms("linux")
@pytest.mark.parametrize(
    "old, body, capped",
    [
        ("", _footer(1), False),
        (_footer(1), _footer(2), True),
        ("", _footer(12), True),  # a PR already past the cap when this shipped
        (_footer(2), _footer(2), False),  # an edit without a new review: a removed label stays off
        ("", "<sub>Reviews (", False),
    ],
)
def test_second_review_adds_the_label_greptile_skips(tmp_path, old, body, capped):
    step = JOB["steps"][0]
    stub = 'gh() { printf "%s\\n" "$@" > call; }\n'
    subprocess.run(
        ["bash", "-eo", "pipefail", "-c", stub + step["run"]],
        cwd=tmp_path,
        check=True,
        env={
            "PATH": "/usr/bin:/bin",
            "OLD_BODY": old,
            "BODY": body,
            "LABELS_URL": "labels",
            "MAX_REVIEWS": step["env"]["MAX_REVIEWS"],
        },
    )
    call = tmp_path / "call"
    added = [a.removeprefix("labels[]=") for a in call.read_text().splitlines() if a.startswith("labels[]=")] if call.exists() else []
    assert added == (SKIP_LABELS if capped else [])


@pytest.mark.parametrize(
    "login, is_pr, labels, runs",
    [
        ("greptile-apps[bot]", True, [], True),
        ("someone", True, [], False),
        ("greptile-apps[bot]", False, [], False),
        ("greptile-apps[bot]", True, SKIP_LABELS, False),
    ],
)
def test_only_an_unlabelled_pr_reviewed_by_greptile_starts_a_runner(login, is_pr, labels, runs):
    issue = {"labels": [{"name": n} for n in labels], **({"pull_request": {"url": "x"}} if is_pr else {})}
    event = {"issue": issue, "comment": {"body": _footer(2), "user": {"login": login}}}
    assert gha.condition(JOB["if"], {"github": {"event": event}}) is runs
