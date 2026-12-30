"""Jobs that run installed packages or PR code hold tokens limited to what they use."""
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from tests.ci import _gha_expr as gha

GITHUB = Path(__file__).resolve().parents[2] / ".github"


def load(rel: str) -> dict:
    return YAML(typ="safe").load((GITHUB / rel).read_text(encoding="utf-8"))


def minted_permissions(workflow: str, job: str) -> list[dict]:
    """The permission limits each of *job*'s App tokens is minted with, through the local action."""
    action = load("actions/get-app-token/action.yml")
    mint = next(s for s in action["runs"]["steps"] if s.get("id") == "app-token")
    minted = []
    for step in load(f"workflows/{workflow}")["jobs"][job]["steps"]:
        if step.get("uses") != "./.github/actions/get-app-token":
            continue
        assert set(step["with"]) <= set(action["inputs"]), "the action drops an input it does not declare"
        inputs = {name: spec.get("default", "") for name, spec in action["inputs"].items()}
        inputs.update({k: v for k, v in step["with"].items() if k.startswith("permission-")})
        sent = {k: gha.render(v, {"inputs": inputs}) for k, v in mint["with"].items() if k.startswith("permission-")}
        # create-github-app-token ignores an empty value; with no value at all the token gets
        # every permission of the App.
        minted.append({k.removeprefix("permission-"): v for k, v in sent.items() if v})
    return minted


@pytest.mark.parametrize("workflow, job, expected", [
    ("skills-index.yml", "build-index", [{"contents": "read"}] * 2),
    ("skills-index.yml", "trigger-deploy", [{"actions": "write", "contents": "read"}]),
    ("deploy-site.yml", "deploy-docs", [{"actions": "read", "contents": "read"}]),
    ("skills-index-freshness.yml", "check-freshness", [{"issues": "write"}]),
    ("skills-index-freshness.yml", "check-catalog-cors", [{"issues": "write"}]),
])
def test_app_token_is_limited_to_what_the_job_uses(workflow, job, expected):
    assert minted_permissions(workflow, job) == expected


@pytest.mark.parametrize("workflow, may_write", [
    ("ci.yaml", {}),
    ("skills-index.yml", {"trigger-deploy": {"actions"}}),
    ("deploy-site.yml", {"deploy-docs": {"pages", "id-token"}}),
])
def test_only_the_job_that_writes_has_a_write_permission(workflow, may_write):
    document = load(f"workflows/{workflow}")
    writes = {}
    for name, job in document["jobs"].items():
        granted = job.get("permissions", document["permissions"])
        scopes = {scope for scope, level in granted.items() if level == "write"}
        if scopes:
            writes[name] = scopes
    assert writes == may_write
