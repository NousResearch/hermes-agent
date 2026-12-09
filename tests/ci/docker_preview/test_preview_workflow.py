"""The ``/preview`` workflow: who can start it, what each job may hold, and the order of trust.

The real ``docker-preview.yml`` is parsed and its ``if:``, ``concurrency``, ``name`` and
``run-name`` strings are evaluated with the repository's Actions-expression evaluator. A job's
``if:`` without a status function is evaluated as ``success() && (<if>)``, which is what GitHub
does, so a condition that leans on the implicit ``success()`` is tested as GitHub runs it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from ruamel.yaml import YAML

from tests.ci import _gha_expr as gha

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW_PATH = ROOT / ".github/workflows/docker-preview.yml"
REPOSITORY = "NousResearch/hermes-agent"
PR = 1234
HEAD_SHA = "1a2b3c4" + "deadbeef" * 4 + "d"
RESULTS = ("success", "failure", "cancelled", "skipped")


def workflow() -> dict:
    return YAML(typ="safe").load(WORKFLOW_PATH.read_text(encoding="utf-8")) or {}


def jobs() -> dict:
    return workflow().get("jobs") or {}


def job(name: str) -> dict:
    return jobs().get(name) or {}


def needs_of(spec: Mapping[str, Any]) -> list[str]:
    declared = spec.get("needs") or []
    return [declared] if isinstance(declared, str) else list(declared)


def github(**overrides: Any) -> dict:
    """The ``github`` context of an ``issue_comment`` run on PR #1234 of the upstream repository."""
    base = {
        "event_name": "issue_comment", "repository": REPOSITORY, "run_id": 77, "run_attempt": "1",
        "workflow_sha": "f" * 40, "token": "***",
        "event": {"action": "created", "comment": {"body": "/preview", "user": {"login": "octocat"}},
                  "issue": {"number": PR, "pull_request": {"url": "https://api.github.com/x"}},
                  "repository": {"full_name": REPOSITORY}},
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
