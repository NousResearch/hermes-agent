"""Canned GitHub API answers for the preview admission and comment tests.

``Canned`` is a ``github.Fetch`` that answers only the exact ``(method, path with query)`` pairs
it was given and records every call, so a test sees each request the code made and an
unexpected request is reported by the module's autouse check instead of reaching the network.
"""
from __future__ import annotations

import copy
from pathlib import Path

REPOSITORY = "NousResearch/hermes-agent"
PR = 1234
RUN_ID = 5000
LOGIN = "octocat"
HEAD_SHA = "1a2b3c4" + "d" * 33
SHA7 = HEAD_SHA[:7]
SLIM_TAG = f"v0.23.3-pr{PR}-{SHA7}"
DESKTOP_TAG = f"{SLIM_TAG}-desktop"
SLIM_DIGEST = "sha256:" + "a" * 64
DESKTOP_DIGEST = "sha256:" + "b" * 64
RUN_URL = f"https://github.com/{REPOSITORY}/actions/runs/{RUN_ID}"

API = f"/repos/{REPOSITORY}"
LIST_PATH = f"{API}/actions/workflows/docker-preview.yml/runs"
STATUSES = ("in_progress", "queued", "waiting", "pending", "requested")


class Canned:
    """A ``Fetch`` answering from ``routes``: ``(method, path) -> (status, json)``, an exception
    instance (raised) or a callable ``(method, path, body) -> (status, json)``. Every call is
    recorded; a call with no route is also recorded in ``unexpected`` and answers 599."""

    instances: list[Canned] = []

    def __init__(self, routes: dict | None = None):
        self.routes = dict(routes or {})
        self.calls: list[tuple[str, str, dict | None]] = []
        self.unexpected: list[tuple[str, str]] = []
        Canned.instances.append(self)

    def __call__(self, method, path, body):
        self.calls.append((method, path, copy.deepcopy(body)))
        answer = self.routes.get((method, path))
        if answer is None:
            self.unexpected.append((method, path))
            return 599, None
        if isinstance(answer, BaseException):
            raise answer
        if callable(answer):
            return answer(method, path, body)
        return answer[0], copy.deepcopy(answer[1])

    @property
    def paths(self) -> list[str]:
        return [path for _, path in self.calls]


def env_files(tmp_path: Path) -> dict:
    output = tmp_path / "github_output"
    summary = tmp_path / "step_summary"
    output.write_text("", encoding="utf-8")
    summary.write_text("", encoding="utf-8")
    return {"GITHUB_OUTPUT": str(output), "GITHUB_STEP_SUMMARY": str(summary)}


def outputs(env: dict) -> dict:
    """``$GITHUB_OUTPUT`` as a dict (one ``key=value`` per line)."""
    lines = Path(env["GITHUB_OUTPUT"]).read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines if line)


def summary(env: dict) -> str:
    return Path(env["GITHUB_STEP_SUMMARY"]).read_text(encoding="utf-8")


def base_env(tmp_path: Path, **overrides) -> dict:
    env = {
        **env_files(tmp_path),
        "GH_TOKEN": "token-for-tests",
        "PR": str(PR),
        "HEAD_SHA": HEAD_SHA,
        "REQUESTER_LOGIN": LOGIN,
        "GITHUB_RUN_ID": str(RUN_ID),
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_REPOSITORY": REPOSITORY,
    }
    env.update(overrides)
    return {key: value for key, value in env.items() if value is not None}


# ── admission ────────────────────────────────────────────────────────────────


def run(run_id: int, *, status: str = "in_progress", event: str = "issue_comment", title: str | None = None,
        attempt=1, **overrides) -> dict:
    """A workflow run object as the run list and ``GET /actions/runs/{id}`` return it."""
    data = {"id": run_id, "name": "Docker preview image", "status": status, "conclusion": None, "event": event,
            "display_title": f"Docker preview PR #{PR}" if title is None else title, "run_attempt": attempt}
    data.update(overrides)
    return data


def job(name: str, status: str = "completed", conclusion="success") -> dict:
    return {"id": 1, "name": name, "status": status, "conclusion": conclusion}


def admit(pr: int = PR, status: str = "completed", conclusion="success") -> dict:
    return job(f"Admit PR #{pr}", status, conclusion)


def own_jobs() -> list[dict]:
    return [job("auth"), admit(status="in_progress", conclusion=None)]


def list_path(status: str, page: int = 1) -> str:
    return f"{LIST_PATH}?event=issue_comment&status={status}&per_page=100&page={page}"


def jobs_path(run_id: int) -> str:
    return f"{API}/actions/runs/{run_id}/attempts/1/jobs?per_page=100"


def run_path(run_id: int) -> str:
    return f"{API}/actions/runs/{run_id}"


def list_routes(by_status: dict[str, list[dict]]) -> dict:
    """Pages of 100 for each status (missing statuses list nothing). A full last page is
    followed by an empty one, as GitHub answers."""
    routes = {}
    for status in STATUSES:
        items = by_status.get(status, [])
        for page in range(1, len(items) // 100 + 2):
            chunk = items[(page - 1) * 100:page * 100]
            routes[("GET", list_path(status, page))] = (200, {"total_count": len(items), "workflow_runs": chunk})
    return routes


def world(by_status: dict[str, list[dict]] | None = None, jobs: dict[int, list[dict]] | None = None,
          rereads: dict[int, dict] | None = None, extra: dict | None = None) -> Canned:
    """The run list of ``by_status`` (default: only this run, in progress), each run's attempt-1
    jobs (default for this run: its own ``admit`` in progress) and the re-read of each run."""
    if by_status is None:
        by_status = {"in_progress": [run(RUN_ID)]}
    routes = list_routes(by_status)
    all_jobs = {RUN_ID: own_jobs(), **(jobs or {})}
    for run_id, run_jobs in all_jobs.items():
        routes[("GET", jobs_path(run_id))] = (200, {"total_count": len(run_jobs), "jobs": run_jobs})
    for run_id, data in (rereads or {}).items():
        routes[("GET", run_path(run_id))] = (200, data)
    routes.update(extra or {})
    return Canned(routes)


class Clock:
    """``clock`` for ``admission.decide``: ``times`` answers in order, the last one repeating."""

    def __init__(self, *times: float):
        self.times = list(times or (1000.0,))
        self.reads = 0

    def __call__(self) -> float:
        value = self.times[min(self.reads, len(self.times) - 1)]
        self.reads += 1
        return value
