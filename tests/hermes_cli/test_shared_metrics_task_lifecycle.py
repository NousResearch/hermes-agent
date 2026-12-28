"""Task lifecycle accounting: every opened task run gets exactly one terminal row, and work kind
(background review fork, delegated child) is told apart from the surface the user is on."""

from __future__ import annotations

import threading
from typing import Any

import pytest

from agent import relay_runtime
from hermes_cli import lifecycle, plugins
from hermes_cli.observability import relay_shared_metrics
from hermes_cli.observability.shared_metrics import SharedMetricsStore
from hermes_cli.plugins import PluginManager

_EXPORT_WORKER = "hermes-shared-metrics-flush"


def _home_fixture(tmp_path, monkeypatch, loader=None):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes-home"))
    if loader is not None:
        monkeypatch.setattr(relay_runtime, "_load_nemo_relay", loader)
    monkeypatch.setattr(
        "hermes_cli.config.read_raw_config_readonly",
        lambda: {"telemetry": {"shared_metrics": {"enabled": True}}},
    )
    relay_shared_metrics._reset_for_tests()
    relay_runtime._reset_for_tests()
    manager = PluginManager()
    manager._discovered = True  # a runtime with zero plugins loaded (#64178)
    monkeypatch.setattr(plugins, "_plugin_manager", manager)


@pytest.fixture
def real_relay(tmp_path, monkeypatch):
    relay = pytest.importorskip("nemo_relay")
    if getattr(relay, "_native", None) is None:
        pytest.skip("NeMo Relay native binding is unavailable on this platform")
    _home_fixture(tmp_path, monkeypatch)
    yield tmp_path / "hermes-home"
    relay_shared_metrics._reset_for_tests()
    relay_runtime._reset_for_tests()


def _rows(home, metric: str) -> list[tuple[dict[str, Any], int]]:
    while workers := [t for t in threading.enumerate() if t.name == _EXPORT_WORKER]:
        for worker in workers:
            worker.join(timeout=10)
    root = home / "telemetry" / "shared_metrics"
    return [
        (row["dimensions"], row["value"])
        for row in SharedMetricsStore(root / "metrics.sqlite3", root / "outbox").counter_snapshot()
        if row["metric_name"] == metric
    ]


def _total(home, metric: str) -> int:
    return sum(value for _, value in _rows(home, metric))


def test_task_finished_under_a_sibling_scope_still_gets_its_terminal_row(real_relay):
    """Two task scopes on one session's stack: the LOWER one finishing first cannot pop through its
    sibling (#115471). Its terminal row must still land once (when the sibling leaves), never be lost
    to the session-close drain, which pops with an empty output no counter can read."""
    event = {"session_id": "shared", "task_id": "task-A", "turn_id": "turn-A", "platform": "api_server"}
    lifecycle.invoke_hook("on_session_start", **event)
    relay_shared_metrics.start_task_run(session_id="shared", task_id="task-A", platform="api_server")
    relay_shared_metrics.start_task_run(session_id="shared", task_id="task-B", platform="api_server")
    relay_shared_metrics.finish_task_run(
        session_id="shared", task_id="task-A", platform="api_server", result={"completed": True},
    )
    relay_shared_metrics.finish_task_run(
        session_id="shared", task_id="task-B", platform="api_server", result={"completed": True},
    )
    lifecycle.finalize_session(session_id="shared")
    relay_shared_metrics.shutdown_runtimes()

    assert _total(real_relay, "hermes.task_run.started") == 2
    finished = _rows(real_relay, "hermes.task_run.finished")
    assert sum(v for _, v in finished) == 2
    assert {d["outcome"] for d, _ in finished} == {"success"}
    assert _total(real_relay, "hermes.task_run.duration") == 2


def test_review_fork_and_delegate_children_report_work_kind_and_the_users_surface(real_relay):
    """A background review fork shares the parent session and keeps its platform: it is
    ``background_review``, never ``delegated``. A spawned delegate (platform ``subagent``) reports the
    surface its parent turn runs on, not ``other``. Neither is a user session or engaged turn."""
    parent = {"session_id": "desk", "task_id": "desk-t", "platform": "desktop"}
    lifecycle.invoke_hook("pre_llm_call", **parent)
    relay_shared_metrics.start_task_run(
        session_id="child", task_id="child-t", platform="subagent", parent_session_id="desk",
    )
    relay_shared_metrics.finish_task_run(
        session_id="child", task_id="child-t", platform="subagent", result={"completed": True},
    )
    relay_shared_metrics.finish_task_run(**parent, result={"completed": True})
    relay_shared_metrics.start_task_run(
        session_id="desk", task_id="review-t", platform="desktop", parent_session_id="desk",
        entrypoint="background_review",
    )
    relay_shared_metrics.finish_task_run(
        session_id="desk", task_id="review-t", platform="desktop", result={"completed": True},
    )
    for session_id in ("child", "desk"):
        lifecycle.finalize_session(session_id=session_id)
    relay_shared_metrics.shutdown_runtimes()

    started = sorted((d["entrypoint"], d["execution_surface"], v)
                     for d, v in _rows(real_relay, "hermes.task_run.started"))
    assert started == [
        ("background_review", "desktop", 1), ("delegated", "desktop", 1), ("interactive", "desktop", 1),
    ]
    sessions = [(d["entrypoint"], d["execution_surface"], d["turn_count_bucket"])
                for d, _ in _rows(real_relay, "hermes.session.count")]
    assert sessions == [("interactive", "desktop", "1")]


def test_repeated_three_way_overlaps_in_every_finish_order(real_relay):
    from itertools import permutations

    lifecycle.invoke_hook("on_session_start", session_id="overlap", platform="api_server")
    for cycle, order in enumerate(permutations("ABC")):
        for key in "ABC":
            relay_shared_metrics.start_task_run(session_id="overlap", task_id=f"{cycle}-{key}", platform="api_server")
        for key in order:
            relay_shared_metrics.finish_task_run(session_id="overlap", task_id=f"{cycle}-{key}", platform="api_server",
                                                 result={"completed": True})
    lifecycle.finalize_session(session_id="overlap")
    relay_shared_metrics.shutdown_runtimes()
    for metric in ("started", "finished", "duration"):
        assert _total(real_relay, "hermes.task_run." + metric) == 18
