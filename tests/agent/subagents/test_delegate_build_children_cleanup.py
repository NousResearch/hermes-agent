"""A mid-batch build failure must release the siblings already built.

``delegate_task`` builds every child before any runner starts. Child construction reserves a
transcript file, a session row and other per-child resources; a full disk can fail that reservation
for child N after children 0..N-1 are built. Those siblings are never handed to a runner, so
nothing else closes them: the failure path has to detach and close them itself or each one leaks
its reservations for the life of the parent process.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.subagents import spawn
from persistence.core.errors import DiskFull


def _route() -> SimpleNamespace:
    """The shape ``_route_overrides`` reads from a resolved task route."""
    return SimpleNamespace(
        error=None,
        creds={"provider": "p", "base_url": "b", "api_key": "k", "api_mode": "m",
               "request_overrides": None, "command": None, "args": None, "model": "model"},
        routing_cfg={}, reasoning_effort=None, profile_home=None,
        report=lambda: None,
    )


def test_disk_full_building_a_later_child_closes_the_siblings_already_built(monkeypatch):
    built, detached, closed = [], [], []

    def build(*, task_index, **_kwargs):
        if task_index == 1:
            raise DiskFull("database or disk is full")
        child = SimpleNamespace(name=f"child-{task_index}")
        built.append(child)
        return child

    monkeypatch.setattr(spawn, "_build_child_preserving_parent_tools", build)
    monkeypatch.setattr(spawn, "pin_child_service_tier", lambda child, creds: None)
    monkeypatch.setattr(spawn, "_detach_child", lambda parent, child: detached.append(child))
    monkeypatch.setattr(spawn, "_close_child", lambda child, reason: closed.append((child, reason)))

    parent = SimpleNamespace(session_id="parent")
    task_list = [{"goal": "first"}, {"goal": "second"}]
    with pytest.raises(DiskFull):
        spawn._build_children(
            task_list, [None, None], [_route(), _route()], top_role="leaf", max_iterations=5,
            parent_agent=parent, live_deleg_id=None, live_writers=[],
        )

    assert len(built) == 1, "the first child was never built, so the cleanup path is untested"
    assert detached == built
    assert [child for child, _ in closed] == built
    assert all("failed sibling" in reason for _, reason in closed)


@pytest.mark.parametrize(
    "failure, tool_error",
    [(ValueError("owner refused this child"), True), (DiskFull("database or disk is full"), False)],
    ids=["value-error", "other-exception"],
)
def test_a_post_build_failure_closes_the_child_it_was_setting_up(monkeypatch, failure, tool_error):
    """Setup after the build (tier pinning, a route report, a resumed route) can fail for child ``i``.
    That child holds the same reservations as its siblings and is never handed to a runner, so the
    cleanup must release it too — appending only after the whole block left it leaking."""
    built, detached, closed = [], [], []

    def build(*, task_index, **_kwargs):
        child = SimpleNamespace(name=f"child-{task_index}")
        built.append(child)
        return child

    def pin_fails(child, creds):
        raise failure

    monkeypatch.setattr(spawn, "_build_child_preserving_parent_tools", build)
    monkeypatch.setattr(spawn, "pin_child_service_tier", pin_fails)
    monkeypatch.setattr(spawn, "_detach_child", lambda parent, child: detached.append(child))
    monkeypatch.setattr(spawn, "_close_child", lambda child, reason: closed.append((child, reason)))

    args = ([{"goal": "only"}], [None], [_route()])
    kwargs = {"top_role": "leaf", "max_iterations": 5, "parent_agent": SimpleNamespace(session_id="parent"),
              "live_deleg_id": None, "live_writers": []}
    if tool_error:
        children, error = spawn._build_children(*args, **kwargs)
        assert children == [] and error == str(failure)
    else:
        with pytest.raises(DiskFull):
            spawn._build_children(*args, **kwargs)

    assert len(built) == 1, "the child was never built, so the cleanup path is untested"
    assert detached == built, "the child whose post-build setup failed was not detached"
    assert [child for child, _ in closed] == built


def test_build_children_mints_a_shared_board_id_when_live_transcripts_are_missing(monkeypatch, tmp_path):
    """The board batch id must not depend on optional transcript recording, and the board
    home is the parent-owned profile home pinned on every child."""
    built = []

    def build(*, task_index, **_kwargs):
        child = SimpleNamespace(name=f"child-{task_index}")
        built.append(child)
        return child

    monkeypatch.setattr(spawn, "_build_child_preserving_parent_tools", build)
    monkeypatch.setattr(spawn, "pin_child_service_tier", lambda child, creds: None)
    parent = SimpleNamespace(
        session_id="parent",
        persistence=SimpleNamespace(scope=SimpleNamespace(profile_dir=tmp_path)),
    )
    task_list = [{"goal": "first"}, {"goal": "second"}]

    children, error = spawn._build_children(
        task_list, [None, None], [_route(), _route()], top_role="leaf", max_iterations=5,
        parent_agent=parent, live_deleg_id=None, live_writers=[],
    )
    assert error is None and [child for _, _, child in children] == built
    board_ids = {child._delegation_board_id for child in built}
    assert len(board_ids) == 1 and next(iter(board_ids)).startswith("deleg_")
    assert all(child._delegation_board_home == str(tmp_path) for child in built)

    # With live transcripts the live batch id is the board id (one id per batch).
    spawn._build_children(
        task_list, [None, None], [_route(), _route()], top_role="leaf", max_iterations=5,
        parent_agent=parent, live_deleg_id="live-batch-1", live_writers=[],
    )
    assert {child._delegation_board_id for child in built[-2:]} == {"live-batch-1"}
    assert {child._delegation_id for child in built[-2:]} == {"live-batch-1"}
