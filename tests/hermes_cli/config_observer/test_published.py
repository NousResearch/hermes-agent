"""Published observer slots: a writer-owned publisher and a lock-free, effect-free peek.

A slot is one immutable object (document + generation + deadline + pid), so a peek can never pair
a document with another generation's token. Cold, invalidated, revoked, expired, foreign-process
and deployment-mismatch slots are typed ``Unavailable``; nothing falls back to a file or an old
document. TTL and budgets are explicit owner parameters (no defaults).
"""
from __future__ import annotations

import os
import select
import signal
from types import SimpleNamespace

import pytest

from hermes_cli.config_observer.model import Budget, Code, DeploymentDescriptor, Reason, Ready, Unavailable, thaw
from hermes_cli.config_observer.published import LayerPublisher, PublishedLayers, peek_published
from tests.hermes_cli.config_observer.effects import EffectTrap
from tests.hermes_cli.config_observer.support import TEST_BUDGET, context

DEPLOY = DeploymentDescriptor(kind="remote", origin="https://plane.example.test/cfg", instance="inst-1")


class Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def world(tmp_path):
    clock = Clock()
    registry = PublishedLayers()
    publisher = LayerPublisher(kind="remote", ttl_seconds=600.0, budget=TEST_BUDGET, clock=clock, registry=registry)
    ctx = context(tmp_path, deployment=DEPLOY, user_env={"OBS_NAME": "captured"})
    home_key = ctx.scope.home_key

    def publish(doc, generation=(1, 1, "etag-1", 10)):  # a confirmation received now, at the current epoch
        publisher.publish(home_key, profile="default", origin=DEPLOY.origin, instance=DEPLOY.instance,
                          document=doc, generation=generation, expected_epoch=publisher.active_epoch(home_key),
                          confirmed_at=clock.now)

    def peek(c=ctx):
        return peek_published(c, registry=registry, clock=clock)

    return SimpleNamespace(clock=clock, registry=registry, publisher=publisher, ctx=ctx, home_key=home_key,
                           publish=publish, peek=peek)


def test_cold_slot_is_unavailable(world):
    assert world.peek() == Unavailable(Reason.PUBLISHED_COLD)


def test_ready_slot_serves_the_published_generation_with_captured_env(world):
    world.publish({"display": {"name": "${OBS_NAME}"}, "_config_version": 7})
    outcome = world.peek()
    assert isinstance(outcome, Ready)
    assert thaw(outcome.snapshot.document) == {"display": {"name": "captured"}, "_config_version": 7}
    assert outcome.snapshot.token.layers[0] == (1, 1, "etag-1", 10)
    assert outcome.snapshot.token.layers[2] == 0  # the admission epoch it was published at
    assert outcome.snapshot.deadline == world.clock.now + 600.0


def test_publish_freezes_a_private_copy(world):
    source = {"display": {"name": "one"}}
    world.publish(source)
    source["display"]["name"] = "two"
    assert world.peek().snapshot.document["display"]["name"] == "one"


def test_managed_config_never_applies_to_a_published_layer(world, tmp_path):
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("display:\n  managed: yes\n", encoding="utf-8")
    with_managed = context(tmp_path, deployment=DEPLOY, managed_dir=managed)
    world.publish({"display": {"name": "plane"}})
    assert "managed" not in world.peek(with_managed).snapshot.document["display"]


def test_invalidate_and_revoke_are_distinct_typed_states(world):
    world.publish({"a": 1})
    world.publisher.invalidate(world.home_key)
    assert world.peek() == Unavailable(Reason.PUBLISHED_INVALIDATED)
    world.publisher.revoke(world.home_key)
    assert world.peek() == Unavailable(Reason.PUBLISHED_REVOKED)
    world.publish({"a": 1})  # published at the new epoch: a context of the old epoch is still refused
    assert world.peek() == Unavailable(Reason.PUBLISHED_REVOKED)
    assert isinstance(world.peek(context(world.ctx.scope.home_key, deployment=DEPLOY, admission_epoch=1)), Ready)


def test_expiry_and_renewal_of_the_same_generation(world):
    world.publish({"a": 1})
    world.clock.now += 600.0
    assert isinstance(world.peek(), Ready)  # the deadline itself is still valid
    world.clock.now += 0.001
    assert world.peek() == Unavailable(Reason.PUBLISHED_EXPIRED)
    renew = world.publisher.renew
    assert renew(world.home_key, (9, 9, "other", 0), expected_epoch=0, confirmed_at=world.clock.now) is False
    assert world.peek() == Unavailable(Reason.PUBLISHED_EXPIRED)
    assert renew(world.home_key, (1, 1, "etag-1", 10), expected_epoch=1, confirmed_at=world.clock.now) is False
    assert renew(world.home_key, (1, 1, "etag-1", 10), expected_epoch=0, confirmed_at=world.clock.now - 700) is False
    assert renew(world.home_key, (1, 1, "etag-1", 10), expected_epoch=0, confirmed_at=world.clock.now) is True
    assert isinstance(world.peek(), Ready)
    deadline = world.peek().snapshot.deadline
    assert renew(world.home_key, (1, 1, "etag-1", 10), expected_epoch=0, confirmed_at=world.clock.now - 1) is True
    assert world.peek().snapshot.deadline == deadline  # an older confirmation never moves it back


def test_renew_never_revives_a_down_slot(world):
    world.publish({"a": 1})
    world.publisher.revoke(world.home_key)
    assert world.publisher.renew(world.home_key, (1, 1, "etag-1", 10), expected_epoch=1,
                                 confirmed_at=world.clock.now) is False
    assert world.peek() == Unavailable(Reason.PUBLISHED_REVOKED)


@pytest.mark.parametrize("other", [
    DeploymentDescriptor(kind="remote", origin="https://plane.example.test/other", instance="inst-1"),
    DeploymentDescriptor(kind="remote", origin=DEPLOY.origin, instance="inst-2"),
])
def test_another_deployment_is_a_mismatch(world, tmp_path, other):
    world.publish({"a": 1})
    assert world.peek(context(tmp_path, deployment=other)) == Unavailable(Reason.DEPLOYMENT_MISMATCH)


def test_another_profile_is_a_mismatch(world, tmp_path):
    world.publish({"a": 1})
    assert world.peek(context(tmp_path, deployment=DEPLOY, profile="other")) == Unavailable(Reason.DEPLOYMENT_MISMATCH)


def test_a_document_outside_the_budget_publishes_a_down_slot(world):
    cyclic: dict = {}
    cyclic["self"] = cyclic
    world.publish(cyclic)
    assert world.peek() == Unavailable(Reason.UNSUPPORTED_DOCUMENT)


def test_publisher_parameters_are_explicit():
    with pytest.raises(TypeError):
        LayerPublisher(kind="remote", budget=TEST_BUDGET)  # type: ignore[call-arg]
    for bad in (0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            LayerPublisher(kind="remote", ttl_seconds=bad, budget=TEST_BUDGET)


def test_a_publication_admitted_before_a_revoke_is_refused(world):
    epoch = world.publisher.active_epoch(world.home_key)
    world.publisher.revoke(world.home_key)
    world.publisher.publish(world.home_key, profile="default", origin=DEPLOY.origin, instance=DEPLOY.instance,
                            document={"a": 1}, generation=(1,), expected_epoch=epoch, confirmed_at=world.clock.now)
    assert world.peek() == Unavailable(Reason.PUBLISHED_REVOKED)
    assert world.registry.epoch(("remote", world.home_key)) == epoch + 1


def test_a_confirmation_older_than_the_ttl_publishes_an_expired_slot(world):
    world.publisher.publish(world.home_key, profile="default", origin=DEPLOY.origin, instance=DEPLOY.instance,
                            document={"a": 1}, generation=(1,), expected_epoch=0,
                            confirmed_at=world.clock.now - 600.0 - 0.001)
    assert world.peek() == Unavailable(Reason.PUBLISHED_EXPIRED)


def test_a_file_context_is_never_served_from_a_slot(world, tmp_path):
    world.publish({"a": 1})
    assert world.peek(context(tmp_path)) == Unavailable(Reason.DEPLOYMENT_MISMATCH)


def test_peek_has_no_effects_and_takes_no_lock(world):
    world.publish({"a": "${OBS_NAME}"})
    elsewhere = context(world.ctx.scope.home_key + "-x", deployment=DEPLOY)
    with world.registry._lock:  # a publisher holding the registry lock (or a lock inherited held by fork)
        with EffectTrap() as trap:
            ready, cold = world.peek(), world.peek(elsewhere)
    assert trap.events == []
    assert isinstance(ready, Ready) and cold == Unavailable(Reason.PUBLISHED_COLD)


def _deep(depth: int) -> dict:
    doc = leaf = {}
    for _ in range(depth):
        leaf["a"] = {}
        leaf = leaf["a"]
    return doc


def test_a_publish_that_cannot_be_frozen_is_a_down_slot_never_an_exception(world):
    generous = Budget(max_bytes=10**6, max_nodes=10**6, max_depth=10**6, max_aliases=1)
    publisher = LayerPublisher(kind="remote", ttl_seconds=600.0, budget=generous, clock=world.clock,
                               registry=world.registry)
    publisher.publish(world.home_key, profile="default", origin=DEPLOY.origin, instance=DEPLOY.instance,
                      document=_deep(5_000), generation=(1,), expected_epoch=0,
                      confirmed_at=world.clock.now)  # deeper than the interpreter can freeze
    assert world.peek() == Unavailable(Reason.BUDGET_EXCEEDED)


def test_publisher_failures_are_contained_as_down_slots(world):
    world.publish({"a": 1})
    assert isinstance(world.peek(), Ready)

    def broken_clock():
        raise RuntimeError("clock failed: sk-should-not-leak")

    publisher = LayerPublisher(kind="remote", ttl_seconds=600.0, budget=TEST_BUDGET, clock=broken_clock,
                               registry=world.registry)
    assert publisher.renew(world.home_key, (1, 1, "etag-1", 10), expected_epoch=0,
                           confirmed_at=world.clock.now) is False  # no exception
    publisher.publish(world.home_key, profile="default", origin=DEPLOY.origin, instance=DEPLOY.instance,
                      document={"a": 2}, generation=(2,), expected_epoch=0, confirmed_at=world.clock.now)
    outcome = world.peek()
    assert outcome == Unavailable(Reason.PUBLISH_FAILED) and "sk-should" not in repr(outcome)


def test_a_peek_whose_slot_cannot_be_thawed_is_typed(world, monkeypatch):
    from hermes_cli.config_observer import published as published_mod
    world.publish({"a": 1})

    def too_deep(_doc):
        raise RecursionError

    monkeypatch.setattr(published_mod, "thaw", too_deep)
    outcome = world.peek()
    assert isinstance(outcome, Unavailable) and outcome.reason is Reason.BUDGET_EXCEEDED
    assert [d.code for d in outcome.diagnostics] == [Code.DEPTH_EXCEEDED]


@pytest.mark.platforms("posix")
def test_a_registry_lock_held_across_fork_does_not_block_the_childs_publisher(world):
    world.publish({"a": 1})
    read_end, write_end = os.pipe()
    with world.registry._lock:  # a parent thread mid-publish when the process forks
        pid = os.fork()  # windows-footgun: ok — test gated by platforms("posix")
        if pid == 0:  # child: publish through its own publisher, report, leave without parent cleanup
            try:
                signal.alarm(10)  # a deadlocked child dies instead of hanging the suite
                world.publisher.invalidate(world.home_key)
                world.publish({"a": 2})
                world.publisher.revoke(world.home_key)
                os.write(write_end, world.peek().reason.value.encode())
            finally:
                os._exit(0)
    os.close(write_end)
    ready, _, _ = select.select([read_end], [], [], 30)
    answer = os.read(read_end, 64).decode() if ready else ""
    os.close(read_end)
    _, status = os.waitpid(pid, 0)
    assert answer == Reason.PUBLISHED_REVOKED.value, (answer, status)


@pytest.mark.platforms("posix")
def test_a_slot_inherited_through_fork_is_foreign(world):
    world.publish({"a": 1})
    assert isinstance(world.peek(), Ready)
    read_end, write_end = os.pipe()
    with world.registry._lock:  # held across fork: the child must not need it
        pid = os.fork()  # windows-footgun: ok — test gated by platforms("posix")
        if pid == 0:  # child: peek only, report, leave without running any parent cleanup
            try:
                outcome = world.peek()
                os.write(write_end, (outcome.reason.value if isinstance(outcome, Unavailable) else "READY").encode())
            finally:
                os._exit(0)
    os.close(write_end)
    ready, _, _ = select.select([read_end], [], [], 30)
    assert ready, "forked child did not answer"
    answer = os.read(read_end, 64).decode()
    os.close(read_end)
    os.waitpid(pid, 0)
    assert answer == Reason.FOREIGN_PROCESS.value
