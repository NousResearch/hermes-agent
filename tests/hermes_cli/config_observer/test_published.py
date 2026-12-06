"""Published observer slots: a writer-owned publisher and a lock-free, effect-free peek.

A slot is one immutable object (document + generation + deadline + pid), so a peek can never pair
a document with another generation's token. Cold, invalidated, revoked, expired, foreign-process
and deployment-mismatch slots are typed ``Unavailable``; nothing falls back to a file or an old
document. TTL and budgets are explicit owner parameters (no defaults).
"""
from __future__ import annotations

import os
import select
from types import SimpleNamespace

import pytest

from hermes_cli.config_observer.model import DeploymentDescriptor, Reason, Ready, Unavailable, thaw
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

    def publish(doc, generation=(1, 1, "etag-1", 10)):
        publisher.publish(home_key, profile="default", origin=DEPLOY.origin, instance=DEPLOY.instance,
                          document=doc, generation=generation)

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
    assert outcome.snapshot.deadline == world.clock.now + 600.0


def test_publish_freezes_a_private_copy(world):
    source = {"display": {"name": "one"}}
    world.publish(source)
    source["display"]["name"] = "two"
    assert world.peek().snapshot.document["display"]["name"] == "one"


def test_managed_config_never_applies_to_a_published_layer(world, tmp_path):
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("display:\n  managed: yes\n")
    with_managed = context(tmp_path, deployment=DEPLOY, managed_dir=managed)
    world.publish({"display": {"name": "plane"}})
    assert "managed" not in world.peek(with_managed).snapshot.document["display"]


def test_invalidate_and_revoke_are_distinct_typed_states(world):
    world.publish({"a": 1})
    world.publisher.invalidate(world.home_key)
    assert world.peek() == Unavailable(Reason.PUBLISHED_INVALIDATED)
    world.publish({"a": 1})
    world.publisher.revoke(world.home_key)
    assert world.peek() == Unavailable(Reason.PUBLISHED_REVOKED)


def test_expiry_and_renewal_of_the_same_generation(world):
    world.publish({"a": 1})
    world.clock.now += 600.0
    assert isinstance(world.peek(), Ready)  # the deadline itself is still valid
    world.clock.now += 0.001
    assert world.peek() == Unavailable(Reason.PUBLISHED_EXPIRED)
    assert world.publisher.renew(world.home_key, (9, 9, "other", 0)) is False  # another generation: no renewal
    assert world.peek() == Unavailable(Reason.PUBLISHED_EXPIRED)
    assert world.publisher.renew(world.home_key, (1, 1, "etag-1", 10)) is True
    assert isinstance(world.peek(), Ready)


def test_renew_never_revives_a_down_slot(world):
    world.publish({"a": 1})
    world.publisher.revoke(world.home_key)
    assert world.publisher.renew(world.home_key, (1, 1, "etag-1", 10)) is False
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


def test_peek_has_no_effects_and_takes_no_lock(world):
    world.publish({"a": "${OBS_NAME}"})
    elsewhere = context(world.ctx.scope.home_key + "-x", deployment=DEPLOY)
    with world.registry._lock:  # a publisher holding the registry lock (or a lock inherited held by fork)
        with EffectTrap() as trap:
            ready, cold = world.peek(), world.peek(elsewhere)
    assert trap.events == []
    assert isinstance(ready, Ready) and cold == Unavailable(Reason.PUBLISHED_COLD)


def test_a_slot_inherited_through_fork_is_foreign(world):
    world.publish({"a": 1})
    assert isinstance(world.peek(), Ready)
    read_end, write_end = os.pipe()
    with world.registry._lock:  # held across fork: the child must not need it
        pid = os.fork()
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
