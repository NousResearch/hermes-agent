"""The S1 proof consumer: provider and reader options come from one SnapshotOutcome / token.

Not production: ``persistence_assembly``, ``sqlite_support``, HTTP endpoints and the 43 existing
readers stay untouched. This proves the capability is enough for the next slice's reader binding.
"""
from __future__ import annotations

import pytest

from hermes_cli.config_observer.file import acquire_file
from hermes_cli.config_observer.errors import ObserverConfigUnavailable
from hermes_cli.config_observer.model import DeploymentDescriptor, Reason
from hermes_cli.config_observer.published import LayerPublisher, PublishedLayers, peek_published
from tests.hermes_cli.config_observer.effects import EffectTrap, tree_fingerprint
from tests.hermes_cli.config_observer.reader_consumer import ReaderDatabaseOptions, UnknownProvider, bind_reader
from tests.hermes_cli.config_observer.support import TEST_BUDGET, context


def _write(home, provider, cache):
    (home / "config.yaml").write_text(
        f"persistence:\n  provider: {provider}\ndatabase:\n  cache_size: {cache}\n  mmap_size: lots\n")


def test_provider_and_options_share_one_token(tmp_path):
    _write(tmp_path, "sqlite", -2000)
    outcome = acquire_file(context(tmp_path))
    binding = bind_reader(outcome)
    assert binding.provider == "sqlite"
    assert binding.options == ReaderDatabaseOptions(cache_size=-2000, mmap_size=None, temp_store=None)
    assert binding.ignored_options == ("mmap_size",)
    assert binding.token == outcome.snapshot.token


def test_each_binding_is_one_generation_across_an_edit(tmp_path):
    _write(tmp_path, "sqlite", 100)
    first = bind_reader(acquire_file(context(tmp_path)))
    _write(tmp_path, "sqlite", 200)
    second = bind_reader(acquire_file(context(tmp_path)))
    assert (first.options.cache_size, second.options.cache_size) == (100, 200)
    assert first.token != second.token


def test_unavailable_config_never_defaults_to_sqlite(tmp_path):
    (tmp_path / "config.yaml").write_text("persistence: [broken\n", encoding="utf-8")
    with pytest.raises(ObserverConfigUnavailable) as caught:
        bind_reader(acquire_file(context(tmp_path)))
    assert caught.value.reason is Reason.USER_INVALID


def test_unknown_provider_is_refused_not_replaced(tmp_path):
    _write(tmp_path, "postgres", 1)
    with pytest.raises(UnknownProvider):
        bind_reader(acquire_file(context(tmp_path)))


def test_binding_from_a_published_remote_layer(tmp_path):
    deploy = DeploymentDescriptor(kind="remote", origin="https://plane.example.test", instance="i-9")
    registry = PublishedLayers()
    publisher = LayerPublisher(kind="remote", ttl_seconds=60.0, budget=TEST_BUDGET, registry=registry)
    ctx = context(tmp_path, deployment=deploy)
    publisher.publish(ctx.scope.home_key, profile="default", origin=deploy.origin, instance=deploy.instance,
                      document={"database": {"temp_store": 2}}, generation=(3, 4, "e", 5), expected_epoch=0,
                      confirmed_at=publisher.now())
    outcome = peek_published(ctx, registry=registry)
    binding = bind_reader(outcome)
    assert (binding.provider, binding.options.temp_store) == ("sqlite", 2)
    assert binding.token == outcome.snapshot.token and binding.token.layers[0] == (3, 4, "e", 5)


def test_acquire_and_bind_have_no_effects(tmp_path):
    _write(tmp_path, "sqlite", 7)
    ctx = context(tmp_path)
    fingerprint = tree_fingerprint(tmp_path)
    with EffectTrap() as trap:
        binding = bind_reader(acquire_file(ctx))
    assert trap.events == [] and tree_fingerprint(tmp_path) == fingerprint
    assert binding.options.cache_size == 7
