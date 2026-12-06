"""The remote backend as a writer-owned observer publisher (F02 transitions, with barriers).

The writer keeps its whole lifecycle (boot fetch, auth, poller, postprocess, migrations, CAS,
read base, logs). The observer only peeks a published slot: a cold peek runs none of that (no
``_state``/``_boot_fetch``/``version``, no credential, no auth.lock, no thread, no request).
``_install`` invalidates the slot before an incomplete generation exists; only a completed
(postprocessed) generation that is still installed is published; a poll failure revokes, even
against a publish that was already under way; poll 304 renews.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import pytest

from hermes_cli import config as hermes_config
from hermes_cli.config_effective import load_user_config_effective
from hermes_cli.config_observer.model import DeploymentDescriptor, Ready, Reason, Unavailable, thaw
from hermes_cli.config_observer.published import LayerPublisher, PublishedLayers, peek_published
from plugins.config_backends import remote as remote_pkg
from plugins.config_backends.remote import backend as backend_mod
from plugins.config_backends.remote import client
from plugins.config_backends.remote import credentials as cred_mod
from tests.hermes_cli.config_observer.effects import EffectTrap, tree_fingerprint
from tests.hermes_cli.config_observer.support import TEST_BUDGET, context

from .stub_plane import INSTANCE, StubPlane, remote_env

TTL = 600.0  # test value; the real freshness budget is the remote owner's decision


class Clock:
    def __init__(self) -> None:
        self.now = 5_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def plane(tmp_path, monkeypatch):
    home = Path(tmp_path) / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("OBS_REMOTE", "remote-env-value")
    with StubPlane() as p:
        for k, v in remote_env(p).items():
            monkeypatch.setenv(k, v)
        monkeypatch.setattr(backend_mod, "BOOT_RETRY_DELAYS", (0.0, 0.0))
        remote_pkg._reset_for_tests()
        cred_mod._IDP_CACHE.clear()
        p.home = home
        p.upper = {"display": {"name": "${OBS_REMOTE}", "personality": "concise"}, "model": {"default": "m1"}}
        yield p
        remote_pkg._reset_for_tests()
        cred_mod._IDP_CACHE.clear()


class Observed:
    def __init__(self, plane) -> None:
        self.plane = plane
        self.clock = Clock()
        self.registry = PublishedLayers()
        self.publisher = LayerPublisher(kind="remote", ttl_seconds=TTL, budget=TEST_BUDGET, clock=self.clock,
                                        registry=self.registry)
        self.backend = remote_pkg.get_remote_backend()
        self.deploy = DeploymentDescriptor(kind="remote", origin=client.shown_url(), instance=INSTANCE)
        self.ctx = context(plane.home, deployment=self.deploy, user_env={"OBS_REMOTE": "remote-env-value"})

    def attach(self) -> Observed:
        self.backend.attach_observer_publisher(self.publisher)
        return self

    def peek(self):
        return peek_published(self.ctx, registry=self.registry, clock=self.clock)

    def state(self):
        return self.backend._states[self.backend._key(self.plane.home)]


@pytest.fixture
def observed(plane):
    return Observed(plane).attach()


def _poison_writer_lifecycle(monkeypatch) -> None:
    def refuse(*_a, **_k):
        raise AssertionError("the observer reached the writer lifecycle")

    for name in ("_state", "_boot_fetch", "version", "_snapshot", "_completed", "_postprocess",
                 "_ensure_poller", "_bearer", "read_user_doc", "read_user_doc_readonly"):
        monkeypatch.setattr(backend_mod.RemoteBackend, name, refuse)
    import hermes_cli.config_backend as cb
    monkeypatch.setattr(cb, "config_version", refuse)
    monkeypatch.setattr(cb, "get_config_backend", refuse)


def test_the_remote_backend_offers_the_publication_capability():
    from hermes_cli.config_backend import PublishesObserverLayers
    assert isinstance(backend_mod.RemoteBackend(), PublishesObserverLayers)


# --- cold: nothing of the writer runs -------------------------------------------------------

def test_cold_peek_runs_no_writer_lifecycle(observed, monkeypatch):
    _poison_writer_lifecycle(monkeypatch)
    fingerprint = tree_fingerprint(observed.plane.home)
    with EffectTrap() as trap:
        outcome = observed.peek()
    assert outcome == Unavailable(Reason.PUBLISHED_COLD)
    assert trap.events == [] and observed.plane.requests == [] and observed.plane.token_requests == 0
    assert tree_fingerprint(observed.plane.home) == fingerprint  # no auth.lock, nothing created
    assert not list(observed.plane.home.rglob("*.lock"))


def test_without_an_attached_publisher_nothing_is_published(plane):
    quiet = Observed(plane)  # never attached: the default writer behaviour
    load_user_config_effective()
    assert quiet.peek() == Unavailable(Reason.PUBLISHED_COLD)


# --- warm: the completed generation, equal to the writer's view -----------------------------

def test_warm_peek_serves_the_postprocessed_generation_like_the_writer(observed, monkeypatch):
    writer = load_user_config_effective()
    outcome = observed.peek()
    assert isinstance(outcome, Ready)
    assert thaw(outcome.snapshot.document) == writer
    st = observed.state()
    assert outcome.snapshot.token.layers[0] == (st.installed, st.gen, st.etag, st.changed_ns)
    requests_before = len(observed.plane.requests)
    _poison_writer_lifecycle(monkeypatch)
    with EffectTrap() as trap:
        again = observed.peek()
    assert isinstance(again, Ready) and trap.events == [] and len(observed.plane.requests) == requests_before


def test_attaching_after_boot_publishes_completed_generations(plane):
    load_user_config_effective()
    late = Observed(plane).attach()
    assert isinstance(late.peek(), Ready)


# --- install / postprocess barrier: never the old document after a new install begins ------

def _block_postprocess(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = hermes_config._known_top_level_keys

    def blocking():
        entered.set()
        assert release.wait(30), "barrier never released"
        return original()

    monkeypatch.setattr(hermes_config, "_known_top_level_keys", blocking)
    return entered, release


def test_poll_200_invalidates_until_the_new_generation_is_postprocessed(observed, monkeypatch):
    load_user_config_effective()
    old = observed.peek()
    observed.plane.upper = {"display": {"name": "${OBS_REMOTE}", "personality": "pirate"}}
    assert observed.backend.poll_one(observed.state()) is True
    assert observed.peek() == Unavailable(Reason.PUBLISHED_INVALIDATED)

    entered, release = _block_postprocess(monkeypatch)
    reader = threading.Thread(target=load_user_config_effective)
    reader.start()
    assert entered.wait(30)
    assert observed.peek() == Unavailable(Reason.PUBLISHED_INVALIDATED)  # mid-postprocess: still nothing
    release.set()
    reader.join(30)
    new = observed.peek()
    assert new.snapshot.document["display"]["personality"] == "pirate"
    assert new.snapshot.token != old.snapshot.token
    assert new.snapshot.token.layers[0][0] == old.snapshot.token.layers[0][0] + 1


def test_a_publish_delayed_past_a_revoke_is_refused(observed, monkeypatch, caplog):
    load_user_config_effective()
    observed.plane.upper = {"display": {"name": "${OBS_REMOTE}", "personality": "pirate"}}
    assert observed.backend.poll_one(observed.state()) is True

    entered, release = _block_postprocess(monkeypatch)
    reader = threading.Thread(target=load_user_config_effective)
    reader.start()
    assert entered.wait(30)
    observed.plane.fail_status = 503
    with caplog.at_level(logging.WARNING):
        assert observed.backend.poll_one(observed.state()) is False
    assert observed.peek() == Unavailable(Reason.PUBLISHED_REVOKED)
    release.set()  # the postprocess that started before the revoke now completes
    reader.join(30)
    assert observed.peek() == Unavailable(Reason.PUBLISHED_REVOKED)
    # the writer keeps its last document and logs exactly as before
    assert load_user_config_effective()["display"]["personality"] == "pirate"
    assert any("keeping the loaded config" in r.getMessage() for r in caplog.records)

    observed.plane.fail_status = None
    assert observed.backend.poll_one(observed.state()) is False  # 304: the plane confirms the generation
    assert observed.peek().snapshot.document["display"]["personality"] == "pirate"


# --- freshness: 304 renews, errors revoke, time expires -------------------------------------

def test_poll_304_renews_and_poll_error_revokes_while_writer_keeps_its_doc(observed):
    load_user_config_effective()
    observed.clock.now += TTL - 100
    assert observed.backend.poll_one(observed.state()) is False  # 304
    observed.clock.now += TTL - 100
    assert isinstance(observed.peek(), Ready)  # renewed: past the first deadline
    observed.plane.fail_status = 403
    observed.backend.poll_one(observed.state())
    assert observed.peek() == Unavailable(Reason.PUBLISHED_REVOKED)
    assert load_user_config_effective()["display"]["personality"] == "concise"


def test_a_slot_expires_without_a_poll(observed):
    load_user_config_effective()
    observed.clock.now += TTL + 1
    requests_before = len(observed.plane.requests)
    assert observed.peek() == Unavailable(Reason.PUBLISHED_EXPIRED)
    assert len(observed.plane.requests) == requests_before


# --- writes: CAS success and in-memory replacement ------------------------------------------

def test_cas_write_invalidates_then_the_next_completed_read_republishes(observed):
    from hermes_cli.config_backend import write_config_key
    load_user_config_effective()
    write_config_key(observed.plane.home / "config.yaml", "display.personality", "terse")
    assert observed.peek() == Unavailable(Reason.PUBLISHED_INVALIDATED)
    assert load_user_config_effective()["display"]["personality"] == "terse"
    assert observed.peek().snapshot.document["display"]["personality"] == "terse"


def test_apply_in_memory_republishes_the_replaced_document(observed):
    load_user_config_effective()
    before = observed.peek()
    doc = thaw(before.snapshot.document)
    doc["display"]["personality"] = "migrated"
    observed.backend.apply_in_memory(observed.plane.home, doc)
    after = observed.peek()
    assert after.snapshot.document["display"]["personality"] == "migrated"
    assert after.snapshot.token != before.snapshot.token
