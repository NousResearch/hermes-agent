"""Independent QA regressions from the S1 review of 328af728 (F02, remote publication). The fixture imports
follow the repo's lint gates (ruff RUF100, code-health F811). S2 (#88701) adapted three bodies to its contract,
keeping each invariant: the S1 harness runs without a host (``unhosted``); after a revoke the republished slot
admits only a context of the confirming request's epoch; completions run eagerly in the poller.

Reuses the candidate's own fixtures; adds: migration path barrier + revoke, non-_FetchFailed poll
error, a stale postprocess after a newer install, and a concurrent poll/read/peek invariant check
(never an unpostprocessed doc, never a doc paired with another generation's etag).
"""
from __future__ import annotations

import threading
import time

from hermes_cli.config_effective import load_user_config_effective
from hermes_cli.config_observer.model import Ready, Reason, Unavailable
from plugins.config_backends.remote import backend as backend_mod
from plugins.config_backends.remote import client

from . import test_remote_observer_publication as publication
from .test_remote_observer_publication import Observed

# The shared fixtures, re-bound here (an import would be an F811 redefinition at each use). S2: the S1
# harness attaches its own publisher, so no host prepares the backend (``unhosted``).
plane = publication.plane
unhosted = publication.unhosted
observed = publication.observed


def _latest():
    return backend_mod._latest_config_version()


def test_qa_migration_publishes_only_the_migrated_doc_and_respects_a_revoke(unhosted, monkeypatch):
    plane = unhosted
    from hermes_cli import config as config_mod
    from hermes_cli import config_migrations
    latest = _latest()
    plane.profile("default").update(values={"display": {"personality": "old"}}, version=1, writer=latest - 1)
    obs = Observed(plane).attach()
    entered, release = threading.Event(), threading.Event()
    real = config_migrations.run_migrations

    def blocking_migrations(current, results, quiet, **kwargs):
        entered.set()
        assert release.wait(30)
        return real(current, results, quiet, **kwargs)

    monkeypatch.setattr(config_migrations, "run_migrations", blocking_migrations)
    reader = threading.Thread(target=config_mod.read_raw_config)
    reader.start()
    assert entered.wait(30)
    mid = obs.peek()
    assert isinstance(mid, Unavailable) and mid.reason in (Reason.PUBLISHED_INVALIDATED, Reason.PUBLISHED_COLD)
    plane.fail_status = 503
    obs.backend.poll_one(obs.state())  # poll error while the migration is still running
    assert obs.peek() == Unavailable(Reason.PUBLISHED_REVOKED)
    release.set()
    reader.join(30)
    assert obs.state().postprocessed is True  # the writer finished its migration
    assert obs.peek() == Unavailable(Reason.PUBLISHED_REVOKED)  # but a late publish after the revoke is refused
    plane.fail_status = None
    assert obs.backend.poll_one(obs.state()) is False  # 304 confirms the generation -> republish
    assert obs.peek() == Unavailable(Reason.PUBLISHED_REVOKED)  # S2: the revoked epoch's context stays out
    ready = obs.at_current_epoch()  # re-admitted at the confirming request's epoch
    assert isinstance(ready, Ready)
    assert ready.snapshot.document["_config_version"] == latest  # the migrated doc, never the installed one
    assert dict(ready.snapshot.document["display"]) == load_user_config_effective()["display"]


def test_qa_poll_raising_an_unexpected_exception_revokes(observed, monkeypatch):
    load_user_config_effective()
    assert isinstance(observed.peek(), Ready)

    def boom(*_a, **_k):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(client, "request", boom)
    assert observed.backend.poll_one(observed.state()) is False
    assert observed.peek() == Unavailable(Reason.PUBLISHED_REVOKED)


def test_qa_stale_postprocess_after_a_newer_install_never_publishes_the_older_doc(observed, monkeypatch):
    """S2: the passes are the pollers' eager completions (no writer read drives them any more)."""
    from hermes_cli import config as hermes_config
    load_user_config_effective()
    calls = {"n": 0}
    first_in, first_go, second_in, second_go = (threading.Event() for _ in range(4))
    original = hermes_config._known_top_level_keys

    def gated():
        calls["n"] += 1
        if calls["n"] == 1:
            first_in.set()
            assert first_go.wait(30)
        elif calls["n"] == 2:
            second_in.set()
            assert second_go.wait(30)
        return original()

    monkeypatch.setattr(hermes_config, "_known_top_level_keys", gated)
    observed.plane.upper = {"display": {"personality": "pirate"}}
    first = threading.Thread(target=lambda: observed.backend.poll_one(observed.state()))
    first.start()
    assert first_in.wait(30)  # pass over "pirate" is in flight (seen = that generation)
    observed.plane.upper = {"display": {"personality": "ninja"}}
    second = threading.Thread(target=lambda: observed.backend.poll_one(observed.state()))
    second.start()  # a newer install lands meanwhile; its own pass blocks
    assert second_in.wait(30)
    assert observed.peek() == Unavailable(Reason.PUBLISHED_INVALIDATED)
    first_go.set()
    first.join(30)  # the stale pass publishes nothing; its next round completes "ninja"
    out = observed.peek()
    assert not (isinstance(out, Ready) and out.snapshot.document["display"]["personality"] == "pirate")
    second_go.set()
    second.join(30)
    assert observed.peek().snapshot.document["display"]["personality"] == "ninja"


def test_qa_concurrent_poll_read_peek_never_pairs_doc_and_generation_wrongly(unhosted, monkeypatch):
    plane = unhosted
    latest = _latest()
    plane.profile("default").update(values={}, version=1, writer=latest - 1)  # every install needs a migration
    obs = Observed(plane).attach()
    personalities = [f"p{i}" for i in range(6)]
    etag_to_personality = {}
    for p in personalities:
        plane.upper = {"display": {"personality": p}}
        etag_to_personality[plane.effective("default")["etag"]] = p
    plane.upper = {"display": {"personality": personalities[0]}}
    load_user_config_effective()
    stop = time.monotonic() + 4.0
    errors: list = []
    seen = {"ready": 0, "unavailable": 0}

    def poller():
        i = 0
        while time.monotonic() < stop:
            i += 1
            with plane.lock:
                plane.upper = {"display": {"personality": personalities[i % len(personalities)]}}
            obs.backend.poll_one(obs.state())

    def reader():
        while time.monotonic() < stop:
            try:
                load_user_config_effective()
            except Exception as exc:  # the writer's own conflict errors are not observer defects
                if "kept changing" not in str(exc):
                    errors.append(("reader", repr(exc)))

    def peeker():
        while time.monotonic() < stop:
            out = obs.peek()
            if isinstance(out, Ready):
                seen["ready"] += 1
                doc = out.snapshot.document
                etag = out.snapshot.token.layers[0][2]
                if doc.get("_config_version") != latest:
                    errors.append(("unmigrated", dict(doc)))
                if etag_to_personality.get(etag) != doc["display"]["personality"]:
                    errors.append(("pairing", etag, doc["display"]["personality"]))
            else:
                seen["unavailable"] += 1

    threads = [threading.Thread(target=f) for f in (poller, reader, peeker, peeker)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors, errors[:5]
    assert seen["ready"] > 0, seen
