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
import math
import threading
from pathlib import Path

import pytest

from hermes_cli import config as hermes_config
from hermes_cli.config_effective import load_user_config_effective
from hermes_cli.config_observer import host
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
        host.stop_observer_host()
        p.home = home
        p.upper = {"display": {"name": "${OBS_REMOTE}", "personality": "concise"}, "model": {"default": "m1"}}
        yield p
        remote_pkg._reset_for_tests()
        cred_mod._IDP_CACHE.clear()
        host.stop_observer_host()


@pytest.fixture
def unhosted(plane, monkeypatch):
    """The S1 harness: the test attaches its own publisher; no host prepares the backend."""
    monkeypatch.setattr(host, "prepare_backend_observer", lambda *_a, **_k: None)
    return plane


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

    def at_current_epoch(self):
        """Peek with the context re-admitted at the current epoch (what a host's confirmation does)."""
        epoch = self.publisher.active_epoch(self.ctx.scope.home_key)
        ctx = context(self.plane.home, deployment=self.deploy, user_env={"OBS_REMOTE": "remote-env-value"},
                      admission_epoch=epoch)
        return peek_published(ctx, registry=self.registry, clock=self.clock)

    def state(self):
        return self.backend._states[self.backend._key(self.plane.home)]


@pytest.fixture
def observed(unhosted):
    return Observed(unhosted).attach()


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


def test_without_an_attached_publisher_nothing_is_published(unhosted):
    quiet = Observed(unhosted)  # never attached: the default writer behaviour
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


def test_attaching_after_boot_waits_for_the_next_confirmation(unhosted):
    """S2 (D05/§5.2(6)): a state booted before the attach has no confirmation to inherit a deadline from."""
    load_user_config_effective()
    late = Observed(unhosted).attach()
    assert late.peek() == Unavailable(Reason.PUBLISHED_COLD)
    assert late.backend.poll_one(late.state()) is False  # 304 with a lease: confirmed now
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


def _poll_in_thread(observed):
    result: list = []
    poller = threading.Thread(target=lambda: result.append(observed.backend.poll_one(observed.state())))
    poller.start()
    return poller, result


def test_poll_200_invalidates_until_the_new_generation_is_postprocessed(observed, monkeypatch):
    """S2 (D05): the poller completes the generation itself; nothing is valid while it postprocesses."""
    load_user_config_effective()
    old = observed.peek()
    observed.plane.upper = {"display": {"name": "${OBS_REMOTE}", "personality": "pirate"}}
    entered, release = _block_postprocess(monkeypatch)
    poller, result = _poll_in_thread(observed)
    assert entered.wait(30)
    assert observed.peek() == Unavailable(Reason.PUBLISHED_INVALIDATED)  # mid-postprocess: still nothing
    release.set()
    poller.join(30)
    assert result == [True]
    new = observed.peek()
    assert new.snapshot.document["display"]["personality"] == "pirate"
    assert new.snapshot.token != old.snapshot.token
    assert new.snapshot.token.layers[0][0] == old.snapshot.token.layers[0][0] + 1


def test_a_publish_delayed_past_a_revoke_is_refused(observed, monkeypatch, caplog):
    load_user_config_effective()
    observed.plane.upper = {"display": {"name": "${OBS_REMOTE}", "personality": "pirate"}}
    entered, release = _block_postprocess(monkeypatch)
    poller, _ = _poll_in_thread(observed)  # 200: installed, its completion blocked mid-postprocess
    assert entered.wait(30)
    observed.plane.fail_status = 503
    with caplog.at_level(logging.WARNING):
        assert observed.backend.poll_one(observed.state()) is False
    assert observed.peek() == Unavailable(Reason.PUBLISHED_REVOKED)
    release.set()  # the postprocess that started before the revoke now completes
    poller.join(30)
    assert observed.peek() == Unavailable(Reason.PUBLISHED_REVOKED)
    # the writer keeps its last document and logs exactly as before
    assert load_user_config_effective()["display"]["personality"] == "pirate"
    assert any("keeping the loaded config" in r.getMessage() for r in caplog.records)

    observed.plane.fail_status = None
    assert observed.backend.poll_one(observed.state()) is False  # 304: the plane confirms the generation
    assert observed.peek() == Unavailable(Reason.PUBLISHED_REVOKED)  # a context of the revoked epoch stays out
    readmitted = observed.at_current_epoch()
    assert readmitted.snapshot.document["display"]["personality"] == "pirate"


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

def test_cas_write_completes_and_publishes_before_returning(observed):
    """S2 (D05): the CAS 200 is a confirmation; the write completes the observer before it returns."""
    from hermes_cli.config_backend import write_config_key
    load_user_config_effective()
    write_config_key(observed.plane.home / "config.yaml", "display.personality", "terse")
    assert observed.peek().snapshot.document["display"]["personality"] == "terse"
    assert load_user_config_effective()["display"]["personality"] == "terse"


def test_apply_in_memory_before_the_postprocess_invalidates_and_never_publishes(observed, monkeypatch):
    load_user_config_effective()
    observed.plane.upper = {"display": {"name": "${OBS_REMOTE}", "personality": "fresh"}}
    entered, release = _block_postprocess(monkeypatch)
    poller, _ = _poll_in_thread(observed)  # installed, its completion not yet done
    assert entered.wait(30)
    assert observed.state().postprocessed is False
    observed.backend.apply_in_memory(observed.plane.home, {"display": {"personality": "unpostprocessed"}})
    assert observed.peek() == Unavailable(Reason.PUBLISHED_INVALIDATED)
    release.set()
    poller.join(30)
    writer = load_user_config_effective()  # what the completed generation publishes is what the writer serves
    assert thaw(observed.peek().snapshot.document) == writer


# --- a writer without an observer keeps the base locking; a faulty publisher never reaches it -

def _completes_while_st_lock_is_held(st, action) -> bool:
    held, release = threading.Event(), threading.Event()

    def holder():
        with st.lock:  # e.g. a write holding st.lock across its PATCH
            held.set()
            release.wait(30)

    hold = threading.Thread(target=holder)
    hold.start()
    assert held.wait(30)
    worker = threading.Thread(target=action)
    worker.start()
    worker.join(2)
    done = not worker.is_alive()
    release.set()
    worker.join(30)
    hold.join(30)
    return done


def test_without_an_observer_poll_304_and_poll_errors_never_wait_for_st_lock(unhosted):
    plane = unhosted
    quiet = Observed(plane)  # never attached
    load_user_config_effective()
    st = quiet.state()
    assert _completes_while_st_lock_is_held(st, lambda: quiet.backend.poll_one(st))  # 304
    plane.fail_status = 503
    assert _completes_while_st_lock_is_held(st, lambda: quiet.backend.poll_one(st))  # poll error
    assert st.last_error is not None and quiet.peek() == Unavailable(Reason.PUBLISHED_COLD)


def test_with_an_observer_the_poll_orders_its_publication_under_st_lock(observed):
    load_user_config_effective()
    st = observed.state()
    assert not _completes_while_st_lock_is_held(st, lambda: observed.backend.poll_one(st))
    assert isinstance(observed.peek(), Ready)


class _Exploding:
    """A publisher whose every method fails, quoting a secret in its error."""

    def __init__(self, inner=None, *, fail=("invalidate", "publish", "renew", "revoke")) -> None:
        self.inner, self.fail = inner, set(fail)

    def __getattr__(self, name):
        if name in self.fail:
            def boom(*_a, **_k):
                raise RuntimeError("publisher failed for sk-publisher-secret")
            return boom
        return getattr(self.inner, name)


def test_a_failing_publisher_never_reaches_the_writer(unhosted, caplog):
    plane = unhosted
    backend = remote_pkg.get_remote_backend()
    with caplog.at_level(logging.DEBUG):
        backend.attach_observer_publisher(_Exploding())
        assert load_user_config_effective()["display"]["personality"] == "concise"
        plane.upper = {"display": {"name": "${OBS_REMOTE}", "personality": "pirate"}}
        st = backend._states[backend._key(plane.home)]
        assert backend.poll_one(st) is True  # 200: install + invalidate
        assert load_user_config_effective()["display"]["personality"] == "pirate"  # postprocess + publish
        assert backend.poll_one(st) is False  # 304: renew -> republish
        backend.apply_in_memory(plane.home, {"display": {"personality": "kept"}})
        plane.fail_status = 503
        assert backend.poll_one(st) is False  # error: revoke
    assert "sk-publisher-secret" not in caplog.text


def test_a_publish_failure_leaves_the_slot_revoked_not_stale(observed):
    load_user_config_effective()
    assert isinstance(observed.peek(), Ready)
    observed.backend.attach_observer_publisher(_Exploding(observed.publisher, fail=("publish", "renew")))
    observed.plane.upper = {"display": {"name": "${OBS_REMOTE}", "personality": "pirate"}}
    assert observed.backend.poll_one(observed.state()) is True
    load_user_config_effective()  # the completed generation's publish fails
    assert observed.peek() == Unavailable(Reason.PUBLISHED_REVOKED)


def test_apply_in_memory_republishes_the_replaced_document(observed):
    load_user_config_effective()
    before = observed.peek()
    doc = thaw(before.snapshot.document)
    doc["display"]["personality"] = "migrated"
    observed.backend.apply_in_memory(observed.plane.home, doc)
    after = observed.peek()
    assert after.snapshot.document["display"]["personality"] == "migrated"
    assert after.snapshot.token != before.snapshot.token


# =========================================================================================
# S2 (#88701): host-prepared publisher, request leases, confirmations, epochs, eager completion
# =========================================================================================

TTL_DEFAULT = 390.0  # derived: 1.1 * 300 + 15 + 15 + 30 (host.observer_ttl of the real timing)


class Hosted:
    """A remote writer prepared by the real host (``get_config_backend``), with one fake clock."""

    def __init__(self, plane, monkeypatch) -> None:
        self.plane = plane
        self.clock = Clock()
        monkeypatch.setattr(host, "_observer_clock", self.clock)
        from persistence_assembly import profile_scope
        self.scope = profile_scope(home=plane.home)

    def boot(self) -> Hosted:
        load_user_config_effective()  # get_config_backend prepares + attaches, then the writer boots
        host.start_observer_host(None, profile_homes=[self.plane.home])
        return self

    @property
    def backend(self):
        return remote_pkg.get_remote_backend()

    @property
    def publisher(self):
        return self.backend._observer

    def state(self, home=None):
        return self.backend._states[self.backend._key(home or self.plane.home)]

    def observe(self, scope=None):
        return host.observe_profile(scope or self.scope)

    def slot(self):
        from hermes_cli.config_observer.published import _PROCESS_LAYERS
        return _PROCESS_LAYERS.peek(("remote", self.backend._key(self.plane.home)))


@pytest.fixture
def hosted(plane, monkeypatch):
    return Hosted(plane, monkeypatch)


def test_publisher_attached_before_first_state_or_poller(hosted, monkeypatch):
    """A01: the host's publisher is on the backend before its first state, boot fetch or poller."""
    seen = []
    for name in ("_state", "_ensure_poller", "_boot_fetch"):
        real = getattr(backend_mod.RemoteBackend, name)

        def spy(self, *a, _real=real, _name=name, **k):
            seen.append((_name, self._observer is not None))
            return _real(self, *a, **k)

        monkeypatch.setattr(backend_mod.RemoteBackend, name, spy)
    hosted.boot()
    assert seen and all(attached for _, attached in seen), seen
    assert hosted.publisher.identity_bound()
    assert isinstance(hosted.observe(), Ready)
    assert hosted.observe().snapshot.deadline == hosted.clock.now + TTL_DEFAULT


def test_bootstrap_reentry_pending_attach_and_lock_order(hosted, monkeypatch):
    """A01 (P3-04): a backend selected by the bootstrap owner's own re-entry gets a pending publisher:
    no lease, the baseline single credential resolution, and a fresh epoch once the bootstrap ends."""
    from hermes_cli import config_backend as cb
    resolutions = []
    real_bearer = client.bearer
    with cb._BOOTSTRAP_LOCK:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(client, "bearer", lambda home: resolutions.append(cb._BOOTSTRAP_LOCK._is_owned()) or
                       real_bearer(home))
            mp.setattr(cb, "_BOOTSTRAP_OWNER", threading.get_ident())
            backend = cb.get_config_backend()
            publisher = backend._observer
            assert publisher is not None and publisher.identity_bound() is False
            key = backend._key(hosted.plane.home)
            epoch_reads = []
            mp.setattr(publisher, "active_epoch", lambda k: epoch_reads.append(k) or 0)
            backend._state(hosted.plane.home)  # a boot reached by the re-entry: baseline, under _BOOTSTRAP_LOCK
            assert resolutions == [True] and epoch_reads == []
            assert hosted.state().observer_confirmation is None
        before = publisher.active_epoch(key)
        cb._finish_observer_bootstrap()
    assert publisher.identity_bound() is True and publisher.active_epoch(key) == before + 1
    host.start_observer_host(None, profile_homes=[hosted.plane.home])
    assert hosted.observe() != Unavailable(Reason.HOST_UNREGISTERED) and not isinstance(hosted.observe(), Ready)
    assert hosted.backend.poll_one(hosted.state()) is False  # 304 with a lease of the new epoch
    assert isinstance(hosted.observe(), Ready)


def _sibling(plane, name):
    from hermes_constants import get_default_hermes_root
    home = get_default_hermes_root() / "profiles" / name
    home.mkdir(parents=True)
    return home


def test_host_skips_cold_remote_before_profile_config_scope(hosted, monkeypatch):
    """A02 (P01): a remote sibling no writer booted in this process is registered cold with no context,
    before any profile scope, credential, request, thread or boot."""
    hosted.boot()
    warm, cold = _sibling(hosted.plane, "warm"), _sibling(hosted.plane, "cold")
    hosted.backend._state(warm)  # booted by the writer outside the window
    from agent import secret_scope
    from terminal_backends import terminal_scope
    import tui_gateway.launch_profile_policy as policy
    calls: list[tuple[str, object]] = []

    def counting(module, name):
        real = getattr(module, name)

        def wrapper(*a, **k):
            calls.append((name, a[1] if name in ("_state", "_boot_fetch") and len(a) > 1 else (a[0] if a else None)))
            return real(*a, **k)
        monkeypatch.setattr(module, name, wrapper)

    with pytest.MonkeyPatch.context() as mp:
        monkeypatch = mp
        for module, name in ((backend_mod.RemoteBackend, "_state"), (backend_mod.RemoteBackend, "_boot_fetch"),
                             (backend_mod.RemoteBackend, "_ensure_poller"), (client, "bearer"),
                             (cred_mod, "plane_token"), (client, "request"), (threading.Thread, "start"),
                             (policy, "profile_config_scope"), (secret_scope, "build_profile_secret_scope"),
                             (terminal_scope, "install_profile_terminal_scope")):
            counting(module, name)
        host.start_observer_host(None, profile_homes=[hosted.plane.home, warm, cold])
    cold_key = hosted.backend._key(cold)
    touched_cold = [c for c in calls if c[1] is not None and str(c[1]).startswith(str(cold))]
    assert touched_cold == [] and not any(name in ("_boot_fetch", "request", "start") for name, _ in calls), calls
    assert any(name == "profile_config_scope" and str(arg) == str(warm) for name, arg in calls)
    from hermes_cli.config_observer import lifecycle
    reg = lifecycle.lookup(cold_key)
    assert reg.host_allowed and reg.context is None
    from persistence_assembly import profile_scope
    assert hosted.observe(profile_scope(home=cold)) == Unavailable(Reason.PUBLISHED_COLD)
    assert hosted.backend.poll_one(hosted.state(warm)) is False  # 304 confirms the warm sibling
    assert isinstance(hosted.observe(profile_scope(home=warm)), Ready)
    before = hosted.plane.token_requests + len(hosted.plane.requests)
    hosted.backend._state(cold)  # positive control: the writer's own read boots it
    assert hosted.plane.token_requests + len(hosted.plane.requests) > before


def test_observer_booted_homes_is_a_value_seam(hosted, monkeypatch):
    """A02 (P01/P3-03): a value read under RemoteBackend._lock only; empty without a live poller of this pid."""
    hosted.boot()
    backend = hosted.backend
    assert backend.observer_booted_homes() == frozenset({backend._key(hosted.plane.home)})

    def refuse(*_a, **_k):
        raise AssertionError("observer_booted_homes reached the writer lifecycle")

    with pytest.MonkeyPatch.context() as mp:
        for name in ("_state", "_boot_fetch", "_ensure_poller", "_bearer"):
            mp.setattr(backend_mod.RemoteBackend, name, refuse)
        with EffectTrap() as trap:
            homes = backend.observer_booted_homes()
        assert homes and trap.events == []
        mp.setattr(backend, "_poller_pid", -1)
        assert backend.observer_booted_homes() == frozenset()
    backend._stop.set()
    backend._poller.join(5)
    assert backend.observer_booted_homes() == frozenset()


@pytest.mark.platforms("posix")
def test_observer_booted_homes_after_fork_lists_inherited_states_only_after_rearm(hosted):
    """A02 (P3-03): a forked child lists nothing until its own writer re-arms the poller, and is not Ready
    until a confirmation stamped with its own pid."""
    import os
    import select
    import signal
    hosted.boot()
    read_end, write_end = os.pipe()
    pid = os.fork()  # windows-footgun: ok — test gated by platforms("posix")
    if pid == 0:
        try:
            signal.alarm(20)
            backend = hosted.backend
            out = [str(len(backend.observer_booted_homes()))]
            requests = len(hosted.plane.requests)
            backend._ensure_poller()  # the child's writer re-arms
            out.append(str(len(backend.observer_booted_homes())))
            out.append(str(len(hosted.plane.requests) - requests))
            peek = hosted.observe()
            out.append(peek.reason.value if isinstance(peek, Unavailable) else "READY")
            os.write(write_end, ",".join(out).encode())
        finally:
            os._exit(0)
    os.close(write_end)
    ready, _, _ = select.select([read_end], [], [], 40)
    answer = os.read(read_end, 128).decode() if ready else ""
    os.close(read_end)
    os.waitpid(pid, 0)
    assert answer == f"0,1,0,{Reason.HOST_UNREGISTERED.value}"


def test_remote_ttl_uses_poll_jitter_timeouts_and_exact_deadline(hosted):
    """A11: TTL from the backend's real timing; the deadline is the confirmation instant + TTL, inclusive."""
    from plugins.config_backends.remote import credentials
    timing = hosted.backend.observer_timing()
    assert (timing.poll_seconds, timing.jitter_upper) == (backend_mod.poll_interval(), 1.1)
    assert (timing.credential_timeout_seconds, timing.request_timeout_seconds) == (
        credentials._HTTP_TIMEOUT_S, client._HTTP_TIMEOUT_S)
    assert host.observer_ttl(timing) == pytest.approx(TTL_DEFAULT)
    hosted.boot()
    confirmed = hosted.clock.now
    hosted.clock.now = math.nextafter(confirmed + TTL_DEFAULT, -math.inf)
    assert isinstance(hosted.observe(), Ready)
    hosted.clock.now = confirmed + TTL_DEFAULT
    assert isinstance(hosted.observe(), Ready)
    hosted.clock.now = math.nextafter(confirmed + TTL_DEFAULT, math.inf)
    assert hosted.observe() == Unavailable(Reason.PUBLISHED_EXPIRED)


def test_host_injects_one_clock_into_publisher_and_peek(hosted, monkeypatch):
    """A11 (P3-02): one clock object for the publisher and every peek; the default is never used."""
    from hermes_cli.config_observer import published
    clocks = []
    real_init, real_peek = published.LayerPublisher.__init__, published.peek_published

    def init(self, *a, clock=None, **k):
        clocks.append(("publisher", clock))
        return real_init(self, *a, clock=clock, **k)

    def peek(ctx, *a, clock=None, **k):
        clocks.append(("peek", clock))
        return real_peek(ctx, *a, clock=clock, **k)

    monkeypatch.setattr(published.LayerPublisher, "__init__", init)
    monkeypatch.setattr(host, "peek_published", peek)
    hosted.boot()
    hosted.observe()
    assert {kind for kind, _ in clocks} == {"publisher", "peek"}
    assert all(clock is hosted.clock for _, clock in clocks), clocks


def _block_completion(monkeypatch):
    """Hold ``_completed`` (the eager completion) until released, outside st.lock."""
    entered, release = threading.Event(), threading.Event()
    real = backend_mod.RemoteBackend._completed

    def blocked(self, st):
        entered.set()
        assert release.wait(30)
        return real(self, st)

    monkeypatch.setattr(backend_mod.RemoteBackend, "_completed", blocked)
    return entered, release


@pytest.mark.parametrize("legacy_schema", [False, True])
@pytest.mark.parametrize("read_base", [None, "held"])
def test_delayed_completion_after_source_deadline_cannot_publish_ready(hosted, monkeypatch, legacy_schema, read_base):
    """A11 (P03): a 200 confirmed at t0 whose completion finishes after t0 + TTL never publishes Ready."""
    hosted.boot()
    if legacy_schema:
        hosted.plane.profile("default")["writer"] = 1  # readers migrate it in memory
    hosted.plane.upper = {"display": {"name": "${OBS_REMOTE}", "personality": "late"}}
    confirmed = hosted.clock.now
    entered, release = _block_completion(monkeypatch)
    sentinel = {"held": 1} if read_base else None
    result = []

    def poll():
        backend_mod._READ_BASE.set(sentinel)
        result.append(hosted.backend.poll_one(hosted.state()))
        result.append(backend_mod._READ_BASE.get() is sentinel)

    poller = threading.Thread(target=poll)
    poller.start()
    assert entered.wait(30)
    hosted.clock.now = math.nextafter(confirmed + TTL_DEFAULT, math.inf)
    release.set()
    poller.join(30)
    assert result == [True, True]  # installed; the read base is restored even when it was None
    assert hosted.observe() == Unavailable(Reason.PUBLISHED_EXPIRED)


def test_local_publish_paths_never_derive_deadline_from_publish_time(hosted, monkeypatch):
    """A11 (P03): every publish/renew carries the confirmation instant, never the publish time."""
    from hermes_cli.config_observer import published
    calls = []
    for name in ("publish", "renew"):
        real = getattr(published.LayerPublisher, name)

        def spy(self, *a, _real=real, _name=name, **k):
            calls.append((_name, k["confirmed_at"], hosted.clock.now))
            return _real(self, *a, **k)
        monkeypatch.setattr(published.LayerPublisher, name, spy)
    hosted.boot()  # boot 200 confirmed at t0
    t0 = hosted.clock.now
    hosted.clock.now += 10
    doc = load_user_config_effective()
    hosted.backend.apply_in_memory(hosted.plane.home, {**doc, "display": {"personality": "local"}})
    hosted.backend.attach_observer_publisher(hosted.publisher)
    hosted.clock.now += 10
    from hermes_cli.config_backend import write_config_key
    write_config_key(hosted.plane.home / "config.yaml", "display.personality", "cas")  # PATCH 200 at t0+20
    t_patch = hosted.clock.now
    hosted.plane.profile("default")["version"] += 1  # the next write conflicts: 409 -> reread 200
    hosted.clock.now += 10
    write_config_key(hosted.plane.home / "config.yaml", "display.personality", "reread")
    assert calls
    assert {at for _, at, _ in calls} <= {t0, t_patch, hosted.clock.now}
    assert all(at <= now for _, at, now in calls)
    assert any(at == t0 and now == t0 + 10 for _, at, now in calls)  # apply_in_memory: inherited deadline
    assert hosted.slot().deadline == hosted.clock.now + TTL_DEFAULT


def test_poll_200_and_following_304_recover_without_external_writer_read(hosted, monkeypatch):
    """A12: poll 200 completes and publishes without any writer read; a poll error revokes; the next
    authenticated 304 recovers."""
    hosted.boot()
    calls = []
    for name in ("read_user_doc", "read_user_layer", "read_user_doc_readonly"):
        real = getattr(backend_mod.RemoteBackend, name)
        monkeypatch.setattr(backend_mod.RemoteBackend, name,
                            lambda self, *a, _r=real, _n=name, **k: calls.append(_n) or _r(self, *a, **k))
    import hermes_cli.config_effective as effective
    monkeypatch.setattr(effective, "load_user_config_effective",
                        lambda *a, **k: calls.append("effective") or (_ for _ in ()).throw(AssertionError))
    hosted.plane.upper = {"display": {"name": "${OBS_REMOTE}", "personality": "pirate"}}
    assert hosted.backend.poll_one(hosted.state()) is True
    assert hosted.observe().snapshot.document["display"]["personality"] == "pirate"
    hosted.plane.fail_status = 503
    hosted.backend.poll_one(hosted.state())
    assert hosted.observe() == Unavailable(Reason.PUBLISHED_REVOKED)
    hosted.plane.fail_status = None
    assert hosted.backend.poll_one(hosted.state()) is False  # 304
    assert hosted.observe().snapshot.document["display"]["personality"] == "pirate"
    assert calls == []


def test_authenticated_304_after_expiry_recovers_with_new_source_deadline(hosted, monkeypatch):
    """A12 (P03): the deadline restarts at the 304's receipt, not at its publication under st.lock."""
    hosted.boot()
    hosted.clock.now += TTL_DEFAULT + 5
    assert hosted.observe() == Unavailable(Reason.PUBLISHED_EXPIRED)
    received = hosted.clock.now + 5
    real_request = client.request

    def request(*a, **k):
        response = real_request(*a, **k)
        hosted.clock.now = received
        return response

    monkeypatch.setattr(client, "request", request)
    held, release = threading.Event(), threading.Event()
    st = hosted.state()

    def holder():
        with st.lock:
            held.set()
            release.wait(30)
            hosted.clock.now = received + 2  # the publication happens later than the receipt

    blocker = threading.Thread(target=holder)
    blocker.start()
    assert held.wait(30)
    poller = threading.Thread(target=lambda: hosted.backend.poll_one(st))
    poller.start()
    while hosted.clock.now != received and poller.is_alive():
        poller.join(0.01)
    release.set()
    blocker.join(30)
    poller.join(30)
    assert hosted.observe().snapshot.deadline == received + TTL_DEFAULT
    hosted.clock.now = received + TTL_DEFAULT
    assert isinstance(hosted.observe(), Ready)
    hosted.clock.now = math.nextafter(received + TTL_DEFAULT, math.inf)
    assert hosted.observe() == Unavailable(Reason.PUBLISHED_EXPIRED)


def test_apply_in_memory_and_warm_registration_do_not_extend_remote_freshness(hosted):
    """A12 (P03): local publications and host refreshes inherit the confirmed deadline."""
    hosted.boot()
    assert hosted.backend.poll_one(hosted.state()) is False  # 304 at t0
    t0 = hosted.clock.now
    hosted.clock.now = t0 + TTL_DEFAULT - 1
    doc = load_user_config_effective()
    hosted.backend.apply_in_memory(hosted.plane.home, {**doc, "display": {"personality": "local"}})
    hosted.backend.attach_observer_publisher(hosted.publisher)
    hosted.backend.attach_observer_publisher(hosted.publisher)
    host.refresh_observer_profile(hosted.plane.home)
    assert hosted.observe().snapshot.deadline == t0 + TTL_DEFAULT
    hosted.clock.now = math.nextafter(t0 + TTL_DEFAULT, math.inf)
    assert hosted.observe() == Unavailable(Reason.PUBLISHED_EXPIRED)


def test_epoch_revocation_rejects_delayed_publish_and_old_304(hosted, monkeypatch):
    """A13: a credential revoke between a request and its completion fences both the 200 publication
    and a 304 confirmation admitted in the old epoch."""
    hosted.boot()
    key = hosted.backend._key(hosted.plane.home)
    hosted.plane.upper = {"display": {"name": "${OBS_REMOTE}", "personality": "fenced"}}
    with pytest.MonkeyPatch.context() as mp:
        entered, release = _block_completion(mp)
        poller = threading.Thread(target=lambda: hosted.backend.poll_one(hosted.state()))
        poller.start()
        assert entered.wait(30)
        from hermes_cli.config_observer import lifecycle
        lifecycle.revoke_observer_home(key, cause=lifecycle.InvalidationCause.CREDENTIALS)
        release.set()
        poller.join(30)
    assert hosted.observe() == Unavailable(Reason.PUBLISHED_REVOKED)
    assert load_user_config_effective()["display"]["personality"] == "fenced"  # the writer installed it
    assert hosted.backend.poll_one(hosted.state()) is False  # 304 with a fresh lease recovers
    assert hosted.observe().snapshot.document["display"]["personality"] == "fenced"


def test_request_lease_captured_before_lock_wait_cannot_adopt_new_epoch(hosted, monkeypatch):
    """A13 (P02): a lease taken before waiting for st.lock keeps its epoch; a revoke while it waits wins."""
    hosted.boot()
    st = hosted.state()
    key = hosted.backend._key(hosted.plane.home)
    held, release = threading.Event(), threading.Event()

    def holder():
        with st.lock:
            held.set()
            release.wait(30)

    blocker = threading.Thread(target=holder)
    blocker.start()
    assert held.wait(30)
    poller = threading.Thread(target=lambda: hosted.backend.poll_one(st))
    poller.start()
    while not any(r["method"] == "GET" for r in hosted.plane.requests[-1:]) and poller.is_alive():
        poller.join(0.01)
    poller.join(0.2)
    from hermes_cli.config_observer import lifecycle
    lifecycle.revoke_observer_home(key, cause=lifecycle.InvalidationCause.CREDENTIALS)
    release.set()
    blocker.join(30)
    poller.join(30)
    assert not isinstance(hosted.observe(), Ready)
    assert hosted.backend.poll_one(st) is False  # a new lease
    assert isinstance(hosted.observe(), Ready)


def test_patch_and_409_reread_keep_original_request_lease(hosted, monkeypatch):
    """A14 (P02): the PATCH and its 409 reread send one bearer; <= 2 resolutions with a publisher."""
    hosted.boot()
    resolutions, leases = [], []
    real_bearer, real_fetch = backend_mod.RemoteBackend._bearer, backend_mod.RemoteBackend._fetch_into
    monkeypatch.setattr(backend_mod.RemoteBackend, "_bearer",
                        staticmethod(lambda home: resolutions.append(home) or real_bearer(home)))

    def fetch(self, st, **k):
        leases.append(k.get("lease"))
        return real_fetch(self, st, **k)

    monkeypatch.setattr(backend_mod.RemoteBackend, "_fetch_into", fetch)
    hosted.plane.profile("default")["version"] += 1  # the PATCH conflicts once
    before = len(hosted.plane.requests)
    from hermes_cli.config_backend import write_config_key
    write_config_key(hosted.plane.home / "config.yaml", "display.personality", "after-409")
    sent = [r for r in hosted.plane.requests[before:] if r["method"] in ("PATCH", "GET")]
    assert [r["method"] for r in sent] == ["PATCH", "GET", "PATCH"]
    assert len({r["auth"] for r in sent}) == 1
    assert 1 <= len(resolutions) <= 2
    assert leases and all(lease is leases[0] for lease in leases) and leases[0] is not None
    assert isinstance(hosted.observe(), Ready)


def test_patch_without_publisher_resolves_exactly_once(unhosted, monkeypatch):
    load_user_config_effective()
    resolutions = []
    real = client.bearer
    monkeypatch.setattr(client, "bearer", lambda home: resolutions.append(home) or real(home))
    from hermes_cli.config_backend import write_config_key
    write_config_key(unhosted.home / "config.yaml", "display.personality", "solo")
    assert len(resolutions) == 1


def test_lease_resolution_with_auth_refresh_that_saves_each_cycle_recovers(hosted, monkeypatch):
    """A14 (P02): one revoking save during resolution -> a stable second resolution and a confirmation;
    a save on both resolutions -> no lease this cycle, the writer intact."""
    hosted.boot()
    key = hosted.backend._key(hosted.plane.home)
    from hermes_cli.config_observer import lifecycle
    saves = {"left": 1}
    real = backend_mod.RemoteBackend._bearer

    def saving(home):
        if saves["left"]:
            saves["left"] -= 1
            lifecycle.revoke_observer_home(key, cause=lifecycle.InvalidationCause.CREDENTIALS)
        return real(home)

    monkeypatch.setattr(backend_mod.RemoteBackend, "_bearer", staticmethod(saving))
    assert hosted.backend.poll_one(hosted.state()) is False
    assert isinstance(hosted.observe(), Ready)
    saves["left"] = 2
    assert hosted.backend.poll_one(hosted.state()) is False
    assert hosted.state().last_error is None  # the writer's poll succeeded
    assert not isinstance(hosted.observe(), Ready)  # no stable lease: nothing confirmed this cycle


def _cause_chain(exc):
    chain = []
    while exc is not None:
        chain.append(exc)
        exc = exc.__cause__
    return chain


@pytest.mark.parametrize("failing_resolution", [1, 2])
def test_write_credential_failure_with_publisher_revokes_before_config_write_error(hosted, monkeypatch,
                                                                                failing_resolution):
    """A14 (F02, P3-01): with a publisher the failed credential revokes before the writer's error,
    which keeps its message, code and the PlaneCredentialError in its cause chain; no PATCH is sent."""
    from hermes_cli.config_backend import ConfigWriteError, Changes
    from plugins.config_backends.remote.credentials import PlaneCredentialError
    hosted.boot()
    key = hosted.backend._key(hosted.plane.home)
    order = []
    count = {"n": 0}
    real = client.bearer
    from hermes_cli.config_observer import lifecycle

    def bearer(home):
        count["n"] += 1
        if count["n"] == 1 and failing_resolution == 2:
            lifecycle.revoke_observer_home(key, cause=lifecycle.InvalidationCause.CREDENTIALS)  # forces a retry
            return real(home)
        raise PlaneCredentialError("synthetic credential refusal", retryable=False)

    monkeypatch.setattr(client, "bearer", bearer)
    real_revoke = backend_mod.RemoteBackend._observer_revoke
    monkeypatch.setattr(backend_mod.RemoteBackend, "_observer_revoke",
                        lambda self, st: order.append("revoke") or real_revoke(self, st))
    epoch = hosted.publisher.active_epoch(key)
    before = len(hosted.plane.patches())
    with pytest.raises(ConfigWriteError) as caught:
        hosted.backend.write_changes(hosted.plane.home, Changes(set={"display.personality": "x"}))
    order.append("raise")
    assert order == ["revoke", "raise"]
    assert hosted.publisher.active_epoch(key) > epoch and hosted.observe() == Unavailable(Reason.PUBLISHED_REVOKED)
    assert lifecycle.lookup(key).awaiting_confirmation
    assert caught.value.code == "config_plane_unreachable"
    assert str(caught.value) == "Remote Config write failed: synthetic credential refusal"
    assert any(isinstance(e, PlaneCredentialError) for e in _cause_chain(caught.value))
    assert len(hosted.plane.patches()) == before


def test_write_credential_failure_without_publisher_is_the_baseline(unhosted, monkeypatch):
    from hermes_cli.config_backend import ConfigWriteError, Changes
    from plugins.config_backends.remote.credentials import PlaneCredentialError
    load_user_config_effective()
    backend = remote_pkg.get_remote_backend()
    st = backend._state(unhosted.home)  # booted: from here no st.lock is taken on this path
    monkeypatch.setattr(client, "bearer", lambda home: (_ for _ in ()).throw(
        PlaneCredentialError("synthetic credential refusal", retryable=False)))
    revokes = []
    monkeypatch.setattr(backend_mod.RemoteBackend, "_observer_revoke", lambda self, s: revokes.append(s))
    acquired = []
    real_lock = st.lock

    class Probe:
        def __enter__(self):
            acquired.append(1)
            return real_lock.__enter__()

        def __exit__(self, *exc):
            return real_lock.__exit__(*exc)

        def __getattr__(self, name):
            return getattr(real_lock, name)

    st.lock = Probe()
    try:
        with pytest.raises(ConfigWriteError) as caught:
            backend.write_changes(unhosted.home, Changes(set={"display.personality": "x"}))
    finally:
        st.lock = real_lock
    assert str(caught.value) == "Remote Config write failed: synthetic credential refusal"
    assert caught.value.code == "config_plane_unreachable"
    assert type(caught.value.__cause__) is PlaneCredentialError
    assert revokes == [] and acquired == []


def test_publisher_read_failures_in_the_lease_fall_back_to_the_baseline(hosted, monkeypatch):
    """P3-02 (S2-R3): identity_bound/active_epoch failing outside _observer_call is a lease None with the
    baseline resolution, never an error to the writer."""
    hosted.boot()
    from hermes_cli.config_backend import write_config_key
    for name in ("identity_bound", "active_epoch"):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(hosted.publisher, name, lambda *a: (_ for _ in ()).throw(RuntimeError("publisher «x»")))
            resolutions = []
            real = backend_mod.RemoteBackend._bearer
            mp.setattr(backend_mod.RemoteBackend, "_bearer",
                       staticmethod(lambda home, _real=real: resolutions.append(1) or _real(home)))
            token, lease = hosted.backend._observer_request_lease(hosted.plane.home)
            assert token and lease is None and resolutions == [1]
            assert hosted.backend.poll_one(hosted.state()) is False  # the writer's poll is untouched
            write_config_key(hosted.plane.home / "config.yaml", "display.personality", f"after-{name}")


def test_auth_save_and_failed_write_revoke_before_next_observer_admission(hosted, tmp_path):
    """A14: saving the auth store a remote home depends on revokes that home before the write lands;
    an auth file no registration depends on revokes nothing."""
    from hermes_cli import auth
    from hermes_cli.config_observer import lifecycle
    hosted.boot()
    key = hosted.backend._key(hosted.plane.home)
    assert isinstance(hosted.observe(), Ready)
    unrelated = tmp_path / "elsewhere" / "auth.json"
    unrelated.parent.mkdir()
    auth._save_auth_store({"providers": {}}, target_path=unrelated)
    assert isinstance(hosted.observe(), Ready)
    seen = []
    real_save = auth._save_private_json
    auth_mod_state = {"observed": None}

    def save(path, data, **k):
        auth_mod_state["observed"] = hosted.observe()
        seen.append(path)
        return real_save(path, data, **k)

    from unittest import mock
    with mock.patch.object(auth, "_save_private_json", save):
        auth._save_auth_store({"providers": {}})
    assert seen and auth_mod_state["observed"] == Unavailable(Reason.PUBLISHED_REVOKED)
    assert lifecycle.lookup(key).awaiting_confirmation
    assert hosted.backend.poll_one(hosted.state()) is False
    assert isinstance(hosted.observe(), Ready)


def test_credential_change_detected_by_the_backend_revokes_before_confirming(hosted, monkeypatch):
    hosted.boot()
    key = hosted.backend._key(hosted.plane.home)
    epoch = hosted.publisher.active_epoch(key)
    assert hosted.backend.poll_one(hosted.state()) is False
    assert hosted.publisher.active_epoch(key) == epoch  # same credential: no revoke per poll
    monkeypatch.setattr(client, "bearer", lambda home: "rotated-token")
    hosted.backend._observer_request_lease(hosted.plane.home)
    assert hosted.publisher.active_epoch(key) == epoch + 1


# --- lock order (§7.2): instrumented ----------------------------------------------------------

class _LockGraph:
    def __init__(self) -> None:
        self.edges: set[tuple[str, str]] = set()
        self.local = threading.local()
        self.violations: list[str] = []

    def held(self) -> list[str]:
        if not hasattr(self.local, "stack"):
            self.local.stack = []
        return self.local.stack

    def acquiring(self, name: str) -> None:
        stack = self.held()
        for prior in stack:
            if prior != name:
                self.edges.add((prior, name))
        stack.append(name)

    def released(self, name: str) -> None:
        stack = self.held()
        for i in range(len(stack) - 1, -1, -1):
            if stack[i] == name:
                del stack[i]
                break

    def forbidden(self) -> list[tuple[str, str]]:
        bad = [(a, b) for a, b in self.edges if a == "published" or (a == "registry" and b != "published")]
        return sorted(bad)

    def acyclic(self) -> bool:
        graph: dict[str, set[str]] = {}
        for a, b in self.edges:
            graph.setdefault(a, set()).add(b)
        seen, stack = set(), set()

        def visit(n):
            if n in stack:
                return False
            if n in seen:
                return True
            seen.add(n)
            stack.add(n)
            ok = all(visit(m) for m in graph.get(n, ()))
            stack.discard(n)
            return ok

        return all(visit(n) for n in list(graph))


class _Tracked:
    def __init__(self, graph: _LockGraph, name: str, inner) -> None:
        self._graph, self._name, self._inner = graph, name, inner

    def acquire(self, blocking=True, timeout=-1):
        got = self._inner.acquire(blocking, timeout)
        if got:
            self._graph.acquiring(self._name)
        return got

    def release(self):
        self._graph.released(self._name)
        self._inner.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _instrument(hosted, monkeypatch) -> _LockGraph:
    from hermes_cli import auth
    from hermes_cli import config_backend as cb
    from hermes_cli.config_observer import lifecycle
    from hermes_cli.config_observer.published import _PROCESS_LAYERS
    graph = _LockGraph()
    backend = hosted.backend
    monkeypatch.setattr(backend, "_lock", _Tracked(graph, "backend", backend._lock))
    for key, lock in list(backend._fetch_locks.items()):
        backend._fetch_locks[key] = _Tracked(graph, "fetch", lock)
    for st in backend._roster():
        monkeypatch.setattr(st, "lock", _Tracked(graph, "st", st.lock))
    monkeypatch.setattr(cb, "_BOOTSTRAP_LOCK", _Tracked(graph, "bootstrap", cb._BOOTSTRAP_LOCK))
    monkeypatch.setattr(lifecycle, "_REGISTRY_LOCK", _Tracked(graph, "registry", lifecycle._REGISTRY_LOCK))
    monkeypatch.setattr(_PROCESS_LAYERS, "_lock", _Tracked(graph, "published", _PROCESS_LAYERS._lock))
    real_auth_lock = auth._auth_store_lock

    import contextlib

    @contextlib.contextmanager
    def auth_lock(*a, **k):
        with real_auth_lock(*a, **k):
            graph.acquiring("auth")
            try:
                yield
            finally:
                graph.released("auth")

    monkeypatch.setattr(auth, "_auth_store_lock", auth_lock)
    real_bearer, real_token = client.bearer, cred_mod.plane_token

    def guarded(real):
        def resolve(home):
            held = [n for n in graph.held() if n not in ("auth",)]
            if held:
                graph.violations.append(f"credential resolved holding {held}")
            return real(home)
        return resolve

    monkeypatch.setattr(client, "bearer", guarded(real_bearer))
    monkeypatch.setattr(cred_mod, "plane_token", guarded(real_token))
    return graph


def test_boot_fetch_and_cas_reread_never_resolve_credential_under_backend_locks(hosted, monkeypatch):
    """A13 (F01/P02): the S2 paths acquire locks only in the §7.2 total order (registry penultimate,
    PublishedLayers._lock last), never resolve a credential under a backend lock, and form no cycle."""
    from hermes_cli import auth
    from hermes_cli.config_backend import write_config_key
    from hermes_cli.config_observer import lifecycle
    hosted.boot()
    graph = _instrument(hosted, monkeypatch)
    sibling = _sibling(hosted.plane, "lockorder")
    hosted.backend._state(sibling)  # boot through _boot_fetch with a lease
    for st in hosted.backend._roster():
        if not isinstance(st.lock, _Tracked):
            monkeypatch.setattr(st, "lock", _Tracked(graph, "st", st.lock))
    hosted.plane.upper = {"display": {"name": "${OBS_REMOTE}", "personality": "lock-200"}}
    assert hosted.backend.poll_one(hosted.state()) is True  # poll 200
    assert hosted.backend.poll_one(hosted.state()) is False  # poll 304
    write_config_key(hosted.plane.home / "config.yaml", "display.personality", "patch-200")
    hosted.plane.profile("default")["version"] += 1
    write_config_key(hosted.plane.home / "config.yaml", "display.personality", "patch-409")
    key = hosted.backend._key(hosted.plane.home)
    epoch = hosted.publisher.active_epoch(key)
    barrier = threading.Barrier(2)

    def save_auth():
        barrier.wait(10)
        with auth._auth_store_lock():
            auth._save_auth_store({"providers": {}})

    def confirm_poll():
        barrier.wait(10)
        hosted.backend.poll_one(hosted.state())

    threads = [threading.Thread(target=save_auth), threading.Thread(target=confirm_poll)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    barrier2 = threading.Barrier(2)
    threads = [threading.Thread(target=lambda: (barrier2.wait(10), lifecycle.confirm_observer_home(key, epoch))),
               threading.Thread(target=lambda: (barrier2.wait(10), lifecycle.revoke_observer_home(
                   key, cause=lifecycle.InvalidationCause.CREDENTIALS)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert graph.violations == []
    assert graph.forbidden() == [], graph.edges
    assert graph.acyclic(), graph.edges
    assert ("st", "registry") in graph.edges and ("registry", "published") in graph.edges
    assert ("auth", "registry") in graph.edges


def test_lock_order_detector_catches_registry_under_published(hosted, monkeypatch):
    """Positive control for the instrumented order test."""
    from hermes_cli.config_observer import lifecycle
    from hermes_cli.config_observer.published import _PROCESS_LAYERS
    hosted.boot()
    graph = _instrument(hosted, monkeypatch)
    with _PROCESS_LAYERS._lock:
        with lifecycle._REGISTRY_LOCK:
            pass
    assert graph.forbidden() == [("published", "registry")]
