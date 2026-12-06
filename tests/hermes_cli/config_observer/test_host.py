"""The observer host: owner-side capture, per-profile registrations, admission and lifecycle events.

A host captures each authorized profile's context once, outside any request, and an observation
only looks that immutable registration up: it never enters a profile scope, reads dotenv, boots a
backend or waits for a lock. Lifecycle events (credentials, env, profile removal, deployment change,
shutdown, fork) close admission through the registry lock and a new admission epoch.
"""
from __future__ import annotations

import dataclasses
import os
import select
import signal
import threading

import pytest

from hermes_cli import config_backend
from hermes_cli.config_backend import ObserverCapability, ObserverTiming
from hermes_cli.config_observer import host, lifecycle
from hermes_cli.config_observer.file import acquire_file
from hermes_cli.config_observer.inputs import ObserverContext, capture_env, capture_policy
from hermes_cli.config_observer.lifecycle import InvalidationCause
from hermes_cli.config_observer.model import Budget, DeploymentDescriptor, Ready, Reason, ScopeIdentity, Unavailable
from hermes_cli.config_observer.published import _PROCESS_LAYERS
from persistence_assembly import profile_scope
from tests.hermes_cli.config_observer.effects import EffectTrap, tree_fingerprint


@pytest.fixture(autouse=True)
def clean_host():
    host.stop_observer_host()
    yield
    host.stop_observer_host()


@pytest.fixture
def launch(tmp_path, monkeypatch):
    """A file-deployment launch home with a config referencing a process env value."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_CONFIG_BACKEND", raising=False)
    monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)
    monkeypatch.setenv("OBS_HOST_VALUE", "from-process")
    (home / "config.yaml").write_text("display:\n  name: ${OBS_HOST_VALUE}\n", encoding="utf-8")
    return home


def _observe(home):
    return host.observe_profile(profile_scope(home=home))


def test_ttl_is_derived_from_the_backend_timing():
    default = ObserverTiming(poll_seconds=300.0, jitter_upper=1.1, credential_timeout_seconds=15.0,
                             request_timeout_seconds=15.0)
    assert host.observer_ttl(default) == pytest.approx(390.0)
    assert host.observer_ttl(dataclasses.replace(default, poll_seconds=30.0)) == pytest.approx(66.0)
    assert host.observer_ttl(dataclasses.replace(default, poll_seconds=5.0)) == pytest.approx(66.0)  # clamped
    assert host.ACTIVITY_OBSERVER_BUDGET == Budget(max_bytes=262144, max_nodes=16384, max_depth=32, max_aliases=256)


def test_unregistered_profile_is_unavailable_without_any_effect(launch):
    fingerprint = tree_fingerprint(launch)
    with EffectTrap() as trap:
        outcome = _observe(launch)
    assert outcome == Unavailable(Reason.HOST_UNREGISTERED)
    assert trap.events == [] and tree_fingerprint(launch) == fingerprint


def test_registered_file_profile_is_observed_without_scope_or_effects(launch, monkeypatch):
    host.refresh_observer_profile(launch)
    import tui_gateway.launch_profile_policy as policy

    def no_scope(*_a, **_k):
        raise AssertionError("observe_profile entered a profile scope")

    monkeypatch.setattr(policy, "profile_config_scope", no_scope)
    monkeypatch.setenv("OBS_HOST_VALUE", "changed-after-capture")
    fingerprint = tree_fingerprint(launch)
    with EffectTrap() as trap:
        outcome = _observe(launch)
    assert isinstance(outcome, Ready)
    assert outcome.snapshot.document["display"]["name"] == "from-process"  # the captured view, not the live env
    assert trap.events == [] and tree_fingerprint(launch) == fingerprint


def test_context_carries_capability_and_epoch_and_refuses_mismatches(tmp_path):
    env = capture_env({}, {})
    policy = capture_policy(ignore_user_config=False, worker_document=None, budget=host.ACTIVITY_OBSERVER_BUDGET)
    scope = ScopeIdentity(home_key=str(tmp_path), profile="default")
    file_cap = ObserverCapability(kind="file", reads_files=True, known=True)
    remote_cap = ObserverCapability(kind="remote", reads_files=False, known=True)
    file_desc = DeploymentDescriptor("file", "", "")
    remote_desc = DeploymentDescriptor("remote", "https://plane.example.test/cfg", "inst-1")

    def ctx(cap, desc):
        return ObserverContext(scope=scope, deployment=desc, env=env, policy=policy, managed_dir=None,
                               budget=host.ACTIVITY_OBSERVER_BUDGET, capability=cap, admission_epoch=0)

    assert ctx(file_cap, file_desc).capability.reads_files
    for cap, desc in ((remote_cap, file_desc), (file_cap, remote_desc),
                      (remote_cap, DeploymentDescriptor("remote", "", "inst-1")),
                      (ObserverCapability(kind="remote", reads_files=True, known=True), remote_desc),
                      (ObserverCapability(kind="x-y", reads_files=False, known=False),
                       DeploymentDescriptor("x-y", "o", "i"))):
        with pytest.raises(ValueError):
            ctx(cap, desc)


def test_capability_descriptor_mismatch_refused_before_file_read(tmp_path, monkeypatch):
    """A17: a remote capability can never read files, even through a forged context."""
    good = host.capture_observer_context(
        ScopeIdentity(home_key=str(tmp_path), profile="default"), deployment_env={"HERMES_CONFIG_BACKEND": "remote"},
        descriptor=DeploymentDescriptor("remote", "https://plane.example.test/cfg", "inst-1"),
        env=capture_env({}, {}), policy=capture_policy(ignore_user_config=False, worker_document=None,
                                                      budget=host.ACTIVITY_OBSERVER_BUDGET),
        managed_dir=None, budget=host.ACTIVITY_OBSERVER_BUDGET, admission_epoch=0)
    assert good.capability == ObserverCapability(kind="remote", reads_files=False, known=True)
    forged = ObserverContext.__new__(ObserverContext)
    for field in dataclasses.fields(ObserverContext):
        object.__setattr__(forged, field.name, getattr(good, field.name))
    object.__setattr__(forged, "deployment", DeploymentDescriptor("file", "", ""))
    reads = []
    monkeypatch.setattr("hermes_cli.config_observer.file.read_layer_bytes", lambda *a, **k: reads.append(a))
    assert acquire_file(forged) == Unavailable(Reason.DEPLOYMENT_NOT_FILE, acquire_file(forged).diagnostics)
    assert reads == []
    with pytest.raises(ValueError):  # the descriptor is the backend's value, never a request's
        host.capture_observer_context(
            good.scope, deployment_env={}, descriptor=DeploymentDescriptor("remote", "x", "y"), env=good.env,
            policy=good.policy, managed_dir=None, budget=good.budget, admission_epoch=0)


def test_user_and_managed_expand_against_same_bound_secrets(launch, tmp_path, monkeypatch):
    """A19: both layers expand against one captured view of the owner's lookup."""
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("model:\n  provider: ${OBS_HOST_VALUE}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    (launch / ".env").write_text("OBS_DOTENV_ONLY=dotenv-value\n", encoding="utf-8")
    (launch / "config.yaml").write_text("display:\n  name: ${OBS_HOST_VALUE}\n  other: ${OBS_DOTENV_ONLY}\n"
                                        "  miss: ${env:OBS_NOT_SET_ANYWHERE}\n", encoding="utf-8")
    monkeypatch.delenv("OBS_NOT_SET_ANYWHERE", raising=False)
    host.refresh_observer_profile(launch)
    reg = lifecycle.lookup(profile_scope(home=launch).hermes_home_key)
    assert reg.context.env.user == reg.context.env.managed
    doc = _observe(launch).snapshot.document
    assert doc["display"]["name"] == "from-process" and doc["model"]["provider"] == "from-process"
    assert doc["display"]["other"] == "dotenv-value"
    assert doc["display"]["miss"] == "${env:OBS_NOT_SET_ANYWHERE}"


def test_env_ref_view_matches_the_owner_lookup_rules():
    from hermes_cli.config_env_refs import env_ref_view

    process = {"PATH": "/bin", "SHARED": "process", "ONLY_PROCESS": "p"}
    scoped = {"SHARED": "scoped", "ONLY_SCOPED": "s", "PATH": "scoped-path"}

    def is_global(name):
        return name == "PATH"

    launch_view = env_ref_view(process, scoped, routed=False, global_name=is_global)
    routed_view = env_ref_view(process, scoped, routed=True, global_name=is_global)
    unscoped_view = env_ref_view(process, None, routed=False, global_name=is_global)
    assert dict(launch_view) == {"PATH": "/bin", "SHARED": "scoped", "ONLY_SCOPED": "s", "ONLY_PROCESS": "p"}
    assert dict(routed_view) == {"PATH": "/bin", "SHARED": "scoped", "ONLY_SCOPED": "s"}  # a scoped miss stays a miss
    assert dict(unscoped_view) == process
    with pytest.raises(TypeError):
        launch_view["NEW"] = "x"


def test_secondary_profile_context_holds_only_its_own_secrets(launch, monkeypatch):
    from hermes_constants import get_default_hermes_root
    root = get_default_hermes_root()
    secondary = root / "profiles" / "beta"
    secondary.mkdir(parents=True)
    (launch / ".env").write_text("OBS_LAUNCH_SECRET=launch-secret\n", encoding="utf-8")
    (secondary / ".env").write_text("OBS_BETA_SECRET=beta-secret\n", encoding="utf-8")
    (secondary / "config.yaml").write_text("a: ${OBS_BETA_SECRET}\nb: ${OBS_LAUNCH_SECRET}\n", encoding="utf-8")
    host.refresh_observer_profile(launch)
    host.refresh_observer_profile(secondary)
    ctx = lifecycle.lookup(profile_scope(home=secondary).hermes_home_key).context
    assert "launch-secret" not in ctx.env.user.values()
    doc = _observe(secondary).snapshot.document
    assert doc["a"] == "beta-secret" and doc["b"] == "${OBS_LAUNCH_SECRET}"


def test_ignore_user_config_drops_the_worker_document(launch, monkeypatch):
    import agent.safe_worker_policy as worker_policy

    monkeypatch.setattr(config_backend, "user_config_ignored", lambda: True)
    monkeypatch.setattr(worker_policy, "worker_config_snapshot", lambda: {"display": {"name": "worker"}})
    host.refresh_observer_profile(launch)
    ctx = lifecycle.lookup(profile_scope(home=launch).hermes_home_key).context
    assert ctx.policy.ignore_user_config is True and ctx.policy.worker_document is None
    assert "display" not in _observe(launch).snapshot.document


def test_frozen_worker_capture_uses_only_bootstrap_material(launch, monkeypatch):
    """A03: a frozen worker's context is its bootstrap material; no scope, dotenv or hydration."""
    from hermes_cli import env_loader
    import tui_gateway.launch_profile_policy as policy
    from agent import secret_scope

    calls = []
    for module, name in ((policy, "profile_config_scope"), (env_loader, "load_hermes_dotenv"),
                         (secret_scope, "build_profile_secret_scope"), (env_loader, "_publish_live_source_values")):
        monkeypatch.setattr(module, name, lambda *a, _n=name, **k: calls.append(_n))
    host.register_frozen_worker(launch, env={"OBS_HOST_VALUE": "bootstrap"},
                                worker_document={"display": {"name": "${OBS_HOST_VALUE}"}})
    assert calls == []
    assert _observe(launch).snapshot.document["display"]["name"] == "bootstrap"


def test_failed_profile_capture_does_not_abort_other_lifespans(launch, monkeypatch):
    """A03: a capture failure (including ConfigBackendUnavailable) marks only that profile."""
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_constants import get_default_hermes_root
    root = get_default_hermes_root()
    homes = [launch]
    for name in ("alpha", "beta"):
        (root / "profiles" / name).mkdir(parents=True)
        homes.append(root / "profiles" / name)
    real = host._capture_context
    failures = {homes[1]: ConfigBackendUnavailable("boot refused"), homes[2]: RuntimeError("scope failed")}

    def capture(home, *args, **kwargs):
        if home in failures:
            raise failures[home]
        return real(home, *args, **kwargs)

    monkeypatch.setattr(host, "_capture_context", capture)
    host.start_observer_host(None, profile_homes=homes)
    assert isinstance(_observe(launch), Ready)
    for failed in homes[1:]:
        assert _observe(failed) == Unavailable(Reason.INPUTS_CHANGED)
    failures[homes[1]] = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        host.refresh_observer_profile(homes[1])


def test_profile_removal_and_rename_never_reuse_old_registration(launch):
    """A15 (lifecycle level): removal closes admission; a new registration starts a new epoch."""
    host.refresh_observer_profile(launch)
    key = profile_scope(home=launch).hermes_home_key
    first = lifecycle.lookup(key)
    lifecycle.revoke_observer_home(key, cause=InvalidationCause.PROFILE_REMOVED)
    assert _observe(launch) == Unavailable(Reason.HOST_UNREGISTERED)
    assert not lifecycle.confirm_observer_home(key, _PROCESS_LAYERS.epoch(("file", key)))  # confirmation never reopens
    host.refresh_observer_profile(launch)
    again = lifecycle.lookup(key)
    assert again.context.admission_epoch > first.context.admission_epoch
    assert isinstance(_observe(launch), Ready)


def test_env_change_requires_a_new_capture(launch, monkeypatch):
    host.refresh_observer_profile(launch)
    key = profile_scope(home=launch).hermes_home_key
    lifecycle.revoke_observer_home(key, cause=InvalidationCause.ENV)
    assert _observe(launch) == Unavailable(Reason.INPUTS_CHANGED)
    assert not lifecycle.confirm_observer_home(key, _PROCESS_LAYERS.epoch(("file", key)))
    monkeypatch.setenv("OBS_HOST_VALUE", "recaptured")
    host.refresh_observer_profile(launch)
    assert _observe(launch).snapshot.document["display"]["name"] == "recaptured"


def test_observation_crossing_a_revoke_is_refused(launch, monkeypatch):
    host.refresh_observer_profile(launch)
    key = profile_scope(home=launch).hermes_home_key
    from hermes_cli.config_observer import host as host_mod
    real = host_mod.acquire_file

    def racing(ctx):
        outcome = real(ctx)
        lifecycle.revoke_observer_home(key, cause=InvalidationCause.ENV)  # an owner event mid-acquisition
        return outcome

    monkeypatch.setattr(host_mod, "acquire_file", racing)
    assert _observe(launch) == Unavailable(Reason.INPUTS_CHANGED)


def test_owner_env_mutation_brackets_and_recaptures(launch, monkeypatch):
    host.start_observer_host(None, profile_homes=[launch])
    key = profile_scope(home=launch).hermes_home_key
    with lifecycle.owner_mutation(launch):
        assert _observe(launch) == Unavailable(Reason.INPUTS_CHANGED)
        with lifecycle.owner_mutation(launch):  # nested: only the outermost success republishes
            monkeypatch.setenv("OBS_HOST_VALUE", "mid-update")
        assert _observe(launch) == Unavailable(Reason.INPUTS_CHANGED)
    assert _observe(launch).snapshot.document["display"]["name"] == "mid-update"
    with pytest.raises(RuntimeError):
        with lifecycle.owner_mutation(launch):
            raise RuntimeError("owner failed")
    assert _observe(launch) == Unavailable(Reason.INPUTS_CHANGED)
    assert lifecycle.lookup(key).needs_capture


def test_deployment_change_requires_restart_not_relabelled_old_state(launch, monkeypatch):
    """A16: a deployment change after registration closes every admission until a new process."""
    host.start_observer_host(None, profile_homes=[launch])
    assert isinstance(_observe(launch), Ready)

    class Publishing:
        name = "remote"

        def __init__(self):
            self.attached = []

        def attach_observer_publisher(self, publisher):
            self.attached.append(publisher)

        def observer_timing(self):
            return ObserverTiming(300.0, 1.1, 15.0, 15.0)

        def observer_deployment(self):
            return DeploymentDescriptor("remote", "https://plane.example.test/cfg", "inst-1")

        def observer_booted_homes(self):
            return frozenset()

        def complete_observer_profiles(self):
            return None

    backend = Publishing()
    host.prepare_backend_observer(backend, deployment_env={"HERMES_CONFIG_BACKEND": "remote", "U": "a"})
    host.prepare_backend_observer(backend, deployment_env={"HERMES_CONFIG_BACKEND": "remote", "U": "a"})
    assert len(backend.attached) == 1  # idempotent per backend + pid + deployment
    host.prepare_backend_observer(backend, deployment_env={"HERMES_CONFIG_BACKEND": "remote", "U": "b"})
    assert len(backend.attached) == 1  # never re-labelled
    assert _observe(launch) == Unavailable(Reason.RESTART_REQUIRED)
    host.refresh_observer_profile(launch)
    assert _observe(launch) == Unavailable(Reason.RESTART_REQUIRED)


def test_observer_admission_is_nonblocking_and_bounded(launch, monkeypatch):
    """A22: two evaluations at most; a third is refused at once, never queued."""
    host.refresh_observer_profile(launch)
    entered, release = threading.Barrier(3), threading.Event()
    from hermes_cli.config_observer import host as host_mod
    real = host_mod.acquire_file

    def slow(ctx):
        if not release.is_set():
            entered.wait(10)
            release.wait(10)
        return real(ctx)

    monkeypatch.setattr(host_mod, "acquire_file", slow)
    results = []
    workers = [threading.Thread(target=lambda: results.append(_observe(launch))) for _ in range(2)]
    for w in workers:
        w.start()
    entered.wait(10)
    started = threading.Event()
    third = []

    def late():
        started.set()
        third.append(_observe(launch))

    t = threading.Thread(target=late)
    t.start()
    t.join(5)
    assert started.is_set() and not t.is_alive()
    assert third == [Unavailable(Reason.OBSERVER_BUSY)]
    release.set()
    for w in workers:
        w.join(10)
    assert all(isinstance(r, Ready) for r in results)
    assert isinstance(_observe(launch), Ready)  # released in finally: capacity is back


@pytest.mark.platforms("posix")
def test_separate_process_does_not_inherit_host_registration(launch):
    """A03: a forked child starts cold, with fresh registry lock and admission semaphore."""
    host.refresh_observer_profile(launch)
    assert isinstance(_observe(launch), Ready)
    read_end, write_end = os.pipe()
    with lifecycle._REGISTRY_LOCK:  # held across fork by a parent thread
        assert host._ADMISSION.acquire(blocking=False) and host._ADMISSION.acquire(blocking=False)
        pid = os.fork()  # windows-footgun: ok — test gated by platforms("posix")
        if pid == 0:
            try:
                signal.alarm(10)
                answer = [_observe(launch).reason.value]
                host.refresh_observer_profile(launch)  # its own startup: registry lock and semaphore are new
                outcome = _observe(launch)
                answer.append("READY" if isinstance(outcome, Ready) else outcome.reason.value)
                os.write(write_end, ",".join(answer).encode())
            finally:
                os._exit(0)
        host._ADMISSION.release()
        host._ADMISSION.release()
    os.close(write_end)
    ready, _, _ = select.select([read_end], [], [], 30)
    answer = os.read(read_end, 128).decode() if ready else ""
    os.close(read_end)
    os.waitpid(pid, 0)
    assert answer == f"{Reason.HOST_UNREGISTERED.value},READY"


def test_shutdown_revokes_every_registration(launch):
    host.start_observer_host(None, profile_homes=[launch])
    assert isinstance(_observe(launch), Ready)
    host.stop_observer_host()
    assert _observe(launch) == Unavailable(Reason.HOST_UNREGISTERED)
    assert lifecycle.registrations() == {}
