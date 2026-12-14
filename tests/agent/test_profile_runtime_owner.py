"""Tests for Profile owner, ProfileState lifecycle classification, and carry() (#151791 Step 11)."""

from __future__ import annotations

from contextvars import ContextVar
import threading
from pathlib import Path

import pytest

import hermes_constants
from agent.daemon_pool import DaemonThreadPoolExecutor
from agent.runtime_scope import Profile, bind_profile_scope, carry
from hermes_cli.home_layout import HomeLayout, ProfileState
from hermes_cli.secret_snapshot import Layer, ProfileSecretSnapshot
from hermes_scope import Principal, Scope, ScopeSwitchRefused, push_state


def test_profile_state_covers_all_six_states_and_matches_hermes_constants(tmp_path):
    """HomeLayout.profile_state() classifies every lifecycle state and matches hermes_constants predicates."""
    root = tmp_path / ".hermes"
    assert HomeLayout.for_home(root).profile_state() is ProfileState.ABSENT
    root.mkdir()
    assert HomeLayout.for_home(root).profile_state() is ProfileState.LIVE

    work = HomeLayout.for_profile("work", root=root)
    assert work.profile_state() is ProfileState.ABSENT
    assert not hermes_constants.named_profile_is_live(work.home)

    # Marker-less dir -> SHELL
    work.home.mkdir(parents=True)
    assert work.profile_state() is ProfileState.SHELL
    assert not hermes_constants.named_profile_is_live(work.home)

    # Identity marker -> LIVE
    (work.home / "config.yaml").write_text("model: test\n", encoding="utf-8")
    assert work.profile_state() is ProfileState.LIVE
    assert hermes_constants.named_profile_is_live(work.home)

    # Tombstone with incomplete marker + dir -> DELETE_INCOMPLETE
    hermes_constants.mark_named_profile_deleted(work.home, incomplete=True)
    assert work.profile_state() is ProfileState.DELETE_INCOMPLETE
    assert hermes_constants.named_profile_delete_incomplete(work.home)

    # Finished tombstone + empty stale dir -> RETIRED_SHELL
    (work.home / "config.yaml").unlink()
    hermes_constants.mark_named_profile_deleted(work.home, incomplete=False)
    assert work.profile_state() is ProfileState.RETIRED_SHELL
    assert not hermes_constants.named_profile_delete_incomplete(work.home)
    assert hermes_constants.named_profile_is_deleted(work.home)

    # Finished tombstone + dir removed -> RETIRED
    work.home.rmdir()
    assert work.profile_state() is ProfileState.RETIRED
    assert hermes_constants.named_profile_is_deleted(work.home)

    # Unmarked non-.hermes root: empty profile dir is still SHELL, never LIVE.
    custom_root = tmp_path / "custom-install"
    custom_work = Profile.for_name("work", root=custom_root)
    custom_work.home.mkdir(parents=True)
    assert custom_work.state() is ProfileState.SHELL
    assert custom_work.is_live() is False
    assert HomeLayout.for_home(custom_work.home).profile_state() is ProfileState.SHELL


def test_profile_owner_composes_layout_config_secrets_and_bind(tmp_path, monkeypatch):
    """Profile unifies HomeLayout, ConfigStore, ProfileSecretSnapshot, and runtime binding."""
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))

    work = Profile.for_name("WORK", root=root)
    assert work.name == "work"
    assert work.home == root / "profiles" / "work"
    assert work.state() is ProfileState.ABSENT
    assert work.is_live() is False

    work.home.mkdir(parents=True)
    work.layout.config_file.write_text("display:\n  skin: noir\n", encoding="utf-8")
    work.layout.env_file.write_text("MY_PROFILE_SECRET=work-only-token\n", encoding="utf-8")

    assert work.state() is ProfileState.LIVE
    assert work.is_live() is True
    assert work.config.read()["display"]["skin"] == "noir"
    work.config.set_key("display.skin", "slate")
    assert work.config.read()["display"]["skin"] == "slate"

    snap = work.secrets(process_home=False)
    assert isinstance(snap, ProfileSecretSnapshot)
    assert snap.values["MY_PROFILE_SECRET"] == "work-only-token"
    assert snap.provenance["MY_PROFILE_SECRET"] is Layer.PROFILE_DOTENV

    # Unbound Profile.current() returns the ambient default home; inside work.bind(), returns work.
    assert Profile.current().home == root
    with work.bind(hydrate_secrets=False) as bound_scope:
        assert bound_scope == work.scope()
        cur = Profile.current()
        assert cur.name == "work"
        assert cur.home == work.home
        assert hermes_constants.get_hermes_home() == work.home
    assert Profile.current().home == root


def test_profile_current_refuses_inside_hosted_scope():
    """Hosted scopes have no local directory; Profile.current() fails closed with ScopeSwitchRefused."""
    hosted = Scope(
        "tenant-1",
        "agent-1",
        Principal("user-1"),
        owner=Principal("user-1"),
        can_administer=True,
    )
    with push_state(scope=hosted, home=None, secrets=None, terminal=None):
        with pytest.raises(ScopeSwitchRefused):
            Profile.current()


def test_carry_propagates_bound_profile_across_threads_and_reused_calls(tmp_path, monkeypatch):
    """carry(fn) preserves bound profile across threads, pools, and repeated invocations cleanly."""
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    work_home = root / "profiles" / "work"
    work_home.mkdir(parents=True)
    (work_home / "config.yaml").write_text("_config_version: 59\n", encoding="utf-8")

    with bind_profile_scope(work_home, hydrate_secrets=False):
        wrapped = carry(lambda tag: (tag, hermes_constants.get_hermes_home(), Profile.current().name))

    # Outside the bind, invoking wrapped() on a raw Thread AND repeatedly still sees work_home.
    seen: list[tuple[str, Path, str]] = []
    t = threading.Thread(target=lambda: seen.append(wrapped("thread")))
    t.start()
    t.join(timeout=5.0)
    seen.append(wrapped("repeat"))

    assert seen == [
        ("thread", work_home, "work"),
        ("repeat", work_home, "work"),
    ]

    # DaemonThreadPoolExecutor.submit uses carry() so worker threads see the caller's profile.
    with DaemonThreadPoolExecutor(max_workers=1) as pool:
        with bind_profile_scope(work_home, hydrate_secrets=False):
            fut = pool.submit(lambda: (hermes_constants.get_hermes_home(), Profile.current().name))
        assert fut.result(timeout=5.0) == (work_home, "work")


def test_carry_supports_concurrent_overlapping_calls_with_isolated_contextvars():
    """Concurrent calls to the same carry() wrapper overlap cleanly and never leak ContextVar mutations."""
    marker: ContextVar[str] = ContextVar("carry_isolation_marker", default="default")
    tok = marker.set("captured")
    entered = [threading.Event(), threading.Event()]
    release = threading.Event()
    observed: dict[int, tuple[str, str]] = {}
    errors: list[BaseException] = []

    def worker(slot: int) -> None:
        before = marker.get()
        marker.set(f"mutated-{slot}")
        entered[slot].set()
        assert release.wait(timeout=5.0)
        observed[slot] = (before, marker.get())

    try:
        wrapped = carry(worker)
    finally:
        marker.reset(tok)

    def run_slot(slot: int) -> None:
        try:
            wrapped(slot)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run_slot, args=(i,)) for i in (0, 1)]
    for t in threads:
        t.start()
    try:
        assert entered[0].wait(timeout=5.0) and entered[1].wait(timeout=5.0)
    finally:
        release.set()
        for t in threads:
            t.join(timeout=5.0)

    assert errors == []
    assert observed == {0: ("captured", "mutated-0"), 1: ("captured", "mutated-1")}
    # A subsequent invocation still sees the originally captured value, not a prior call's mutation.
    wrapped(0)
    assert observed[0] == ("captured", "mutated-0")
