"""The error-path refresh single-flight guard must be cross-process, not
just in-process. Separate Hermes processes sharing ~/.qwen/subscription_credentials.json
can redeem the rotating grant concurrently; an inter-process file lock beside the
credentials (fcntl/flock on POSIX, msvcrt on Windows) serializes them, in addition to the
intra-process threading.Lock.

Token material enters the stub resolvers as variables (never literals under credential-named
dict keys) so the fixtures stay intact and greppable.
"""

import threading
import time

import pytest

from hermes_cli.auth_constants import QWEN_SUBSCRIPTION_BASE_URL


@pytest.fixture()
def sub_env(tmp_path, monkeypatch):
    path = tmp_path / ".qwen" / "subscription_credentials.json"
    monkeypatch.setattr("hermes_cli.auth._qwen_subscription_auth_path", lambda: path)
    return path


def _profile():
    from providers import get_provider_profile
    profile = get_provider_profile("qwen-subscription")
    assert profile is not None
    return profile


def test_eight_concurrent_401s_redeem_once(sub_env, monkeypatch):
    import hermes_cli.auth_qwen_subscription as aqs
    prof = _profile()
    old = "old-at"
    state = {"current": old, "mints": 0, "active": 0, "max_active": 0}
    guard = threading.Lock()
    barrier = threading.Barrier(8)

    def fake_resolve(**kw):
        if kw.get("force_refresh"):
            with guard:
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            time.sleep(0.05)  # health: allow HX013 -- the delay IS the concurrency window under test: an unserialized caller must overlap so the single-flight lock is observable
            with guard:
                state["active"] -= 1
                state["mints"] += 1
                minted = "minted-" + str(state["mints"])
                state["current"] = minted
            return {"api_key": minted, "base_url": QWEN_SUBSCRIPTION_BASE_URL}
        with guard:
            return {"api_key": state["current"], "base_url": QWEN_SUBSCRIPTION_BASE_URL}

    monkeypatch.setattr(aqs, "resolve_qwen_subscription_runtime_credentials", fake_resolve)
    results = []
    results_guard = threading.Lock()

    def worker():
        barrier.wait()
        r = prof.refresh_runtime_credentials(reason="unauthorized", rejected_token=old)
        with results_guard:
            results.append(r)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert state["max_active"] == 1
    assert state["mints"] == 1
    assert len(results) == 8
    assert all(r == ("minted-1", QWEN_SUBSCRIPTION_BASE_URL) for r in results)


@pytest.mark.platforms("posix")  # POSIX flock semantics for the simulated holder
def test_refresh_waits_for_cross_process_lock_holder(sub_env, monkeypatch):
    import fcntl

    import hermes_cli.auth_qwen_subscription as aqs
    prof = _profile()
    old = "old-at"
    state = {"mints": 0}

    def fake_resolve(**kw):
        if kw.get("force_refresh"):
            state["mints"] += 1
            minted = "minted-" + str(state["mints"])
            return {"api_key": minted, "base_url": QWEN_SUBSCRIPTION_BASE_URL}
        return {"api_key": old, "base_url": QWEN_SUBSCRIPTION_BASE_URL}

    monkeypatch.setattr(aqs, "resolve_qwen_subscription_runtime_credentials", fake_resolve)

    lock_path = sub_env.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # Simulate a second process holding the inter-process lock around its redemption.
    holder = open(lock_path, "a+b")
    fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
    done = threading.Event()
    results = []

    def worker():
        results.append(prof.refresh_runtime_credentials(reason="unauthorized", rejected_token=old))
        done.set()

    t = threading.Thread(target=worker)
    t.start()
    try:
        # While the other holder owns the lock, this process must wait, not double-redeem.
        assert not done.wait(0.4)
        assert state["mints"] == 0
    finally:
        fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
        holder.close()
    assert done.wait(10)
    t.join(timeout=10)
    assert state["mints"] == 1
    assert results[0] == ("minted-1", QWEN_SUBSCRIPTION_BASE_URL)


def test_refresh_acquires_sibling_lockfile(sub_env, monkeypatch):
    import hermes_cli.auth_qwen_subscription as aqs
    prof = _profile()
    minted = "minted-at"
    monkeypatch.setattr(
        aqs, "resolve_qwen_subscription_runtime_credentials",
        lambda **kw: {"api_key": minted, "base_url": QWEN_SUBSCRIPTION_BASE_URL})
    lock_path = sub_env.with_suffix(".lock")
    assert not lock_path.exists()
    prof.refresh_runtime_credentials(reason="unauthorized", rejected_token="other-at")
    # The redemption ran under an inter-process lockfile beside the credentials.
    assert lock_path.exists()


@pytest.mark.platforms("posix")  # POSIX mode bits; Windows uses ACLs
def test_lockfile_and_dir_are_private(sub_env, monkeypatch):
    import stat

    import hermes_cli.auth_qwen_subscription as aqs
    prof = _profile()
    minted = "minted-at"
    monkeypatch.setattr(
        aqs, "resolve_qwen_subscription_runtime_credentials",
        lambda **kw: {"api_key": minted, "base_url": QWEN_SUBSCRIPTION_BASE_URL})
    lock_path = sub_env.with_suffix(".lock")
    assert not lock_path.parent.exists()  # fresh ~/.qwen, as when signed out
    prof.refresh_runtime_credentials(reason="unauthorized", rejected_token="other-at")
    # A fresh/signed-out refresh must not leave ~/.qwen or the lock umask-readable.
    assert stat.S_IMODE(lock_path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(lock_path.stat().st_mode) == 0o600


@pytest.mark.platforms("posix")  # symlink creation semantics
def test_refresh_refuses_symlinked_lockfile(sub_env, monkeypatch, tmp_path):
    import stat

    import hermes_cli.auth_qwen_subscription as aqs
    prof = _profile()
    minted = "minted-at"
    monkeypatch.setattr(
        aqs, "resolve_qwen_subscription_runtime_credentials",
        lambda **kw: {"api_key": minted, "base_url": QWEN_SUBSCRIPTION_BASE_URL})
    lock_path = sub_env.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    victim = tmp_path / "victim.txt"
    victim.write_text("victim", encoding="utf-8")
    before = stat.S_IMODE(victim.stat().st_mode)
    lock_path.symlink_to(victim)
    # A planted symlink must not redirect the lock creation or chmod its target.
    assert prof.refresh_runtime_credentials(reason="unauthorized", rejected_token="other-at") is None
    assert lock_path.is_symlink()
    assert stat.S_IMODE(victim.stat().st_mode) == before
