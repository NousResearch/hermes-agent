"""Unit tests for scripts/docker_rebootstrap_nous_session.py.

The boot-time re-seed is the load-bearing "does not clobber a healthy session"
guard: it may overwrite the on-disk Nous provider entry when that entry is
provably terminal (quarantine marker + no usable tokens), or when an
orchestrator seed is demonstrably newer. Older/incomparable seeds must no-op.
These are pure-stdlib tmp_path tests (no container build).
"""
from __future__ import annotations

import importlib.util
import os
import json
from pathlib import Path

import pytest

# Import the stdlib-only boot helper by path (it lives under scripts/, not an
# installed package) — mirrors the repo's other scripts/-helper tests.
_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "docker_rebootstrap_nous_session.py"
_spec = importlib.util.spec_from_file_location("docker_rebootstrap_nous_session", _SCRIPT)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _terminal_nous_state():
    """On-disk shape after a terminal quarantine: tokens cleared, marker set."""
    return {
        "portal_base_url": "https://portal.example.com",
        "client_id": "hermes-cli-vps",
        "last_auth_error": {
            "provider": "nous",
            "code": "invalid_grant",
            "relogin_required": True,
        },
    }


def _healthy_nous_state():
    return {
        "portal_base_url": "https://portal.example.com",
        "client_id": "hermes-cli-vps",
        "access_token": "live-at",
        "refresh_token": "live-rt",
    }


def _write_auth(tmp_path: Path, providers: dict) -> str:
    p = tmp_path / "auth.json"
    p.write_text(json.dumps({"version": 1, "providers": providers}))
    return str(p)


_FRESH_SEED = json.dumps({
    "version": 1,
    "providers": {
        "nous": {
            "portal_base_url": "https://portal.example.com",
            "client_id": "hermes-cli-vps",
            "access_token": "FRESH-at",
            "refresh_token": "FRESH-rt",
        }
    },
})


@pytest.mark.platforms("posix")  # a reseed takes the store lock, which is flock
def test_reseeds_terminal_entry(tmp_path):
    """Terminal on-disk entry + valid seed → providers.nous replaced."""
    auth = _write_auth(tmp_path, {"nous": _terminal_nous_state()})
    result = mod.reseed_if_terminal(auth, _FRESH_SEED)
    assert result == "reseeded"
    store = json.loads(Path(auth).read_text())
    assert store["providers"]["nous"]["refresh_token"] == "FRESH-rt"
    assert "last_auth_error" not in store["providers"]["nous"]


def test_does_not_clobber_healthy_entry(tmp_path):
    """LOAD-BEARING: a healthy (live-token) entry must never be overwritten."""
    auth = _write_auth(tmp_path, {"nous": _healthy_nous_state()})
    result = mod.reseed_if_terminal(auth, _FRESH_SEED)
    assert result == "not_terminal"
    store = json.loads(Path(auth).read_text())
    # Untouched — still the live tokens, not the seed.
    assert store["providers"]["nous"]["refresh_token"] == "live-rt"


def test_marker_but_live_token_is_not_terminal(tmp_path):
    """Stale marker + a live token present → NOT terminal (don't clobber)."""
    state = _terminal_nous_state()
    state["refresh_token"] = "somehow-live"
    auth = _write_auth(tmp_path, {"nous": state})
    assert mod.reseed_if_terminal(auth, _FRESH_SEED) == "not_terminal"


def test_timezone_less_local_timestamp_is_incomparable(tmp_path):
    auth = _write_auth(tmp_path, {"nous": {
        **_healthy_nous_state(),
        "obtained_at": "2026-07-14T19:00:00",
    }})
    seed = json.dumps({
        "providers": {
            "nous": {
                "client_id": "hermes-cli-vps",
                "access_token": "FRESH-at",
                "refresh_token": "FRESH-rt",
                "obtained_at": "2026-07-14T19:05:00Z",
            }
        },
    })

    assert mod.reseed_if_terminal(auth, seed) == "not_terminal"


def test_terminal_entry_missing_marker_is_not_terminal(tmp_path):
    """No last_auth_error at all (e.g. a merely-expired but not-quarantined
    entry) → not terminal, no re-seed."""
    auth = _write_auth(tmp_path, {"nous": {"client_id": "hermes-cli-vps"}})
    assert mod.reseed_if_terminal(auth, _FRESH_SEED) == "not_terminal"


@pytest.mark.platforms("posix")  # a reseed takes the store lock, which is flock
def test_stale_temp_from_a_killed_prior_run_does_not_block_reseed(tmp_path):
    """Boot-hook PIDs repeat inside a container: a temp left by a SIGKILL'd run must never make
    the next re-seed fail (main() swallows the exception, so the recovery path would be dead)."""
    home = tmp_path / "home"
    home.mkdir()
    auth = _write_auth(home, {"nous": _terminal_nous_state()})
    stale = Path(f"{auth}.rebootstrap.{os.getpid()}.tmp")
    stale.write_text("{torn", encoding="utf-8")

    assert mod.reseed_if_terminal(auth, _FRESH_SEED) == "reseeded"
    store = json.loads(Path(auth).read_text())
    assert store["providers"]["nous"]["refresh_token"] == "FRESH-rt"
    # auth.lock is the store's lock file, which every locked writer leaves in place (not a temp).
    assert sorted(p.name for p in home.iterdir()) == sorted(["auth.json", "auth.lock", stale.name]), "no new temp survives"


# ---------------------------------------------------------------------------
# auth.json is a shared credential store — the re-seed is one locked transaction
# ---------------------------------------------------------------------------


def test_declines_while_another_process_holds_the_auth_store_lock(tmp_path, monkeypatch):
    """The gateway rotates refresh tokens through hermes_cli.auth under auth.lock. An unlocked
    read-modify-replace here reverts a rotation that landed after our read, so a re-seed that
    cannot take the lock must decline and leave auth.json exactly as it found it."""
    # Per-test, not module level: the rest of this file is platform-independent and must keep
    # running where fcntl is absent (repo convention — tests/tools/test_file_sync_back.py).
    fcntl = pytest.importorskip("fcntl")

    monkeypatch.setattr(mod, "LOCK_TIMEOUT_SECONDS", 0.2)
    auth = _write_auth(tmp_path, {"nous": _terminal_nous_state()})
    before = Path(auth).read_text()

    # flock is per open file description, so a second descriptor conflicts even in-process.
    held = os.open(str(Path(auth).with_suffix(".lock")), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = mod.reseed_if_terminal(auth, _FRESH_SEED)
    finally:
        fcntl.flock(held, fcntl.LOCK_UN)
        os.close(held)

    assert result == "lock_unavailable"
    assert Path(auth).read_text() == before


@pytest.mark.platforms("posix")  # a reseed takes the store lock, which is flock
def test_existing_lock_uncontended_still_reseeds(tmp_path):
    """A store some Hermes process already locked keeps its auth.lock; with nobody holding it the
    re-seed takes it and proceeds."""
    auth = _write_auth(tmp_path, {"nous": _terminal_nous_state()})
    Path(auth).with_suffix(".lock").write_text("")
    assert mod.reseed_if_terminal(auth, _FRESH_SEED) == "reseeded"
    assert json.loads(Path(auth).read_text())["providers"]["nous"]["refresh_token"] == "FRESH-rt"


def test_declines_against_the_real_hermes_cli_auth_lock(tmp_path, monkeypatch):
    """The interop contract proved from BOTH sides.

    The other tests hold a raw ``flock`` on the path this module chose, which pins the path and
    the primitive but not that ``hermes_cli.auth`` still uses them. Here the lock is taken by the
    real ``_auth_store_lock`` — so if auth.py ever changes its lock file or primitive, the two
    writers stop excluding each other and this test fails, which is the whole point of the fix.

    Imported inside the test: the module under test is stdlib-only by design and this file loads
    it by path, so the package import must not become a module-level requirement.
    """
    auth_mod = pytest.importorskip("hermes_cli.auth")
    pytest.importorskip("fcntl")

    monkeypatch.setattr(mod, "LOCK_TIMEOUT_SECONDS", 0.2)
    auth = _write_auth(tmp_path, {"nous": _terminal_nous_state()})
    before = Path(auth).read_text()

    with auth_mod._auth_store_lock(target_path=Path(auth)):
        result = mod.reseed_if_terminal(auth, _FRESH_SEED)

    assert result == "lock_unavailable"
    assert Path(auth).read_text() == before


@pytest.mark.platforms("posix")  # a reseed takes the store lock, which is flock
def test_uncontended_reseed_is_unchanged(tmp_path):
    """The lock must not change the feature: with nothing holding it, a terminal entry is
    still replaced."""
    auth = _write_auth(tmp_path, {"nous": _terminal_nous_state()})
    assert mod.reseed_if_terminal(auth, _FRESH_SEED) == "reseeded"
    store = json.loads(Path(auth).read_text())
    assert store["providers"]["nous"]["refresh_token"] == "FRESH-rt"


# The re-seed child stops right before its os.replace until the parent drops a "go" file; the writer
# child is a real hermes_cli.auth load-modify-save under _auth_store_lock.
_PAUSED_RESEED = """
import importlib.util, os, sys
from tests.waiting import wait_until
spec = importlib.util.spec_from_file_location("rb", sys.argv[1])
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
real_replace = os.replace
def paused_replace(src, dst):
    open(sys.argv[3] + ".ready", "w").close()
    wait_until(lambda: os.path.exists(sys.argv[3] + ".go"), timeout=20, what="parent's go file")
    real_replace(src, dst)
os.replace = paused_replace
print(rb.reseed_if_terminal(sys.argv[2], os.environ["SEED"]))
"""

_HERMES_WRITER = """
from hermes_cli import auth
with auth._auth_store_lock():
    store = auth._load_auth_store()
    store["providers"]["other"] = {"api_key": "writer-row"}
    auth._save_auth_store(store)
print("committed")
"""


@pytest.mark.platforms("posix")  # the lock primitive under test is flock
def test_first_writer_race_keeps_the_concurrent_hermes_write(tmp_path):
    """No auth.lock exists yet (nothing has locked this store). The re-seed must still create and take
    the store lock before reading: a Hermes writer that commits between the re-seed's read and its
    replace must either wait for it or be read by it, never have its row erased."""
    import subprocess
    import sys

    from tests.waiting import wait_until

    home = tmp_path / "home"
    home.mkdir()
    auth = _write_auth(home, {"nous": _terminal_nous_state()})
    assert not (home / "auth.lock").exists()
    sync = str(tmp_path / "sync")
    env = {k: v for k, v in os.environ.items() if not k.startswith("HERMES_")}
    env.update(HERMES_HOME=str(home), SEED=_FRESH_SEED, PYTHONPATH=str(_SCRIPT.parents[1]))

    reseed = subprocess.Popen(
        [sys.executable, "-c", _PAUSED_RESEED, str(_SCRIPT), auth, sync],
        env=env, stdout=subprocess.PIPE, text=True)
    wait_until(lambda: os.path.exists(sync + ".ready") or reseed.poll() is not None, timeout=20,
               what="re-seed reaching its replace")
    assert reseed.poll() is None, "re-seed exited before its replace"
    writer = subprocess.Popen([sys.executable, "-c", _HERMES_WRITER], env=env, stdout=subprocess.PIPE, text=True)
    try:
        writer.wait(timeout=3)  # unlocked re-seed: the writer commits now; locked: it waits on us
    except subprocess.TimeoutExpired:
        pass
    Path(sync + ".go").touch()
    reseed_out, _ = reseed.communicate(timeout=30)
    writer_out, _ = writer.communicate(timeout=30)

    assert reseed_out.strip() == "reseeded"
    assert writer_out.strip() == "committed"
    providers = json.loads(Path(auth).read_text())["providers"]
    assert providers.get("other") == {"api_key": "writer-row"}, "the re-seed erased a concurrent commit"
    assert providers["nous"]["refresh_token"] == "FRESH-rt"


@pytest.mark.platforms("posix")  # file mode bits; root bypasses them
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root opens any file")
def test_read_only_existing_lock_is_still_taken(tmp_path, monkeypatch):
    """A lock file this user cannot write (created by another account sharing the store) is still the
    agreed lock: the re-seed takes it and proceeds, and a holder of it still excludes the re-seed."""
    fcntl = pytest.importorskip("fcntl")
    monkeypatch.setattr(mod, "LOCK_TIMEOUT_SECONDS", 0.2)
    auth = _write_auth(tmp_path, {"nous": _terminal_nous_state()})
    lock = Path(auth).with_suffix(".lock")
    lock.write_text(" ")
    lock.chmod(0o444)
    held = os.open(str(lock), os.O_RDONLY)
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert mod.reseed_if_terminal(auth, _FRESH_SEED) == "lock_unavailable"
    finally:
        os.close(held)
    assert mod.reseed_if_terminal(auth, _FRESH_SEED) == "reseeded"


def _symlinked_homes(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    store = Path(_write_auth(shared, {"nous": _terminal_nous_state()}))
    homes = []
    for name in ("home-a", "home-b"):
        home = tmp_path / name
        home.mkdir()
        (home / "auth.json").symlink_to(store)
        homes.append(home / "auth.json")
    return store, homes


@pytest.mark.platforms("posix")  # a reseed takes the store lock, which is flock
def test_symlinked_home_reseed_writes_the_shared_store_and_keeps_the_link(tmp_path):
    store, (_, link) = _symlinked_homes(tmp_path)
    assert mod.reseed_if_terminal(str(link), _FRESH_SEED) == "reseeded"
    assert link.is_symlink(), "replacing the link would detach this home from the shared store"
    assert json.loads(store.read_text())["providers"]["nous"]["refresh_token"] == "FRESH-rt"


def test_symlinked_home_takes_the_lock_another_home_holds(tmp_path, monkeypatch):
    """hermes_cli locks beside the symlink target (auth_store_paths.store_lock_path), so a re-seed
    in one home must wait on a transaction another home sharing the store is running."""
    auth_mod = pytest.importorskip("hermes_cli.auth")
    pytest.importorskip("fcntl")
    monkeypatch.setattr(mod, "LOCK_TIMEOUT_SECONDS", 0.2)
    store, (home_a, home_b) = _symlinked_homes(tmp_path)
    before = store.read_text()
    with auth_mod._auth_store_lock(target_path=home_a):
        result = mod.reseed_if_terminal(str(home_b), _FRESH_SEED)
    assert result == "lock_unavailable"
    assert store.read_text() == before
