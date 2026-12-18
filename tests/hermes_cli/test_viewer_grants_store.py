"""The signed-in device list on disk: shared by real processes, failing closed, kept while tokens live.

Several processes (a dashboard beside the gateway) change one home's ``viewer-grants.json`` at once;
none may lose another's sign-in or revocation. A revocation that cannot be saved is not reported
done, and a list that cannot be read refuses rather than guesses. A revoked device whose password
login was issued a 120-day token stays refused for those 120 days, and an IdP handing back the same
refresh token keeps that token linked to its device.
"""
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.waiting import wait_until

REPO = Path(__file__).resolve().parents[2]
DAY = 24 * 60 * 60

_WORKER = r"""
import json, sys, time
from pathlib import Path
from types import SimpleNamespace
from hermes_cli.dashboard_auth import viewer_grants as vg

home, name, count, go, extra = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
conn = SimpleNamespace(state=SimpleNamespace(webapp_home=home))
(go.parent / f"ready-{name}").touch()
deadline = time.monotonic() + 60
while not go.exists() and time.monotonic() < deadline:
    time.sleep(0.002)
ids = []
for i in range(count):
    session = SimpleNamespace(provider="synthetic", access_token=f"{name}-at-{i}", refresh_token=f"{name}-rt-{i}",
                              email=f"{name}@example.invalid", display_name="", user_id=name, expires_at=0)
    ids.append(vg.issue(conn, session, kind="native-app"))
    if i % 2:
        assert vg.revoke(conn, ids[-1]) is not None
    if i == count // 2 and extra:
        assert vg.revoke(conn, extra) is not None
print(json.dumps(ids))
"""


@pytest.fixture
def vg():
    from hermes_cli.dashboard_auth import viewer_grants
    viewer_grants._reset_for_tests()
    yield viewer_grants
    viewer_grants._reset_for_tests()


def _conn(home):
    return SimpleNamespace(state=SimpleNamespace(webapp_home=home))


def _session(at, rt, provider="synthetic", expires_at=0):
    return SimpleNamespace(provider=provider, access_token=at, refresh_token=rt, email="",
                           display_name="viewer", user_id="viewer", expires_at=expires_at)


def test_concurrent_processes_lose_no_grant_or_revocation(vg, tmp_path):
    """Six real processes issue and revoke grants in one home at once; one of them revokes a grant
    this process holds in memory. Afterwards every grant and every revocation is on disk, and this
    process sees the other's revocation without restarting."""
    home, go = tmp_path / "home", tmp_path / "go"
    conn = _conn(home)
    held = vg.issue(conn, _session("parent-at", "parent-rt"), kind="browser")
    workers, count = 6, 16
    env = {k: v for k, v in os.environ.items() if k not in ("HERMES_HOME", "PYTHONPATH")}
    env.update(HOME=str(tmp_path / "user"), HERMES_HOME=str(tmp_path / "hermes"), PYTHONPATH=str(REPO))
    procs = [subprocess.Popen([sys.executable, "-c", _WORKER, str(home), f"w{n}", str(count), str(go),
                               held if n == 0 else ""], cwd=str(REPO), env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8")
             for n in range(workers)]
    wait_until(lambda: all((tmp_path / f"ready-w{n}").exists() for n in range(workers)), timeout=60,
               what="every worker imported and waiting at the line")
    go.touch()  # all start changing the one file at once
    issued = []
    for proc in procs:
        out, err = proc.communicate(timeout=120)
        assert proc.returncode == 0, err
        issued += json.loads(out)

    assert vg.refused(conn, "parent-rt")  # revoked by a worker, seen here with no restart
    vg._reset_for_tests()  # what a fresh process reads
    rows = {r["id"]: r["revoked"] for r in vg.inventory(conn)}
    assert len(issued) == workers * count and set(issued) | {held} == set(rows)
    assert rows[held] is True
    for n in range(workers):
        for i in range(count):
            assert vg.refused(conn, f"w{n}-at-{i}") is bool(i % 2), (n, i)


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="needs POSIX directory permissions that bind the caller")
def test_full_inventory_preserves_live_devices_and_allows_refresh_and_revoke(vg, tmp_path, monkeypatch):
    monkeypatch.setattr(vg, "_MAX_GRANTS", 1)
    conn = _conn(tmp_path)
    first = vg.issue(conn, _session("at-1", "rt-1"), kind="browser")
    with pytest.raises(vg.PersistenceError, match="full"):
        vg.issue(conn, _session("at-2", "rt-2"), kind="browser")
    with pytest.raises(vg.PersistenceError, match="full"):
        vg.rotate(conn, "legacy", _session("at-3", "rt-3"))
    assert vg.rotate(conn, "rt-1", _session("at-4", "rt-4"))
    vg._reset_for_tests()
    assert vg.grant_of(conn, "at-4") == first
    vg.revoke(conn, first)
    assert vg.refused(conn, "at-1") and vg.refused(conn, "at-4")
    assert vg.issue(conn, _session("at-2", "rt-2"), kind="browser")


def test_a_revoke_that_cannot_be_saved_is_not_reported_done(vg, tmp_path):
    """The revoke route answers 503, not ok, when the list cannot be written; this process refuses
    the device meanwhile, the file still says what it said, and a retry once writable saves it. A
    list that cannot be read refuses every device token and is never written over."""
    from fastapi import HTTPException

    from hermes_cli.web_routers.webapp_access import revoke_webapp_access_viewer

    home = tmp_path / "home"
    conn = _conn(home)
    request = SimpleNamespace(scope={"app": conn})
    gid = vg.issue(conn, _session("at-1", "rt-1"), kind="native-app")
    store_dir = (home / vg.STORE_PATH).parent
    store_dir.chmod(0o500)
    try:
        with pytest.raises(HTTPException) as refused:
            asyncio.run(revoke_webapp_access_viewer(gid, request))
        assert refused.value.status_code == 503
        assert vg.refused(conn, "at-1")  # fail closed here meanwhile
        row, = vg.inventory(conn)
        assert not row["revoked"] and row["revoked_at"] is None  # the host must still offer Retry
        with pytest.raises(vg.PersistenceError):
            vg.issue(conn, _session("at-2", "rt-2"), kind="browser")
    finally:
        store_dir.chmod(0o700)
    assert not json.loads((home / vg.STORE_PATH).read_text(encoding="utf-8-sig"))["grants"][0]["revoked_at"]
    assert asyncio.run(revoke_webapp_access_viewer(gid, request))["ok"] is True
    vg._reset_for_tests()
    assert vg.refused(conn, "at-1") and [r["revoked"] for r in vg.inventory(conn)] == [True]

    (home / vg.STORE_PATH).write_text("{not json", encoding="utf-8")
    vg._reset_for_tests()
    assert vg.refused(conn, "at-anything")
    with pytest.raises(HTTPException) as unreadable:
        asyncio.run(revoke_webapp_access_viewer(gid, request))
    assert unreadable.value.status_code == 503
    assert (home / vg.STORE_PATH).read_text(encoding="utf-8-sig") == "{not json"


def test_refusals_last_as_long_as_the_tokens_they_refuse(vg, tmp_path, monkeypatch):
    """A password login with a 120-day session stays refused on day 100 after a restart (past the
    90-day floor) and is forgotten once its tokens expired; an OIDC refresh handing back the same
    refresh token keeps it linked, so revoking the device on day 35 refuses it."""
    from plugins.dashboard_auth.basic import BasicAuthProvider, hash_password

    t0 = int(time.time())
    clock = [t0]
    monkeypatch.setattr(vg, "time", SimpleNamespace(time=lambda: clock[0]))
    conn = _conn(tmp_path / "home")
    basic = BasicAuthProvider(username="owner", password_hash=hash_password("pw"), secret=b"s" * 32,
                              ttl_seconds=120 * DAY)
    login = basic.complete_password_login(username="owner", password="pw")
    assert login.expires_at >= t0 + 120 * DAY - 60
    vg.revoke(conn, vg.issue(conn, login, kind="browser"))
    oidc = vg.issue(conn, _session("oidc-at-1", "oidc-rt", "oidc", expires_at=t0 + 3600), kind="native-app")

    clock[0] = t0 + 25 * DAY
    assert vg.rotate(conn, "oidc-rt", _session("oidc-at-2", "oidc-rt", "oidc", expires_at=clock[0] + 3600))
    clock[0] = t0 + 35 * DAY
    vg.touch(conn, "oidc-at-2")  # a write: prunes what has expired
    vg.revoke(conn, oidc)
    vg._reset_for_tests()
    assert vg.refused(conn, "oidc-rt")

    clock[0] = t0 + 100 * DAY
    vg.issue(conn, _session("later-at", "later-rt"), kind="browser")  # a write: prunes
    vg._reset_for_tests()
    assert vg.refused(conn, login.access_token)

    clock[0] = t0 + 121 * DAY
    vg.issue(conn, _session("last-at", "last-rt"), kind="browser")
    vg._reset_for_tests()
    assert not vg.refused(conn, login.access_token)  # expired anyway; the record is gone
    assert "basic" not in {r["provider"] for r in vg.inventory(conn)}
