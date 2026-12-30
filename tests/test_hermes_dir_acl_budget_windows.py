"""#143124 on real Windows ACLs: a budget that runs out leaves what Hermes needs to start usable.

The elevated post-update repair stops at a time budget. The walk's order is the file system's, and on
the reviewers' run it spent the budget in a cache before ``sessions`` and ``gateway-locks``; a
SetKernelObjectSecurity grant does not propagate, so their existing entries stayed Administrators-only
and the step still returned success. Here the production step runs from this elevated runner with the
real pywin32 writer over a home carrying the reporters' Administrators-only DACL, the budget running
out after as many grants as the essentials take (a stand-in clock: the grants and the ACLs are real).
The same filtered-token child as ``test_hermes_dir_acl_windows.py`` then uses every essential.
"""
import subprocess
from types import SimpleNamespace

import pytest

from tests import test_hermes_dir_acl_windows as live

pytestmark = pytest.mark.platforms("windows")

#: The named startup paths this home has: the home, config.yaml, state.db, gateway.lock, sessions + its
#: index, gateway-locks + the old lock in it, logs + gateway.log.
_ESSENTIAL_GRANTS = 10


@pytest.fixture()
def stranded_home(tmp_path):
    """A home carrying the reporters' SYSTEM + Administrators-only DACL (live.reporters_parent)."""
    if not live._elevated():
        pytest.skip("needs an elevated token to stand in for the elevated update")
    home = tmp_path / "hermes"
    home.mkdir()
    subprocess.run(["icacls", str(home), *live._REPORTERS_DACL], check=True, capture_output=True)
    yield home
    subprocess.run(["icacls", str(home), "/reset", "/t", "/c", "/q"], check=False, capture_output=True)


def test_budget_runs_out_after_the_essentials_are_usable(stranded_home, monkeypatch, capsys):
    import hermes_dir_acl
    from hermes_cli import update_windows_acl

    home = stranded_home
    for d in range(20):  # sorts last: the reviewers' walk took it first and the budget died there
        sub = home / "zzz-cache" / f"d{d}"
        sub.mkdir(parents=True)
        for f in range(50):
            (sub / f"f{f}.bin").write_bytes(b"x")
    for n in range(20):  # sorts first: a walk in directory order spends the budget on these
        (home / f"a-note-{n}.txt").write_text("")
    (home / "config.yaml").write_text("{}")
    (home / "state.db").write_bytes(b"")
    (home / "gateway.lock").write_text("")  # a previous gateway's: startup reopens it read/write
    (home / "sessions" / "2026").mkdir(parents=True)
    (home / "sessions" / "sessions.json").write_text("{}")
    (home / "gateway-locks").mkdir()
    (home / "gateway-locks" / "telegram-bot-token-x.lock").write_text("{}")
    (home / "logs").mkdir()
    (home / "logs" / "gateway.log").write_text("")
    live._require_faithful_probe(home, home / "sessions" / "2026")
    writes = []
    real_write = hermes_dir_acl._grant_with_pywin32
    monkeypatch.setattr(hermes_dir_acl, "_grant_with_pywin32",
                        lambda *a, **k: writes.append(a[0]) or real_write(*a, **k))
    monkeypatch.setattr(hermes_dir_acl, "time", SimpleNamespace(
        monotonic=lambda: 0.0 if len(writes) < _ESSENTIAL_GRANTS else float("inf")))
    monkeypatch.setenv("HERMES_HOME", str(home))

    # A Full token: the UAC-elevated session the repair is kept for (a Default token skips it).
    update_windows_acl.repair_windows_home_acl(elevated=True, elevation_type=2)  # deferred, not failed

    assert "stopped at its" in capsys.readouterr().err
    after = live._child("""
        def writable(path):
            try:
                with open(path, "a", encoding="utf-8") as handle:
                    handle.write("")
                return True
            except PermissionError:
                return False
        def reopened(path):  # how gateway.runtime_ownership opens the profile lock
            try:
                os.close(os.open(path, os.O_RDWR))
                return True
            except PermissionError:
                return False
        home, = sys.argv[1:]
        print(json.dumps({
            "home": usable(home), "sessions": usable(home + "/sessions"),
            "config": writable(home + "/config.yaml"), "state.db": writable(home + "/state.db"),
            "index": writable(home + "/sessions/sessions.json"),
            "old lock": writable(home + "/gateway-locks/telegram-bot-token-x.lock"),
            "log": writable(home + "/logs/gateway.log"), "gateway.lock": reopened(home + "/gateway.lock"),
        }))
    """, str(home))
    assert all(after.values()), after
