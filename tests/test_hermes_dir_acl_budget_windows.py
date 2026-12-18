"""#143124 on real Windows ACLs: the elevated post-update repair stops at its budget.

The repair granted every entry under the home before the update tail could finish, and every later
launch re-entered it: on a 562k-entry home that was 30+ minutes before the gateway could start. Here
the production step runs from this elevated runner over a real tree with the real pywin32 writer and a
budget far shorter than the tree takes; it must stop, say so, and keep what it granted.
"""
import subprocess

import pytest

pytestmark = pytest.mark.platforms("windows")


def test_elevated_repair_stops_at_its_budget_on_a_real_tree(tmp_path, monkeypatch, capsys):
    from hermes_cli import update_windows_acl

    home = tmp_path / "home"
    for d in range(30):
        sub = home / "cache" / f"d{d}"
        sub.mkdir(parents=True)
        for f in range(200):
            (sub / f"f{f}.bin").write_bytes(b"x")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(update_windows_acl, "REPAIR_BUDGET_SECONDS", 0.1, raising=False)

    update_windows_acl.repair_windows_home_acl(elevated=True)  # the owed step, a real elevated grant

    err = capsys.readouterr().err
    assert "stopped at its" in err, err
    # What it reached first stays granted: the home itself carries the user's ACE.
    user = subprocess.run(["whoami"], capture_output=True, text=True, check=True).stdout.strip()
    acl = subprocess.run(["icacls", str(home)], capture_output=True, text=True, check=True).stdout
    assert user.lower() in acl.lower(), acl
