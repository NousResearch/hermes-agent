"""#143124 on real Windows ACLs: the elevated post-update repair stops at its budget.

The repair granted every entry under the home before the update tail could finish, and every later
launch re-entered it: on a 562k-entry home that was 30+ minutes before the gateway could start. Here
the production step runs from this elevated runner over a real tree whose DACL grants only
Administrators and SYSTEM (what an elevated run leaves behind), with the real pywin32 writer and a
budget far shorter than the tree takes. It must stop, say so, and keep what it granted first.
"""
import subprocess

import pytest

pytestmark = pytest.mark.platforms("windows")


def _sid() -> str:
    row = subprocess.run(["whoami", "/user", "/fo", "csv", "/nh"], capture_output=True, text=True, check=True)
    return row.stdout.strip().rsplit(",", 1)[-1].strip().strip('"')


def _holds_user_ace(path) -> bool:
    """Whether *path*'s own DACL names the current user, compared by SID."""
    acl = subprocess.run(["powershell", "-NoProfile", "-Command",
                          f"(Get-Acl -LiteralPath '{path}').Access | ForEach-Object "
                          "{ $_.IdentityReference.Translate([Security.Principal.SecurityIdentifier]).Value }"],
                         capture_output=True, text=True, check=True).stdout
    return _sid() in acl.split()


def test_elevated_repair_stops_at_its_budget_on_a_real_tree(tmp_path, monkeypatch, capsys):
    from hermes_cli import update_windows_acl
    from hermes_dir_acl import process_is_elevated

    if not process_is_elevated():
        pytest.skip("needs an elevated token: only an elevated update runs the repair, and only it may "
                    "write the Administrators-only tree this test builds")
    home = tmp_path / "home"
    home.mkdir()
    # The reporters' state: Administrators + SYSTEM only, nothing inherited, no entry for the user.
    subprocess.run(["icacls", str(home), "/inheritance:r", "/grant:r", "*S-1-5-32-544:(OI)(CI)F",
                    "*S-1-5-18:(OI)(CI)F"], capture_output=True, check=True)
    for d in range(30):
        sub = home / "cache" / f"d{d}"
        sub.mkdir(parents=True)
        for f in range(200):
            (sub / f"f{f}.bin").write_bytes(b"x")
    assert not _holds_user_ace(home), "precondition: the home starts without the user's ACE"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(update_windows_acl, "REPAIR_BUDGET_SECONDS", 0.1, raising=False)

    update_windows_acl.repair_windows_home_acl(elevated=True)  # the owed step, a real elevated grant

    err = capsys.readouterr().err
    assert "stopped at its" in err, err
    assert _holds_user_ace(home), "the grant written before the budget ran out must stay"
