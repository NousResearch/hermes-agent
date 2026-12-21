"""An entry this user cannot open is reported as unverifiable, with the step that fixes it, and
never aborts ``hermes pm doctor`` (#126860, #122935).

``is_file()`` inside an unlistable entry reads False and listing it raises, so verification
diagnoses used to crash doctor on the first such entry and never report the packages after it.
"""

from __future__ import annotations

import os

import pytest

from pm import paths
from pm.lock import Facts
from tests.pm._fixtures import make_tar
from tests.pm._fixtures import served as served  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import
from tests.pm.test_pm_core import _pin
from tests.pm.test_pm_core import pm_env as pm_env  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads every directory")
def test_doctor_names_the_locked_entry_and_its_fix_then_keeps_walking(pm_env, capsys):
    from pm.cli import cmd_doctor
    from pm.install import ensure

    lockfile_path, _runtime, docroot, _base_url = pm_env
    _, digest = make_tar(docroot, "deptool-1.0.tar.gz", {"bin/faketool": "#!d"})
    _pin(lockfile_path, "deptool", "1.0", digest)
    ensure("deptool", base_env={})
    ensure("faketool", base_env={})
    # deptool walks first: its unreadable entry used to end doctor before faketool was reported.
    entry = paths.store_root() / Facts(paths.facts_path()).get("deptool")["entry"]
    entry.chmod(0)
    try:
        assert cmd_doctor(None) == 1
    finally:
        entry.chmod(0o755)

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("✗ deptool: installed but failed verification: cannot verify bin/faketool:"), lines
    assert f"give this user read access to {entry} again" in lines[0]
    assert lines[1] == "✓ faketool 1.0"


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads every directory")
@pytest.mark.parametrize(("package", "target"), [("Bws", "win32-x64"), ("Ripgrep", "win32-arm64")])
def test_a_dll_check_on_a_locked_entry_names_the_lockout_not_a_missing_dll(tmp_path, package, target):
    """The vcruntime140.dll check runs before the binary check; an entry this user cannot open
    reads as missing that DLL to ``is_file()``, which would hide the fix doctor exists to name."""
    from pm import packages, security_packages

    verify = getattr(security_packages if package == "Bws" else packages, package)().verify
    entry = tmp_path / "entry"
    entry.mkdir()
    (entry / "vcruntime140.dll").write_bytes(b"MZ")
    entry.chmod(0)
    try:
        reason = verify(entry, target)
    finally:
        entry.chmod(0o755)
    assert reason.startswith("cannot verify vcruntime140.dll: this user cannot open"), reason
    assert f"give this user read access to {entry} again" in reason

    (entry / "vcruntime140.dll").unlink()
    assert "vcruntime140.dll is missing beside" in verify(entry, target)
