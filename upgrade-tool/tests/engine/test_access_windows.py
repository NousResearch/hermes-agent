"""Windows evidence for ``permits`` (original access) and the dashboard's elevated ACL parity.

Run in the Windows VM (`win-run.sh <tree> user|admin <out> tests/engine/test_access_windows.py`);
skipped elsewhere. ``permits`` opens the original entry with exactly the access the release's
operation needs, so the read-only attribute and DACL deny entries decide, for an elevated
administrator as for a standard user.
"""

import os
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows access checks")


def show(label, text):
    print(f"[evidence] {label}: {text}")


def sid():
    from hermes_upgrade.passes.machine import _sid

    return _sid()


def deny(path: Path, rights: str) -> None:
    subprocess.run(["icacls", str(path), "/deny", f"*{sid()}:({rights})"], check=True, capture_output=True)


def undeny(path: Path) -> None:
    subprocess.run(["icacls", str(path), "/remove:d", f"*{sid()}"], check=True, capture_output=True)


def views(root: Path):
    from hermes_upgrade.engine.home import discover, readonly_views

    return readonly_views(discover(root))


def test_read_only_attribute_refuses_the_in_place_write_only(tmp_path):
    (tmp_path / "f").write_text("x")
    (tmp_path / "f").chmod(0o444)  # FILE_ATTRIBUTE_READONLY
    try:
        with views(tmp_path) as v:
            show("write/replace/remove on a read-only file",
                 [v[0].permits(a, "f") for a in ("write", "replace", "remove")])
            assert v[0].permits("write", "f") is False
            assert v[0].permits("replace", "f") is True  # the engine renames it to its backup first
            assert v[0].permits("remove", "f") is True
    finally:
        (tmp_path / "f").chmod(0o666)


def test_deny_write_data_on_a_file(tmp_path):
    (tmp_path / "f").write_text("x")
    deny(tmp_path / "f", "WD")
    try:
        with views(tmp_path) as v:
            assert v[0].permits("write", "f") is False
    finally:
        undeny(tmp_path / "f")
    with views(tmp_path) as v:
        assert v[0].permits("write", "f") is True


def test_deny_add_entries_on_a_directory(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f").write_text("x")
    (tmp_path / "other").mkdir()
    deny(tmp_path / "d", "AD,WD")
    try:
        with views(tmp_path) as v:
            show("create/move-in under a deny", [v[0].permits("create", "d/new"),
                                                 v[0].permits("move", "other", "d/other")])
            assert v[0].permits("create", "d/new") is False
            assert v[0].permits("create", "d/new/deeper") is False
            assert v[0].permits("move", "other", "d/other") is False
            assert v[0].permits("create", "other/new") is True
    finally:
        undeny(tmp_path / "d")


def test_deny_delete_refuses_the_rename_out(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f").write_text("x")
    deny(tmp_path / "d" / "f", "DE")
    deny(tmp_path / "d", "DC")
    try:
        with views(tmp_path) as v:
            assert v[0].permits("remove", "d/f") is False
            assert v[0].permits("move", "d/f", "g") is False
    finally:
        undeny(tmp_path / "d")
        undeny(tmp_path / "d" / "f")


LOCKED = "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;0x1301bf;;;{sid})"


@pytest.mark.parametrize("existing", [False, True])
def test_dashboard_relocation_grants_like_an_elevated_start(tmp_path, existing):
    """C3 ACL parity: with the release's DACL test failing on the home (a protected DACL without the
    user's full control), the relocation grants the created directory, or repairs the existing
    destination directory and its entries, exactly where v0.23.4 make_user_dir would."""
    from hermes_upgrade.detect import detect
    from hermes_upgrade.engine import winacl
    from hermes_upgrade.engine.api import Migration, Reporter
    from hermes_upgrade.engine.home import discover
    from hermes_upgrade.engine.runner import run
    from hermes_upgrade.passes import dashboard_state, plan
    from hermes_upgrade.passes.api import Registry
    from hermes_upgrade.passes.machine import Machine

    acl = winacl.WindowsBackend()
    winacl.use(acl)
    try:
        user = sid()
        home = tmp_path / "home"
        (home / "plugins" / "hermes-achievements").mkdir(parents=True)
        (home / "plugins" / "hermes-achievements" / "state.json").write_text("{}")
        acl.write(str(home), LOCKED.format(sid=user))
        if existing:
            (home / "plugin-data" / "hermes-achievements").mkdir(parents=True)
            (home / "plugin-data" / "hermes-achievements" / "note.txt").write_text("n")
            for p in (home / "plugin-data", home / "plugin-data" / "hermes-achievements"):
                acl.write(str(p), LOCKED.format(sid=user))
            acl.write(str(home / "plugin-data" / "hermes-achievements" / "note.txt"),
                      LOCKED.format(sid=user).replace("OICI", ""))
        machine = replace(Machine.current(), windows_elevated=True, managed_file=lambda _: None,
                          hermes_env=lambda _: None)
        binding = replace(dashboard_state.BINDING, machine=machine)
        registry = Registry(plan.PLANS, plan.PASSES, {"dashboard-state": binding}, dashboard_state.VARIANTS)
        installation = discover(home)
        run(installation, [Migration("1.0.1", "1.0.2", registry.steps("1.0.2"))],
            reporter=Mock(spec=Reporter), evidence=detect(installation))
        dest = home / "plugin-data" / "hermes-achievements"
        assert (dest / "state.json").read_text() == "{}"
        granted = home / "plugin-data" if not existing else dest
        text = acl.read(str(granted))
        show(f"DACL of {granted.name} after the relocation", text)
        assert winacl.covers(text, user, True, acl.resolve)
        if existing:
            assert winacl.covers(acl.read(str(dest / "note.txt")), user, False, acl.resolve)
            assert not winacl.covers(acl.read(str(home / "plugin-data")), user, True, acl.resolve)
        show("DACL of the copied file", acl.read(str(dest / "state.json")))
    finally:
        winacl.use(None)
