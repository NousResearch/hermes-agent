"""Windows evidence for home-ensure's ACL grants (owner ruling D4, claim 4 in REPORT.md).

Run in the Windows VM; skipped elsewhere. The engine-level claims are in
tests/engine/test_winacl_windows.py.
"""

import os

import pytest
from home_common import apply, machine

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows ACLs")

MODIFY = "0x1301bf"


def locked(sid: str) -> str:
    return f"D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;{MODIFY};;;{sid})"


@pytest.fixture
def acl():
    from hermes_upgrade.engine import winacl

    backend = winacl.WindowsBackend()
    winacl.use(backend)
    yield backend
    winacl.use(None)


@pytest.fixture
def sid():
    from hermes_upgrade.passes.machine import _sid

    return _sid()


def test_claim4_pass_on_an_elevated_start(tmp_path, acl, sid):
    """Claims 4+7: home-ensure at 0.22.3 with windows_elevated and the token SID grants the home."""
    from hermes_upgrade.engine import winacl
    from hermes_upgrade.lib.writers import WINDOWS

    root = tmp_path / "home"
    root.mkdir()
    (root / "config.yaml").write_text("model: x\n")
    acl.write(str(root), locked(sid))
    m = machine(platform=WINDOWS, family="win32", user_id=sid, windows_elevated=True)
    apply(root, "0.22.3", "home-ensure", m)
    for rel in (".", "cron", "skills", "logs/curator", "config.yaml"):
        p = root / rel
        assert winacl.covers(acl.read(str(p)), sid, p.is_dir(), acl.resolve), rel
    assert apply(root, "0.22.3", "home-ensure", m)[0] == [True]


def test_created_child_under_a_covered_parent_is_granted(tmp_path, acl, sid):
    """HI-04: the home already grants the user an inheritable full-control ACE, but a directory
    the tool creates arrives by rename from its stage, keeping the stage's DACL (here: the user
    has only Modify there). The first run must leave every created directory covered."""
    from hermes_upgrade.engine import winacl
    from hermes_upgrade.lib.writers import WINDOWS

    root = tmp_path / "home"
    root.mkdir()
    (root / "config.yaml").write_text("model: x\n")
    acl.write(str(root), f"D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{sid})")
    work = root / ".upgrade"
    work.mkdir()
    acl.write(str(work), locked(sid))
    m = machine(platform=WINDOWS, family="win32", user_id=sid, windows_elevated=True)
    apply(root, "0.22.3", "home-ensure", m)
    for rel in ("cron", "skills", "logs", "logs/curator"):
        p = root / rel
        assert winacl.covers(acl.read(str(p)), sid, True, acl.resolve), (rel, acl.read(str(p)))
    assert apply(root, "0.22.3", "home-ensure", m)[0] == [True]
