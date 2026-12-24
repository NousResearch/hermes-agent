"""Real-home guards are exercised against disposable protected roots only."""
from __future__ import annotations

import io
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import textwrap

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def protected_home(tmp_path, monkeypatch):
    from tests import conftest

    root = tmp_path / "protected"
    root.mkdir()
    (root / "file.txt").write_text("unchanged", encoding="utf-8")
    (root / "empty").mkdir()
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [root])
    yield root
    # Restore access before tmp_path/pytest cleanup even when an assertion fails.
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])


def _open_close(path):
    with open(path, encoding="utf-8"):
        pass


def _io_open_close(path):
    # io.open is a separate guarded entry point from builtins.open (HomeIOGuard wraps both);
    # bare `open` would only re-exercise the builtin-open case above.
    with io.open(path, encoding="utf-8"):  # noqa: UP020 — exercise io.open separately
        pass


def _os_open_close(path):
    descriptor = os.open(path, os.O_RDONLY)
    os.close(descriptor)


def _link_in(path):
    """Hard-link an unguarded file INTO the guarded root (the planted-entry direction)."""
    outside = path.parent.parent / "outside.txt"
    if not outside.exists():
        outside.write_text("outside", encoding="utf-8")
    os.link(outside, path.parent / "planted")


_OPERATIONS = {
    "builtin-open": _open_close,
    "io-open": _io_open_close,
    "os-open": _os_open_close,
    "read-text": lambda path: path.read_text(encoding="utf-8"),
    "write-text": lambda path: path.write_text("changed", encoding="utf-8"),
    "read-bytes": lambda path: path.read_bytes(),
    "write-bytes": lambda path: path.write_bytes(b"changed"),
    "stat": lambda path: path.stat(),
    "lstat": lambda path: path.lstat(),
    "unlink": lambda path: path.unlink(),
    "remove": lambda path: os.remove(path),
    "rename-out": lambda path: path.rename(path.parent.parent / "moved.txt"),
    "replace-out": lambda path: path.replace(path.parent.parent / "replaced.txt"),
    "mkdir": lambda path: (path.parent / "new").mkdir(),
    "makedirs": lambda path: os.makedirs(path.parent / "deep" / "child"),
    "rmdir": lambda path: (path.parent / "empty").rmdir(),
    "rmtree": lambda path: shutil.rmtree(path.parent),
    "listdir": lambda path: os.listdir(path.parent),
    "scandir": lambda path: list(os.scandir(path.parent)),
    "sqlite": lambda path: sqlite3.connect(path.parent / "state.db").close(),
    # Link creation is a directory-entry write on both ends: a hard link is the one alias a
    # path-based guard cannot see through, so linking a guarded file out of the root copies its
    # bytes with no guarded open, and linking an outside file in plants an entry in the home.
    "link-out": lambda path: os.link(path, path.parent.parent / "linked-out.txt"),
    "link-in": _link_in,
    "symlink-into-root": lambda path: os.symlink(path.parent / "file.txt", path.parent / "planted-link"),
    # A symlink's target is a stored string, not I/O: planting the link outside the root is
    # allowed (it is the fixture pattern the PM tool-store probe uses), so the attack is the
    # read that goes through it — refused by the realpath-resolving open wrapper.
    "symlink-to-guarded-target": lambda path: (
        os.symlink(path, path.parent.parent / "outside-link"),
        (path.parent.parent / "outside-link").read_text(encoding="utf-8"),
    ),
    "truncate": lambda path: os.truncate(path, 0),
    # A URI connection hides the path from a plain string check: connect("file:<guarded>?mode=rw",
    # uri=True) mutated a real database while the guard saw only the literal "file:..." string and
    # normalized it to a relative path outside every root. mode=ro is refused too — reading
    # production state is as much a leak as writing it.
    "sqlite-uri-rw": lambda path: sqlite3.connect(
        f"file:{path.parent / 'state.db'}?mode=rw", uri=True).close(),
    "sqlite-uri-ro": lambda path: sqlite3.connect(
        f"file:{path.parent / 'state.db'}?mode=ro", uri=True).close(),
}

# Ownership and node creation are mutations of the home, not reads of it, and were not wrapped at
# all: chown can make the operator's own state unreadable to them, and a fifo planted at a path the
# product later opens for write blocks or redirects that open.
if hasattr(os, "chown"):
    _OPERATIONS["chown"] = lambda path: os.chown(path, os.getuid(), os.getgid())
if hasattr(os, "mkfifo"):
    _OPERATIONS["mkfifo"] = lambda path: os.mkfifo(path.parent / "planted-fifo")


def test_symlink_creation_toward_a_guarded_target_is_not_itself_io(protected_home):
    """`os.symlink(target, link)` creates one entry at *link* and stores *target* as a string.

    Judging the target refuses the legitimate fixture that links a temp path to the real
    tool-store binary (`tests/hermes_cli/test_doctor_pm_store_probe.py`), so the guard judges
    the link path only. Everything that then goes *through* the planted link — a metadata probe
    or a content read — resolves into the guarded root and stays refused.
    """
    target = protected_home / "file.txt"
    link = protected_home.parent / "outside-link"
    os.symlink(target, link)
    with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
        link.is_symlink()
    with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
        link.read_text(encoding="utf-8")


@pytest.mark.parametrize("operation", _OPERATIONS, ids=_OPERATIONS)
def test_io_guard_denies_protected_roots_before_mutation(protected_home, operation):
    with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
        _OPERATIONS[operation](protected_home / "file.txt")


def test_payload_manifest_probe_reads_are_exempt_and_writes_are_not(tmp_path, monkeypatch):
    """A default install lives inside the home, so pm's sealed-payload probe reads
    ``<home>/manifest.json`` from every test that imports the bootstrap. Only that exact read is
    exempt: writing it, removing it, or touching any sibling in the home stays refused."""
    import json
    from tests import conftest

    home = tmp_path / "protected"
    home.mkdir()
    manifest = home / "manifest.json"
    sibling = home / "config.yaml"
    manifest.write_text('{"repo": "hermes-agent"}', encoding="utf-8")  # before the root is guarded
    sibling.write_text("model: real", encoding="utf-8")
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [home])
    monkeypatch.setattr(
        "tests.home_io_guard._PAYLOAD_MANIFEST_PROBE", os.path.normcase(str(manifest)))
    try:
        assert json.loads(manifest.read_text(encoding="utf-8"))["repo"] == "hermes-agent"
        for change in (lambda: manifest.write_text("clobbered", encoding="utf-8"),
                       lambda: manifest.unlink(),
                       lambda: sibling.write_text("clobbered", encoding="utf-8"),
                       lambda: shutil.rmtree(home)):
            with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
                change()
    finally:
        monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])
    # Checked with the root unguarded again: any read of a guarded path is itself refused, and the
    # refusals above must have left both files untouched.
    assert manifest.is_file() and sibling.read_text(encoding="utf-8") == "model: real"


def test_payload_manifest_probe_exemption_does_not_follow_a_symlink(tmp_path, monkeypatch):
    """The exemption is a path, not a promise: a symlink planted at it must not smuggle home state."""
    from tests import conftest

    home = tmp_path / "protected"
    home.mkdir()
    state = home / "sessions.jsonl"
    state.write_text("user state", encoding="utf-8")
    manifest = home / "manifest.json"
    try:
        manifest.symlink_to(state)
    except OSError:  # Windows without Developer Mode
        pytest.skip("platform cannot create symlinks")
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [home])
    monkeypatch.setattr(
        "tests.home_io_guard._PAYLOAD_MANIFEST_PROBE", os.path.normcase(str(manifest)))
    try:
        with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
            manifest.read_text(encoding="utf-8")
    finally:
        monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])


def test_payload_manifest_probe_exemption_refuses_a_hard_linked_state_file(tmp_path, monkeypatch):
    """A hard link is invisible to a path-based exemption, so the target must be a lone regular
    file. ``<home>/manifest.json`` hard-linked to the home's real state database would otherwise
    hand a test that database's contents on a read and — ``sqlite3.connect`` being read-write by
    default — a write into it, turning a read-only carve-out into a mutation channel."""
    from tests import conftest

    home = tmp_path / "protected"
    home.mkdir()
    state = home / "state.db"
    seeded = sqlite3.connect(state)
    seeded.execute("create table t (k text)")
    seeded.execute("insert into t values ('ORIGINAL')")
    seeded.commit()
    seeded.close()
    manifest = home / "manifest.json"
    try:
        os.link(state, manifest)  # planted before the home is guarded: the guard's job is the read
    except (OSError, AttributeError):  # a filesystem without hard links
        pytest.skip("platform cannot create hard links")
    assert manifest.stat().st_nlink == 2
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [home])
    monkeypatch.setattr(
        "tests.home_io_guard._PAYLOAD_MANIFEST_PROBE", os.path.normcase(str(manifest)))
    try:
        for probe in (lambda: manifest.read_bytes(),
                      lambda: sqlite3.connect(manifest).close(),
                      lambda: os.stat(manifest),
                      lambda: os.truncate(manifest, 0)):
            with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
                probe()
    finally:
        monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])
    # Read with the root unguarded again: every refusal above must have left the state file whole.
    check = sqlite3.connect(state)
    assert check.execute("select k from t").fetchone()[0] == "ORIGINAL"
    check.close()
    assert state.stat().st_size > 0


def test_payload_manifest_probe_exemption_admits_probe_reads_only(tmp_path, monkeypatch):
    """The exemption is scoped to what ``pm/environments.py::_payload_manifest`` actually does:
    resolve the path and read it as text. Metadata probes and read-mode opens pass on every entry
    point; a directory entry created there, a listing, or a sqlite connection to it does not."""
    import json
    from tests import conftest

    home = tmp_path / "protected"
    home.mkdir()
    manifest = home / "manifest.json"
    manifest.write_text('{"repo": "hermes-agent"}', encoding="utf-8")  # a lone regular file
    assert manifest.stat().st_nlink == 1
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [home])
    monkeypatch.setattr(
        "tests.home_io_guard._PAYLOAD_MANIFEST_PROBE", os.path.normcase(str(manifest)))
    try:
        assert json.loads(manifest.read_text(encoding="utf-8-sig"))["repo"] == "hermes-agent"
        assert manifest.exists() and os.access(manifest, os.R_OK)
        assert os.stat(manifest).st_size > 0
        assert os.path.realpath(manifest) == str(manifest)
        with open(manifest, "rb") as handle:
            assert handle.read(1) == b"{"
        with io.open(manifest, encoding="utf-8") as handle:  # noqa: UP020 — both open entry points
            assert handle.read(1) == "{"
        descriptor = os.open(manifest, os.O_RDONLY)
        os.close(descriptor)
        for change in (lambda: os.mkdir(manifest),
                       lambda: os.makedirs(manifest / "deep"),
                       lambda: os.listdir(manifest),
                       lambda: sqlite3.connect(manifest).close(),
                       lambda: manifest.write_text("clobbered", encoding="utf-8")):
            with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
                change()
    finally:
        monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])
    assert json.loads(manifest.read_text(encoding="utf-8"))["repo"] == "hermes-agent"
    assert not (home / "deep").exists()


def test_payload_manifest_probe_of_an_absent_manifest_is_not_a_violation(tmp_path, monkeypatch):
    """The plain-install case the exemption exists for: ``<home>/manifest.json`` is absent, pm
    reads it inside ``except (OSError, ValueError)`` and concludes "not a sealed payload". The
    guard must let the probe reach the filesystem and raise its own FileNotFoundError."""
    from tests import conftest

    home = tmp_path / "protected"
    home.mkdir()
    manifest = home / "manifest.json"
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [home])
    monkeypatch.setattr(
        "tests.home_io_guard._PAYLOAD_MANIFEST_PROBE", os.path.normcase(str(manifest)))
    try:
        with pytest.raises(FileNotFoundError):
            manifest.read_text(encoding="utf-8-sig")
        with pytest.raises(FileNotFoundError):
            os.stat(manifest)
        assert manifest.exists() is False
    finally:
        monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])
    assert not manifest.exists()


def test_owning_root_facts_probe_is_read_only_install_machinery(tmp_path, monkeypatch):
    """pm's owning-root discovery probes ``<root>/installs/<key>/facts.json``
    (``pm/environments.py::owning_home_root``, reached from ``store_root()`` on every spawn-path
    resolution once the checkout carries an install stamp). From a default install the candidate
    root IS the guarded home, so that one probe is exempt on the payload manifest's terms: the
    reads pm performs, for this checkout's key only, and nothing else."""
    import json
    from tests import conftest

    home = tmp_path / "protected"
    key = "0123456789abcdef"
    facts = home / "installs" / key / "facts.json"
    facts.parent.mkdir(parents=True)
    facts.write_text('{"store": "tools"}', encoding="utf-8")  # a lone regular file, pre-guard
    assert facts.stat().st_nlink == 1
    sibling_key = home / "installs" / "ffffffffffffffff" / "facts.json"
    sibling_key.parent.mkdir(parents=True)
    sibling_key.write_text('{"store": "sibling"}', encoding="utf-8")
    state = home / "config.yaml"
    state.write_text("model: real", encoding="utf-8")
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [home])
    monkeypatch.setattr("tests.home_io_guard._INSTALL_STATE_KEY", key)
    try:
        assert facts.is_file()  # the probe owning_home_root performs
        assert json.loads(facts.read_text(encoding="utf-8"))["store"] == "tools"
        assert os.stat(facts).st_size > 0
        with open(facts, "rb") as handle:
            assert handle.read(1) == b"{"
        for change in (lambda: facts.write_text("clobbered", encoding="utf-8"),
                       lambda: facts.unlink(),
                       lambda: os.truncate(facts, 0),
                       lambda: os.mkdir(facts),
                       lambda: sqlite3.connect(facts).close(),
                       lambda: sibling_key.read_text(encoding="utf-8"),
                       lambda: state.read_text(encoding="utf-8")):
            with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
                change()
    finally:
        monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])
    # Read with the root unguarded again: every refusal left all three files untouched.
    assert facts.read_text(encoding="utf-8") == '{"store": "tools"}'
    assert sibling_key.read_text(encoding="utf-8") == '{"store": "sibling"}'
    assert state.read_text(encoding="utf-8") == "model: real"


def test_owning_root_facts_probe_of_an_absent_record_is_not_a_violation(tmp_path, monkeypatch):
    """The borrowing-launch case ``owning_home_root`` exists for: no root holds state for this
    checkout, so the probe must reach the filesystem and answer ``False`` — not trip the guard."""
    from tests import conftest

    home = tmp_path / "protected"
    home.mkdir()
    key = "0123456789abcdef"
    facts = home / "installs" / key / "facts.json"
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [home])
    monkeypatch.setattr("tests.home_io_guard._INSTALL_STATE_KEY", key)
    try:
        assert facts.is_file() is False
        with pytest.raises(FileNotFoundError):
            os.stat(facts)
    finally:
        monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])
    assert not facts.exists()


def test_owning_root_facts_probe_exemption_does_not_follow_a_symlink(tmp_path, monkeypatch):
    """The exemption is a path, not a promise: a symlink planted at the selection record must not
    smuggle home state out through a read-only carve-out."""
    from tests import conftest

    home = tmp_path / "protected"
    home.mkdir()
    key = "0123456789abcdef"
    state = home / "sessions.jsonl"
    state.write_text("user state", encoding="utf-8")
    facts = home / "installs" / key / "facts.json"
    facts.parent.mkdir(parents=True)
    try:
        facts.symlink_to(state)
    except OSError:  # Windows without Developer Mode
        pytest.skip("platform cannot create symlinks")
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [home])
    monkeypatch.setattr("tests.home_io_guard._INSTALL_STATE_KEY", key)
    try:
        for probe in (lambda: facts.is_file(),
                      lambda: facts.read_text(encoding="utf-8"),
                      lambda: os.stat(facts)):
            with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
                probe()
    finally:
        monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])
    assert state.read_text(encoding="utf-8") == "user state"


def test_owning_root_facts_probe_exemption_refuses_a_hard_linked_state_file(tmp_path, monkeypatch):
    """A hard link is invisible to a path-based exemption, so the target must be a lone regular
    file: ``<home>/installs/<key>/facts.json`` hard-linked to the home's state database would
    otherwise hand a test that database's contents and — ``sqlite3.connect`` being read-write by
    default — a write into it."""
    from tests import conftest

    home = tmp_path / "protected"
    home.mkdir()
    key = "0123456789abcdef"
    state = home / "state.db"
    seeded = sqlite3.connect(state)
    seeded.execute("create table t (k text)")
    seeded.execute("insert into t values ('ORIGINAL')")
    seeded.commit()
    seeded.close()
    facts = home / "installs" / key / "facts.json"
    facts.parent.mkdir(parents=True)
    try:
        os.link(state, facts)  # planted before the home is guarded: the guard's job is the read
    except (OSError, AttributeError):  # a filesystem without hard links
        pytest.skip("platform cannot create hard links")
    assert facts.stat().st_nlink == 2
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [home])
    monkeypatch.setattr("tests.home_io_guard._INSTALL_STATE_KEY", key)
    try:
        for probe in (lambda: facts.is_file(),
                      lambda: facts.read_bytes(),
                      lambda: os.stat(facts),
                      lambda: sqlite3.connect(facts).close(),
                      lambda: os.truncate(facts, 0)):
            with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
                probe()
    finally:
        monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])
    check = sqlite3.connect(state)
    assert check.execute("select k from t").fetchone()[0] == "ORIGINAL"
    check.close()
    assert state.stat().st_size > 0


def test_install_state_records_of_this_checkout_are_read_only_machinery(tmp_path, monkeypatch):
    """Every record pm keeps for THIS checkout in ``<root>/installs/<key>/`` is install machinery.

    ``owning_home_root`` probes ``facts.json``; ``activate_dependencies`` reads ``publication.json``
    when a plugin publication failed to recover (``_publication_may_expose_plugin_code``); the
    source-completion counters and lock files sit beside them. Exempting one filename at a time
    would leave the next one pm adds as a spurious "TEST BUG" in the layout this guard runs in, so
    the exemption is the directory, on read-only terms. What stays refused: a write to any of them,
    a hard link through one of them, anything in a subdirectory (``leases/``), a sibling
    generation's record, and the operator's own state.
    """
    import json
    from tests import conftest

    home = tmp_path / "protected"
    key = "0123456789abcdef"
    state_dir = home / "installs" / key
    state_dir.mkdir(parents=True)
    publication = state_dir / "publication.json"
    publication.write_text('{"kind": "plugin", "target": "/tmp/t", "backup": "/tmp/b"}',
                           encoding="utf-8")
    counter = state_dir / "source-completion-pending"
    counter.write_text("1\n", encoding="utf-8")
    lease = state_dir / "leases" / "lease.json"
    lease.parent.mkdir(parents=True)
    lease.write_text('{"pid": 1}', encoding="utf-8")
    sibling = home / "installs" / "ffffffffffffffff" / "publication.json"
    sibling.parent.mkdir(parents=True)
    sibling.write_text('{"kind": "sibling"}', encoding="utf-8")
    user_state = home / "config.yaml"
    user_state.write_text("model: real", encoding="utf-8")
    assert publication.stat().st_nlink == 1
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [home])
    monkeypatch.setattr("tests.home_io_guard._INSTALL_STATE_KEY", key)
    try:
        # the reads pm performs on its own records
        assert json.loads(publication.read_text(encoding="utf-8"))["kind"] == "plugin"
        assert publication.is_file()
        assert os.stat(publication).st_size > 0
        with open(publication, "rb") as handle:
            assert handle.read(1) == b"{"
        assert counter.read_text(encoding="utf-8") == "1\n"
        # everything else in and around that directory stays guarded
        for change in (lambda: publication.write_text("clobbered", encoding="utf-8"),
                       lambda: os.unlink(publication),
                       lambda: os.truncate(publication, 0),
                       lambda: os.mkdir(publication),
                       lambda: sqlite3.connect(publication).close(),
                       lambda: os.listdir(state_dir),
                       lambda: lease.read_text(encoding="utf-8"),
                       lambda: sibling.read_text(encoding="utf-8"),
                       lambda: user_state.read_text(encoding="utf-8")):
            with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
                change()
    finally:
        monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])
    # Read with the root unguarded again: every refusal left the files untouched.
    assert json.loads(publication.read_text(encoding="utf-8"))["target"] == "/tmp/t"
    assert sibling.read_text(encoding="utf-8") == '{"kind": "sibling"}'
    assert user_state.read_text(encoding="utf-8") == "model: real"


def test_install_state_exemption_refuses_a_hard_linked_record(tmp_path, monkeypatch):
    """The directory exemption inherits the manifest's terms, so a hard link planted at
    ``publication.json`` pointing at the home's state database is refused — a path-based carve-out
    cannot tell a link from the record it impersonates, and ``sqlite3.connect`` is read-write by
    default."""
    from tests import conftest

    home = tmp_path / "protected"
    home.mkdir()
    key = "0123456789abcdef"
    state = home / "state.db"
    seeded = sqlite3.connect(state)
    seeded.execute("create table t (k text)")
    seeded.execute("insert into t values ('ORIGINAL')")
    seeded.commit()
    seeded.close()
    planted = home / "installs" / key / "publication.json"
    planted.parent.mkdir(parents=True)
    try:
        os.link(state, planted)  # planted before the home is guarded: the guard's job is the read
    except (OSError, AttributeError):  # a filesystem without hard links
        pytest.skip("platform cannot create hard links")
    assert planted.stat().st_nlink == 2
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [home])
    monkeypatch.setattr("tests.home_io_guard._INSTALL_STATE_KEY", key)
    try:
        for probe in (lambda: planted.is_file(),
                      lambda: planted.read_bytes(),
                      lambda: os.stat(planted),
                      lambda: sqlite3.connect(planted).close()):
            with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
                probe()
    finally:
        monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])
    check = sqlite3.connect(state)
    assert check.execute("select k from t").fetchone()[0] == "ORIGINAL"
    check.close()


def test_rename_cannot_overwrite_a_protected_destination(protected_home, tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("external", encoding="utf-8")
    with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
        source.replace(protected_home / "file.txt")
    assert source.read_text(encoding="utf-8") == "external"


def test_installed_desktop_app_can_be_read_but_never_changed(tmp_path, monkeypatch):
    from tests import conftest

    app = tmp_path / "Applications" / "Hermes.app"
    (app / "Contents").mkdir(parents=True)
    plist = app / "Contents" / "Info.plist"
    plist.write_text("unchanged", encoding="utf-8")
    replacement = tmp_path / "Hermes.app.new"
    replacement.mkdir()
    changes = [lambda: shutil.rmtree(app), plist.unlink, lambda: replacement.replace(app),
               lambda: plist.write_text("clobbered", encoding="utf-8")]
    try:  # Windows without Developer Mode cannot create symlinks
        (tmp_path / "linked").symlink_to(app.parent, target_is_directory=True)
        changes.append(lambda: shutil.rmtree(tmp_path / "linked" / "Hermes.app"))
    except OSError:
        pass
    monkeypatch.setattr(conftest, "_REAL_INSTALLED_GUI_APPS", [os.path.normcase(os.path.realpath(app))])
    assert plist.read_text(encoding="utf-8") == "unchanged"
    for change in changes:
        with pytest.raises(pytest.fail.Exception, match="REAL installed Hermes desktop app"):
            change()
    assert plist.read_text(encoding="utf-8") == "unchanged"


def test_unprotected_paths_and_open_descriptors_still_work(protected_home, tmp_path):
    target = tmp_path / "allowed" / "file.txt"
    target.parent.mkdir()
    target.write_text("ok", encoding="utf-8")
    assert target.read_text(encoding="utf-8") == "ok"
    fd = os.open(target, os.O_RDONLY)
    with os.fdopen(fd, "r", encoding="utf-8") as stream:
        assert stream.read() == "ok"
    moved = target.replace(target.with_name("moved.txt"))
    assert list(moved.parent.iterdir()) == [moved]
    moved.unlink()
    moved.parent.rmdir()
    connection = sqlite3.connect(tmp_path / "allowed.db")
    connection.close()


@pytest.mark.allow_real_home_io
def test_explicit_opt_out_allows_only_the_disposable_canary(protected_home):
    target = protected_home / "file.txt"
    target.write_text("opted out", encoding="utf-8")
    assert target.read_text(encoding="utf-8") == "opted out"


def test_close_keeps_a_reused_descriptors_new_owner(tmp_path, monkeypatch):
    from tests.home_io_guard import HomeIOGuard

    first, second = tmp_path / "first", tmp_path / "second"
    first.touch()
    second.touch()
    original_close = os.close
    reopened = []

    def close_and_reopen(fd):
        original_close(fd)
        reopened.append(os.open(second, os.O_RDONLY))

    guard = HomeIOGuard(list)
    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(os, "close", close_and_reopen)
            guard.install(patcher)
            fd = os.open(first, os.O_RDONLY)
            os.close(fd)
            assert reopened == [fd], "the test must exercise descriptor reuse"
            assert guard.directories[fd] == second
    finally:
        for fd in reopened:
            original_close(fd)


def test_path_metadata_exemption_tracks_path_changes(protected_home, monkeypatch):
    from tests.home_io_guard import HomeIOGuard

    target = protected_home / "file.txt"
    guard = HomeIOGuard(lambda: [protected_home])
    monkeypatch.setenv("PATH", str(protected_home))
    guard.check(target, metadata=True)  # executable lookup, not a state read
    monkeypatch.setenv("PATH", str(protected_home.parent))
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(target, metadata=True)


def test_relative_path_metadata_exemption_tracks_working_directory(protected_home, tmp_path, monkeypatch):
    from tests.home_io_guard import HomeIOGuard

    target = protected_home / "file.txt"
    guard = HomeIOGuard(lambda: [protected_home])
    other = tmp_path / "other"
    other.mkdir()
    (other / "nested").mkdir()
    monkeypatch.setenv("PATH", "../protected")
    monkeypatch.chdir(other)
    guard.check(target, metadata=True)
    monkeypatch.chdir(other / "nested")
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(target, metadata=True)


def test_resolving_a_path_entry_under_the_home_is_command_lookup(protected_home, monkeypatch):
    """Command resolution realpath()s a PATH entry under the home (``~/.hermes/tools/<tool>``)
    to tell Hermes-managed bin dirs apart; that lstats the entry and each of its ancestors."""
    from tests.home_io_guard import HomeIOGuard

    entry = protected_home / "tools" / "npm" / "bin"
    guard = HomeIOGuard(lambda: [protected_home])
    monkeypatch.setenv("PATH", str(entry))
    guard.check(entry, metadata=True)
    guard.check(entry.parent, metadata=True)
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(protected_home / "tools" / "other", metadata=True)
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(entry.parent, metadata=False)


def test_pm_tool_store_binary_can_be_read_but_never_changed(tmp_path, monkeypatch):
    """The PM tool store (the managed interpreter's ``tools`` sibling) holds install machinery,
    not user state: the doctor PM-store probe hashes the launched ripgrep and reads it back
    through a fixture symlink, content reads the guard must allow. Destructive ops and
    user-state siblings stay refused; an arbitrary <root>/tools dir is not the managed store."""
    from tests import home_io_guard
    from tests.home_io_guard import HomeIOGuard

    root = tmp_path / "home"
    store = root / "tools"
    tool = store / "ripgrep-15.2.0-linux-x64" / "rg"
    tool.parent.mkdir(parents=True)
    tool.write_bytes(b"ripgrep-binary")
    monkeypatch.setattr(home_io_guard, "_PM_TOOL_STORE_STRS", (os.path.normcase(str(store)),))
    guard = HomeIOGuard(lambda: [root])
    guard.check(tool)                 # open / read_bytes / read_text
    guard.check(tool, metadata=True)  # stat / access
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(tool, destructive=True)
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(root / "auth.json")
    link = tmp_path / "link-rg"
    link.symlink_to(tool)
    guard.check(link)  # a fixture symlink resolving into the tool store is readable too
    with monkeypatch.context() as patcher:
        guard.install(patcher)
        assert tool.read_bytes() == b"ripgrep-binary"
        assert link.read_bytes() == b"ripgrep-binary"
        with pytest.raises(AssertionError, match="REAL hermes home"):
            tool.write_bytes(b"clobbered")
        with pytest.raises(AssertionError, match="REAL hermes home"):
            tool.unlink()
    assert tool.read_bytes() == b"ripgrep-binary"


def test_unlinking_a_fixture_symlink_into_a_guarded_root_removes_only_the_link(tmp_path, monkeypatch):
    """Entry-modifying ops act on the directory entry, not a symlink's target: removing a
    fixture symlink that points into the guarded root deletes the link and leaves the target
    untouched. Removing the guarded target itself is still refused."""
    from tests.home_io_guard import HomeIOGuard

    root = tmp_path / "home"
    root.mkdir()
    target = root / "file.txt"
    target.write_text("unchanged", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    guard = HomeIOGuard(lambda: [root])
    with monkeypatch.context() as patcher:
        guard.install(patcher)
        link.unlink()  # removes the link, not the guarded target
        with pytest.raises(AssertionError, match="REAL hermes home"):
            target.unlink()
    assert not link.exists()
    assert target.read_text(encoding="utf-8") == "unchanged"


def test_checkout_inside_a_guarded_root_is_not_hermes_state():
    """The default install checks the repo out INSIDE the home (install.sh:
    INSTALL_DIR=$HERMES_HOME/hermes-agent): the checkout, its .venv and test
    data are exempt even when the guarded root contains them; siblings under
    that root are still refused."""
    from tests.home_io_guard import HomeIOGuard

    guard = HomeIOGuard(lambda: [PROJECT_ROOT.parent])
    guard.check(PROJECT_ROOT / "tests" / "home_io_guard.py")
    guard.check(PROJECT_ROOT / ".venv" / "bin" / "python", metadata=True)
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(PROJECT_ROOT.parent / "config.yaml")


@pytest.mark.parametrize("kind", ["environments", "test-environment"])
def test_pm_generation_dir_around_the_running_venv_is_the_interpreter(tmp_path, kind):
    """scripts/run_tests.sh runs ``<home>/installs/<key>/<kind>/<gen>/venv`` with HOME pointed at the
    run's fake home, so that venv sits under the guarded root. `hermes update` probes
    ``<venv>/../hermes_cli/main.py`` (update_owning_install) and must not trip the guard."""
    from tests.home_io_guard import _pm_generation_dirs

    generation = tmp_path / ".hermes" / "installs" / "0123456789abcdef" / kind / "gen-1"
    venv = generation / "venv"
    venv.mkdir(parents=True)
    assert _pm_generation_dirs([venv]) == {generation.resolve()}
    # Only a generation venv: a checkout's .venv or a venv elsewhere adds nothing new.
    assert _pm_generation_dirs([tmp_path / "checkout" / ".venv", tmp_path / "other" / "venv"]) == set()


def test_hermes_exported_scratch_tmp_is_not_the_test_temp_root(tmp_path):
    """A Hermes-launched shell hands pytest TMPDIR=<home>/cache/scratch (tagged by
    HERMES_SCRATCH_DIR). With that home guarded, honoring it would put the session
    sandbox, basetemp and every tempfile default inside the guarded root; the
    conftest must drop Hermes' own export before anything allocates temp space."""
    home = tmp_path / "home"
    scratch = home / "cache" / "scratch"
    scratch.mkdir(parents=True)
    probe = tmp_path / "test_probe.py"
    probe.write_text(textwrap.dedent(f"""
        import tempfile
        from pathlib import Path

        def test_temp_root_is_outside_the_honored_home():
            home = Path({str(home)!r}).resolve()
            assert not Path(tempfile.gettempdir()).resolve().is_relative_to(home)
            with tempfile.TemporaryDirectory() as made:
                assert not Path(made).resolve().is_relative_to(home)
        """), encoding="utf-8")
    env = {k: v for k, v in os.environ.items()
           if k not in ("TMPDIR", "TMP", "TEMP", "HERMES_SCRATCH_DIR", "HERMES_TEST_SANDBOX_HOME")}
    env.update(HERMES_HOME=str(home), TMPDIR=str(scratch), HERMES_SCRATCH_DIR=str(scratch))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests.conftest", "-p", "no:cacheprovider", "-q", str(probe)],
        cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout


def test_transient_sqlite_databases_are_not_home_io(tmp_path, monkeypatch):
    """`:memory:`, the empty name and sqlite's transient URI forms bind no file at all.

    The guard judges a connection as the write it is by default, and a URI connect is judged on
    the path the URI names — but a transient database performs no filesystem I/O anywhere, so
    there is nothing to protect. Refusing them would break every in-memory test database the
    moment the suite runs with its cwd inside the data home, which is where a default install
    runs. The guarded database must also stay byte-for-byte what it was.
    """
    from tests import conftest

    home = tmp_path / "protected"
    home.mkdir()
    state = home / "state.db"
    seeded = sqlite3.connect(state)
    seeded.execute("create table t (k text)")
    seeded.execute("insert into t values ('ORIGINAL')")
    seeded.commit()
    seeded.close()
    digest_before = state.read_bytes()

    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [home])
    monkeypatch.chdir(home)  # relative names now resolve inside the guarded root
    try:
        for target in ("", ":memory:", "file::memory:?cache=shared", "file:scratch?mode=memory"):
            con = sqlite3.connect(target, uri=target.startswith("file:"))
            con.execute("create table if not exists t (k text)")
            con.execute("insert into t values ('transient')")
            con.commit()
            assert con.execute("select count(*) from t").fetchone()[0] >= 1
            con.close()
    finally:
        monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])

    assert state.read_bytes() == digest_before, "a transient database touched the guarded file"


def test_lchown_judges_the_link_entry_while_chown_judges_its_target(tmp_path, monkeypatch):
    """`os.lchown` mutates the link entry, never the target, so a link that lives outside the
    home and points into it is not home I/O. `os.chown` on the same link follows it and changes
    the ownership of the guarded file, which is a mutation of the home and stays refused."""
    from tests import conftest

    home = tmp_path / "protected"
    home.mkdir()
    state = home / "state.db"
    state.write_text("real state", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    link = outside / "link-to-home"
    try:
        link.symlink_to(state)
    except OSError:  # Windows without Developer Mode
        pytest.skip("platform cannot create symlinks")
    owner = state.stat()
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [home])
    try:
        if hasattr(os, "lchown"):
            os.lchown(link, owner.st_uid, owner.st_gid)  # the link entry, outside the home
        with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
            os.chown(link, owner.st_uid, owner.st_gid)   # follows the link into the home
    finally:
        monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])
    assert state.read_text(encoding="utf-8") == "real state"


def test_a_hermes_rooted_pythonpath_entry_is_hermes_owned(tmp_path):
    """Ownership is by provenance: an entry under a guarded Hermes root is Hermes', one outside it is the
    developer's, and this checkout is never Hermes' even when the default install put it under the home."""
    from tests.conftest import PROJECT_ROOT, _hermes_exported_pythonpath

    home = tmp_path / "home"
    install = home / "installs" / "0123456789abcdef" / "hermes-agent"
    install.mkdir(parents=True)
    developer = tmp_path / "developer" / "lib"
    developer.mkdir(parents=True)
    entries = [str(install), str(developer), str(PROJECT_ROOT)]
    assert _hermes_exported_pythonpath(entries, [home]) == [str(install)]
    assert _hermes_exported_pythonpath(entries, []) == []


def test_the_guarded_root_itself_stays_on_pythonpath(tmp_path):
    """``scripts/run_tests.sh`` exports ``PYTHONPATH=~/.hermes`` with ``PYTEST_PLUGINS=pytest_live_guard``
    when the developer has that guard; a child pytest of any test inherits both and must still import it."""
    from tests.conftest import _hermes_exported_pythonpath

    home = tmp_path / "home"
    home.mkdir()
    assert _hermes_exported_pythonpath([str(home)], [home]) == []


def test_hermes_exported_pythonpath_is_not_the_test_search_path(tmp_path):
    """A Hermes-hosted shell exports its own install on PYTHONPATH so its interpreter can import the
    installed copy. Handed to pytest, those entries shadow the checkout for every child of a test and put
    reads of the guarded home on the import path, where the tripwire's ``TEST BUG: file I/O against the REAL
    hermes home`` reads as a product bug. The conftest drops Hermes' entries and keeps the developer's."""
    home = tmp_path / "home"
    install = home / "installs" / "0123456789abcdef" / "hermes-agent"
    install.mkdir(parents=True)
    developer = tmp_path / "developer" / "lib"
    developer.mkdir(parents=True)
    probe = tmp_path / "test_probe.py"
    probe.write_text(textwrap.dedent(f"""
        import os
        import sys

        def test_only_the_developer_entry_survives():
            assert {str(install)!r} not in os.environ.get("PYTHONPATH", "").split(os.pathsep)
            assert {str(developer)!r} in os.environ.get("PYTHONPATH", "").split(os.pathsep)
            assert {str(install)!r} not in sys.path
        """), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    # Append, don't replace: the runner may export ``~/.hermes`` for the PYTEST_PLUGINS env keeps.
    inherited = [entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry]
    env.update(HERMES_HOME=str(home), PYTHONPATH=os.pathsep.join([str(install), str(developer), *inherited]))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests.conftest", "-p", "no:cacheprovider", "-q", str(probe)],
        cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
    assert "dropped Hermes-owned PYTHONPATH entries" in result.stdout
