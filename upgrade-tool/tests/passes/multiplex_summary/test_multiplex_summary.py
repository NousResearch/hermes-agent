import errno
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest
from harness import CATALOGUE

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api, txn
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import evaluate_notices, recover, run
from hermes_upgrade.passes import plan, registry
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.multiplex_summary import BINDING, VARIANTS
from hermes_upgrade.passes.multiplex_summary_memory import MARKER
from hermes_upgrade.routines.multiplex_consume_notice.since_0_21_5 import pending

PASS = "multiplex-summary"
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)
PAIRS = [pair for target in TARGETS for pair in harness.pass_pairs(PASS, target)]
# A prefix of RETIRED_OPT_OUT_REASON (v2026.9.24:hermes_cli/gateway_multiplex_mode.py:43-47); not read.
TEXT = "gateway.multiplex_profiles: false is retired\n"
# retired_opt_out_notice_lines() without its box and warning sign (the same body at every target,
# v2026.9.24:hermes_cli/gateway_multiplex_mode.py:199-205; v1.0.2:225-230).
NOTICE = ("root", "(a)", " ".join([
    "gateway.multiplex_profiles: false is retired and was rewritten to true;",
    "one gateway per host serves every profile.",
    "A per-profile gateway is `gateway.standalone: true` in that profile's config",
    "(temporary shim) or `--force`.",
]))


def _image(root: Path) -> dict:
    return {k: v for k, v in harness.snapshot(root).items() if k.partition("/")[0] != ".upgrade"}


def _migration(target: str, *extra: api.Step) -> api.Migration:
    planned = {t: {PASS: plan.PLANS[t][PASS]} for t in TARGETS}
    only = Registry(planned, plan.PASSES, {PASS: BINDING}, VARIANTS, **CATALOGUE)
    return api.Migration(RELEASES[RELEASES.index(target) - 1], target, (*only.steps(target), *extra),
                         notices=registry.notices(target))


def _owed(owed) -> list[tuple[str, str, str]]:
    return [(o.home, o.kind, o.message) for o in owed]


def _finished(reporter: Mock) -> list[tuple[str, str, str]]:
    """Everything the run's final reports listed as owed."""
    return [o for c in reporter.run_finished.call_args_list for o in _owed(c.args[2])]


def execute(root: Path, target: str) -> list[bool]:
    """Run the pass; the notice is owed exactly when the marker entry was removed (GW-01-NOTICE)."""
    marker = root / MARKER
    before = marker.exists(follow_symlinks=False)
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    result = run(installation, [_migration(target)], reporter=reporter, evidence=detect(installation))
    assert result.completed == result.total == 1
    removed = before and not marker.exists(follow_symlinks=False)
    assert _owed(result.owed) == ([NOTICE] if removed else [])
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


def _symlink(link: Path, target: str, *, directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError as error:  # a standard Windows account lacks the symlink privilege
        pytest.skip(f"no symlinks here: {error}")


def _home(tmp_path: Path) -> Path:
    root = tmp_path / "home"
    (root / "profiles" / "work").mkdir(parents=True)
    (root / "config.yaml").write_text("gateway:\n  multiplex_profiles: true\n")
    return root


def test_planned_from_0215_only() -> None:
    assert RELEASES[RELEASES.index("0.21.5"):] == TARGETS


@pytest.mark.parametrize("target", TARGETS)
def test_root_marker_is_consumed(tmp_path: Path, target: str) -> None:
    root = _home(tmp_path)
    (root / MARKER).write_text(TEXT)
    named = root / "profiles" / "work" / MARKER
    named.write_text(TEXT)  # the update reads the default root only
    before = _image(root)
    assert execute(root, target) == [False]
    assert not (root / MARKER).exists()
    after = _image(root)
    assert after == {k: v for k, v in before.items() if k != MARKER}
    assert named.read_text() == TEXT
    assert execute(root, target) == [True]


def test_absent_marker_is_noop(tmp_path: Path) -> None:
    root = _home(tmp_path)
    before = _image(root)
    assert execute(root, "1.0.2") == [True]
    assert _image(root) == before


def test_link_to_file_is_unlinked_not_followed(tmp_path: Path) -> None:
    root = _home(tmp_path)
    (root / "elsewhere").write_text(TEXT)
    _symlink(root / MARKER, "elsewhere")
    assert execute(root, "0.21.5") == [False]
    assert not (root / MARKER).is_symlink()
    assert (root / "elsewhere").read_text() == TEXT


def test_dangling_link_is_absent_to_exists(tmp_path: Path) -> None:
    root = _home(tmp_path)
    _symlink(root / MARKER, "missing")
    assert execute(root, "0.21.5") == [True]
    assert (root / MARKER).is_symlink()


def test_directory_marker_unlink_fails_and_is_kept(tmp_path: Path) -> None:
    root = _home(tmp_path)
    (root / MARKER).mkdir()
    (root / MARKER / "child").write_text("x")
    assert execute(root, "1.0.2") == [True]
    assert (root / MARKER / "child").read_text() == "x"


def test_link_to_directory_is_unlinked(tmp_path: Path) -> None:
    # Path.unlink() removes a link to a directory on POSIX and on Windows alike.
    root = _home(tmp_path)
    (root / "dir").mkdir()
    _symlink(root / MARKER, "dir", directory=True)
    assert execute(root, "1.0.2") == [False]
    assert not (root / MARKER).is_symlink()
    assert (root / "dir").is_dir()


def test_host_unlink_removes_a_directory_link(tmp_path: Path) -> None:
    # The basis of the rule above, observed on the host interpreter (run on Windows too).
    (tmp_path / "dir").mkdir()
    _symlink(tmp_path / "link", "dir", directory=True)
    (tmp_path / "link").unlink()
    assert not (tmp_path / "link").exists() and (tmp_path / "dir").is_dir()


# GW-01: the tagged handler catches OSError from marker.unlink() and does not acknowledge
# (v1.0.2:hermes_cli/gateway_multiplex_mode.py:233-243). Each case is decided by the host's own
# unlink of a control entry beside the marker, with the same permissions.
def _parity(root: Path, control: Path, *, expected: bool) -> None:
    marker = root / MARKER
    try:
        control.unlink()
    except OSError:
        assert not expected
    else:
        assert expected
    assert execute(root, "1.0.2") == [not expected]
    assert marker.exists(follow_symlinks=False) is not expected
    if not expected:
        assert execute(root, "1.0.2") == [True]  # still kept, still nothing printed


def test_readonly_marker_matches_the_native_unlink(tmp_path: Path) -> None:
    root = _home(tmp_path)
    control, marker = root / "control", root / MARKER
    for p in (control, marker):
        p.write_text(TEXT)
        p.chmod(0o400)  # on Windows this sets the read-only attribute
    try:
        _parity(root, control, expected=os.name != "nt")
    finally:
        for p in (control, marker):
            if p.exists():
                p.chmod(0o600)


def _restore_enabled() -> bool:
    """An enabled SeRestorePrivilege (an elevated service session) overrides every deny ACE."""
    text = subprocess.check_output(["whoami", "/priv"], text=True)
    return any("SeRestorePrivilege" in line and "Enabled" in line for line in text.splitlines())


def _icacls(path: Path, *args: str) -> None:
    subprocess.run(["icacls", str(path), *args], check=True, capture_output=True)


# GW-01-UNLINK: DeleteFileW needs DELETE on the entry (DE) or FILE_DELETE_CHILD on its directory
# (DC), never file-data write (WD); a link is judged by its own descriptor.
@pytest.mark.skipif(os.name != "nt", reason="Windows ACL")
@pytest.mark.parametrize(("on_entry", "on_root", "expected"), [
    ("WD", None, True), ("DE", None, True), (None, "DC", True), ("DE", "DC", False),
])
@pytest.mark.parametrize("link", [False, True])
def test_windows_acl_matches_the_native_unlink(
    tmp_path: Path, link: bool, on_entry: str | None, on_root: str | None, expected: bool,
) -> None:
    expected = expected or _restore_enabled()
    root = _home(tmp_path)
    control, marker = root / "control", root / MARKER
    (root / "elsewhere").write_text(TEXT)
    for p in (control, marker):
        if link:
            _symlink(p, "elsewhere")
        else:
            p.write_text(TEXT)
    who = subprocess.check_output(["whoami"], text=True).strip()
    denied = [(p, on_entry, ["/L"] if link else []) for p in (control, marker) if on_entry]
    denied += [(root, on_root, [])] if on_root else []
    for path, right, extra in denied:
        _icacls(path, "/deny", f"{who}:({right})", *extra)
    try:
        _parity(root, control, expected=expected)
        assert (root / "elsewhere").read_text() == TEXT
    finally:
        for path, _, extra in denied:
            if path.exists(follow_symlinks=False):
                _icacls(path, "/remove:d", who, *extra)


@pytest.mark.skipif(os.name != "nt", reason="Windows sharing modes")
def test_marker_held_open_is_kept_and_the_pair_continues(tmp_path: Path) -> None:
    root = _home(tmp_path)
    control, marker = root / "control", root / MARKER
    for p in (control, marker):
        p.write_text(TEXT)
    with control.open("rb"), marker.open("rb"):  # the C runtime does not share deletion
        _parity(root, control, expected=False)
    assert execute(root, "1.0.2") == [False]


# GW-01-UNLINK-JUNCTION: a deliberate exception (gateway.md, multiplex-consume-notice). The release
# would unlink the junction; the tool keeps it, reports nothing and never touches the target.
@pytest.mark.skipif(os.name != "nt", reason="NTFS junction")
def test_junction_marker_is_kept_with_its_target(tmp_path: Path) -> None:
    root = _home(tmp_path)
    target, control, marker = tmp_path / "target", root / "control", root / MARKER
    target.mkdir()
    (target / "sentinel").write_text("keep")
    for p in (control, marker):
        subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(p), str(target)], check=True,
                       capture_output=True)
    try:
        control.unlink()  # the native outcome this ruling departs from
        assert marker.exists() and marker.is_junction()
        assert execute(root, "1.0.2") == [True]
        assert marker.is_junction()
        assert (target / "sentinel").read_text() == "keep"
    finally:
        marker.rmdir()


def _child(case: str, root: Path, *args: object) -> list[str]:
    """The command that runs one of this module's ``*_case`` functions in a new process."""
    call = ", ".join(["Path(sys.argv[1])", *map(repr, args)])
    return [sys.executable, "-c", "import sys, test_multiplex_summary as t; from pathlib import Path; "
            f"t.{case}({call})", str(root)]


def _in_namespace(command: list[str], *options: str) -> None:
    """Run the command as root of private Linux user and mount namespaces, or skip."""
    unshare = shutil.which("unshare")
    if sys.platform != "linux" or not unshare:
        pytest.skip("needs Linux and unshare")
    namespace = [unshare, "--user", "--map-root-user", "--mount", *options]
    if subprocess.run([*namespace, "true"], capture_output=True, timeout=15).returncode:
        pytest.skip("this host does not allow the user and mount namespaces")
    child = subprocess.run(
        [*namespace, *command], cwd=Path(__file__).parent, capture_output=True, text=True, timeout=60,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden")},
    )
    if child.returncode == 77:
        pytest.skip(child.stderr.strip())
    assert child.returncode == 0, child.stderr


def _bind(source: Path, at: Path) -> None:
    done = subprocess.run(["mount", "-n", "--bind", str(source), str(at)], capture_output=True, text=True)
    if done.returncode:
        print(f"no bind mounts here: {done.stderr.strip()}", file=sys.stderr)
        sys.exit(77)


def _native_errno(path: Path) -> int:
    """The host's own answer; 0 when it removed the entry."""
    try:
        path.unlink()
    except OSError as error:
        return error.errno
    return 0


def _mount_case(root: Path, through_alias: bool) -> None:
    at = root
    if through_alias:
        at = root.parent / "alias"
        _bind(root, at)
    for name in (MARKER, "control"):
        _bind(root.parent / "source", at / name)
    assert (root / MARKER).stat().st_dev == root.stat().st_dev
    assert _native_errno(root / "control") == errno.EBUSY
    assert execute(root, "1.0.2") == [True]
    assert (root / MARKER).exists()
    subprocess.run(["umount", "-n", str(at / MARKER)], check=True)
    assert execute(root, "1.0.2") == [False]


# GW-01-UNLINK-MOUNT: a bind-mounted marker (as a container mounts one file) has the parent's device
# and permissions, but its unlink is EBUSY. Also when it is mounted through another mount of the home.
@pytest.mark.parametrize("through_alias", [False, True])
def test_mounted_marker_is_kept_and_the_pair_completes(tmp_path: Path, through_alias: bool) -> None:
    root = _home(tmp_path)
    (tmp_path / "alias").mkdir()
    for p in (root / MARKER, root / "control", tmp_path / "source"):
        p.write_text(TEXT)
    _in_namespace(_child("_mount_case", root, through_alias))
    assert not (root / MARKER).exists()
    assert (tmp_path / "source").read_text() == TEXT


def _foreign_case(root: Path, mapped: bool, native: int, kept: bool) -> None:
    assert os.geteuid() == 0
    overflow = int(Path("/proc/sys/kernel/overflowuid").read_text())
    assert root.stat().st_uid == (root / MARKER).stat().st_uid == (1 if mapped else overflow)
    assert _native_errno(root / "control") == native
    assert execute(root, "1.0.2") == [kept]  # the pair commits and owes a notice only for a removal
    assert (root / MARKER).exists() is kept


def _sticky_case(root: Path, mode: int, prefix: list[str], *expected: object) -> None:
    names = [root / MARKER, root / "control", root]
    for p in names:
        os.chown(p, 1, 1)
    root.chmod(mode)
    try:
        subprocess.run([*prefix, *_child("_foreign_case", root, *expected)], check=True)
    finally:
        for p in names:
            if p.exists():
                os.chown(p, 0, 0)


# GW-01-UNLINK-STICKY: root of a user namespace in a foreign home. In a sticky one only ownership is
# proof: the marker is kept also where CAP_FOWNER would remove it, because the capability does not
# reach an owner that the namespace does not map (GW-01-UNLINK-STICKY-UNMAPPED).
@pytest.mark.parametrize(("mode", "prefix", "mapped", "native", "kept"), [
    (0o777, ["setpriv", "--bounding-set=-fowner"], True, 0, False),
    (0o1777, [], True, 0, True),
    (0o1777, ["setpriv", "--bounding-set=-fowner"], True, errno.EPERM, True),
    (0o1777, ["unshare", "--user", "--map-root-user"], False, errno.EPERM, True),
], ids=("not-sticky", "capability", "no-capability", "unmapped"))
def test_foreign_sticky_home_keeps_the_marker(
    tmp_path: Path, mode: int, prefix: list[str], mapped: bool, native: int, kept: bool,
) -> None:
    if prefix and not shutil.which(prefix[0]):
        pytest.skip(f"needs {prefix[0]}")
    root = _home(tmp_path)
    for name in (MARKER, "control"):
        (root / name).write_text(TEXT)
    _in_namespace(_child("_sticky_case", root, mode, prefix, mapped, native, kept), "--map-auto")


# exists() cannot inspect the target: False or an error the caller suppresses, never a rollback.
@pytest.mark.skipif(os.name == "nt", reason="POSIX search permission")
def test_link_into_an_unsearchable_directory_is_kept(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("root searches any directory")
    root = _home(tmp_path)
    closed = tmp_path / "closed"
    closed.mkdir()
    (closed / "file").write_text("x")
    _symlink(root / MARKER, str(closed / "file"))
    closed.chmod(0)
    try:
        assert execute(root, "1.0.2") == [True]
        assert (root / MARKER).is_symlink()
    finally:
        closed.chmod(0o700)


# GW-03: marker.exists() is False on a link loop (ELOOP), so the summary leaves it and the pair
# continues; the overlay's loop error must not roll the pair back.
def test_link_loop_is_absent_to_exists(tmp_path: Path) -> None:
    root = _home(tmp_path)
    _symlink(root / MARKER, MARKER)
    before = _image(root)
    assert execute(root, "1.0.2") == [True]
    assert (root / MARKER).is_symlink()
    assert os.readlink(root / MARKER) == MARKER  # noqa: PTH115 -- the literal link text
    assert _image(root) == before


def test_two_link_loop_is_absent_to_exists(tmp_path: Path) -> None:
    root = _home(tmp_path)
    _symlink(root / MARKER, "other")
    _symlink(root / "other", MARKER)
    assert execute(root, "0.21.5") == [True]
    assert (root / MARKER).is_symlink() and (root / "other").is_symlink()


class _Home:
    """A stored-fact stub: whether the entry exists and what `unlinkable` answers."""

    def __init__(self, exists: bool, unlinkable: bool | None) -> None:
        self.exists, self.answer = exists, unlinkable

    def info(self, rel: str, *, follow_symlinks: bool = True):
        return object() if self.exists else None

    def unlinkable(self, rel: str) -> bool | None:
        assert rel == MARKER
        return self.answer


@pytest.mark.parametrize(("exists", "unlinkable", "expected"), [
    (True, True, True), (True, False, False), (True, None, False), (False, True, False),
])
def test_only_a_known_unlink_is_acknowledged(exists: bool, unlinkable: bool | None, expected: bool) -> None:
    assert pending(_Home(exists, unlinkable), Mock()) is expected


# GW-01-NOTICE: save-result only. The bare marker owes nothing at plan time.
@pytest.mark.parametrize("target", TARGETS)
def test_notice_has_no_predicate(tmp_path: Path, target: str) -> None:
    id = "gateway-multiplex-rewritten"
    assert plan.NOTICES[id][1:4] == (PASS, TARGETS[0], RELEASES[-1])
    assert plan.NOTICE_TRIGGERS[id] == "save-result"
    root = _home(tmp_path)
    (root / MARKER).write_text(TEXT)
    installation = discover(root)
    found = evaluate_notices(installation, [_migration(target)], evidence=detect(installation))
    assert NOTICE not in _owed(found)


def test_rolled_back_pair_keeps_the_marker_and_reports_nothing(tmp_path: Path) -> None:
    root = _home(tmp_path)
    (root / MARKER).write_text(TEXT)

    def fail(ctx) -> None:
        assert not ctx.home.exists(MARKER)  # the removal is staged, the pair not committed
        raise api.UpgradeError("later step")

    installation, reporter = discover(root), Mock(spec=api.Reporter)
    later = api.Step("later", "later", "root", lambda ctx: True, fail)
    with pytest.raises(api.UpgradeError):
        run(installation, [_migration("1.0.2", later)], reporter=reporter, evidence=detect(installation))
    assert (root / MARKER).read_text() == TEXT
    assert _finished(reporter) == []


def test_failed_deletion_at_commit_reports_nothing_until_it_succeeds(tmp_path: Path, monkeypatch) -> None:
    # The entry becomes undeletable between the decision and the commit's rename.
    root = _home(tmp_path)
    (root / MARKER).write_text(TEXT)
    real = txn.replace

    def refuse(src: Path, dst: Path) -> None:
        if src == root / MARKER:
            raise PermissionError(src)
        real(src, dst)

    installation, reporter = discover(root), Mock(spec=api.Reporter)
    with monkeypatch.context() as patch:
        patch.setattr(txn, "replace", refuse)
        with pytest.raises((OSError, api.UpgradeError)):
            run(installation, [_migration("1.0.2")], reporter=reporter, evidence=detect(installation))
    assert (root / MARKER).read_text() == TEXT
    assert _finished(reporter) == []
    recovered = recover(discover(root), reporter=Mock(spec=api.Reporter))
    assert recovered and _owed(recovered.owed) == [NOTICE]
    assert not (root / MARKER).exists()
    assert execute(root, "1.0.2") == [True]


@pytest.mark.parametrize("pair", PAIRS)
def test_golden(pair: harness.Pair, tmp_path: Path) -> None:
    # No reference stage carries the marker (the DRIVER never rewrote a retired opt-out,
    # DRIVER.md:690), so the owned cell is the marker's absence and the rest is untouched.
    root = harness.stage(pair.lineage, pair.from_release, tmp_path / "source")
    assert not (root / MARKER).exists()
    owned = [harness.Owned(MARKER)]
    assert execute(root, pair.to_release) == [True]
    harness.assert_owned_matches(root, pair.lineage, pair.to_release, owned=owned)
    harness.assert_rest_untouched(
        root, pair.lineage, pair.from_release,
        owned=[*owned, harness.Owned(".upgrade"), harness.Owned(".upgrade/**")],
    )


def test_later_stages_through_final_release(tmp_path: Path) -> None:
    def seed(name: str) -> int:
        return RELEASES.index(name.removeprefix("fresh-"))

    lineages = sorted({p.lineage for p in PAIRS}, key=seed)
    chosen = [lineages[0], lineages[len(lineages) // 2], lineages[-1]]
    assert len(set(chosen)) == 3
    for lineage in chosen:
        stages = [p for p in PAIRS if p.lineage == lineage]
        root = harness.stage(lineage, stages[0].from_release, tmp_path / lineage)
        (root / MARKER).write_text(TEXT)
        before = _image(root)
        assert execute(root, stages[0].to_release) == [False]
        for p in stages[1:]:
            assert execute(root, p.to_release) == [True]
        assert stages[-1].to_release == RELEASES[-1]
        assert _image(root) == {k: v for k, v in before.items() if k != MARKER}


def test_recovers_after_commit_intent(tmp_path: Path) -> None:
    target = "1.0.2"
    root = _home(tmp_path)
    (root / MARKER).write_text(TEXT)
    before = _image(root)
    child = subprocess.run(
        [sys.executable, "-c", "from test_multiplex_summary import execute, Path, sys; "
         "execute(Path(sys.argv[1]), sys.argv[2])", str(root), target],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=60,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
             "HERMES_UPGRADE_CRASH_IN_OP": "0"},
    )
    assert child.returncode == 70, child.stderr
    recovered = recover(discover(root), reporter=Mock(spec=api.Reporter))
    assert recovered and recovered.outcome == "completed"
    assert _owed(recovered.owed) == [NOTICE]
    assert _image(root) == {k: v for k, v in before.items() if k != MARKER}
    assert execute(root, target) == [True]
