"""model-files: the enabled local runtime's start adopts per-profile GGUFs (0.21.6+); the model root is
never created offline (v2026.9.7 / v0.21.6 / v1.0.2 hermes_cli/local_runtime/bootstrap.py).
"""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Hold, Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.passes import model_files, plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine

PASS = "model-files"
TARGETS = [t for t in RELEASES if PASS in plan.PLANS.get(t, {})]
ADOPTING = [t for t in TARGETS if RELEASES.index(t) >= RELEASES.index("0.21.6")]
ENABLED = "local_runtime:\n  enabled: true\n"


def machine(**changes) -> Machine:
    base = replace(Machine.current(), umask=0o022, managed_file=lambda _: None, hermes_env=lambda _: None)
    return replace(base, **changes)


def apply(root: Path, before: str, after: str, *, fixed: Machine | None = None, holds: tuple = ()):
    binding = replace(model_files.BINDING, machine=fixed or machine())
    registry = Registry(plan.PLANS, plan.PASSES, {PASS: binding}, model_files.VARIANTS)
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(
        installation,
        [Migration(before, after, registry.steps(after), holds=holds)],
        reporter=reporter,
        evidence=detect(installation),
    )
    return result, [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


def require_symlinks(tmp_path: Path) -> None:
    # A standard Windows account may not create links (WinError 1314); the elevated run covers them.
    probe = tmp_path / ".link-probe"
    try:
        probe.symlink_to("missing")
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314 or isinstance(exc, (PermissionError, NotImplementedError)):
            pytest.skip("symbolic links are not available to this account")
        raise
    probe.unlink()


def unprivileged() -> None:
    if os.name == "nt" or os.geteuid() == 0:
        pytest.skip("POSIX permission bits do not restrict this account")


def tree(home: Path) -> dict[str, tuple]:
    out = {}
    for p in sorted(home.rglob("*")):
        rel = p.relative_to(home).as_posix()
        if not rel.startswith(".upgrade"):
            st = p.lstat()
            out[rel] = (st.st_mode, st.st_ino, p.read_bytes() if p.is_file() and not p.is_symlink() else None)
    return out


def profile(root: Path, name: str, files: dict[str, bytes], *, identity: str | None = "config.yaml") -> Path:
    home = root / "profiles" / name
    home.mkdir(parents=True)
    if identity:
        (home / identity).write_text("model: x\n")
    for rel, data in files.items():
        (home / "models" / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / "models" / rel).write_bytes(data)
    return home


@pytest.mark.parametrize("target", ADOPTING)
def test_adoption_by_sorted_profile(tmp_path, target):
    (tmp_path / "config.yaml").write_text(ENABLED)
    a = profile(tmp_path, "a", {"m.gguf": b"A", "assets/proj.gguf": b"P", "keep.txt": b"k"})
    b = profile(tmp_path, "b", {"m.gguf": b"B", "n-00001-of-00002.gguf": b"1", "assets/x.bin": b"x"})
    c = profile(tmp_path, "c", {"z.gguf": b"Z"})
    profile(tmp_path, "d", {"q.gguf": b"Q"}, identity=None)  # no identity marker: skipped
    profile(tmp_path, ".hidden", {"h.gguf": b"H"})  # dot name: skipped
    inode = (a / "models" / "m.gguf").stat().st_ino
    result, skipped = apply(tmp_path, RELEASES[RELEASES.index(target) - 1], target)
    assert skipped == [False] and not result.owed
    models = tmp_path / "models"
    assert sorted(p.name for p in models.iterdir()) == ["assets", "m.gguf", "n-00001-of-00002.gguf", "z.gguf"]
    assert (models / "m.gguf").read_bytes() == b"A" and (models / "m.gguf").stat().st_ino == inode  # a wins
    assert (models / "assets" / "proj.gguf").read_bytes() == b"P"
    assert sorted(p.name for p in (a / "models").iterdir()) == ["keep.txt"]  # assets emptied and removed
    assert sorted(p.name for p in (b / "models").iterdir()) == ["assets", "m.gguf"]  # namesake stays
    assert not (c / "models").exists()  # emptied: removed
    assert (tmp_path / "profiles" / "d" / "models" / "q.gguf").exists()
    assert (tmp_path / "profiles" / ".hidden" / "models" / "h.gguf").exists()
    if harness.compare_modes():
        assert models.stat().st_mode & 0o777 == 0o755
    image = tree(tmp_path)
    assert apply(tmp_path, RELEASES[RELEASES.index(target) - 1], target)[1] == [True]
    assert tree(tmp_path) == image


@pytest.mark.parametrize("target", [t for t in TARGETS if t not in ADOPTING])
def test_no_adoption_before_0_21_6_and_no_root(tmp_path, target):
    (tmp_path / "config.yaml").write_text(ENABLED)
    profile(tmp_path, "a", {"m.gguf": b"A"})
    image = tree(tmp_path)
    assert apply(tmp_path, RELEASES[RELEASES.index(target) - 1], target)[1] == [True]
    assert tree(tmp_path) == image


@pytest.mark.parametrize(
    "config,where,adopted",
    [
        (None, None, False),  # default: local_runtime.enabled false
        ("local_runtime:\n  enabled: false\n", "root", False),
        ("local_runtime:\n  enabled: 'no'\n", "root", True),  # a non-empty string is truthy in Python
        ("local_runtime: [1]\n", "root", False),  # .get raises: the boot thread logs and returns
        ("local_runtime:\n  enabled: true\n", "profile", True),  # any home's backend start
        ("local_runtime:\n  enabled: ${UNSET_NAME}\n", "root", False),  # unresolved: unknown
        ("- a list\n", "root", False),  # not a mapping: unknown
    ],
)
def test_enabled_gate(tmp_path, config, where, adopted):
    home = profile(tmp_path, "a", {"m.gguf": b"A"})
    if config is not None:
        (tmp_path / "config.yaml" if where == "root" else home / "config.yaml").write_text(config)
    result, skipped = apply(tmp_path, "0.21.5", "0.21.6")
    assert (tmp_path / "models" / "m.gguf").exists() is adopted
    assert skipped == [not adopted] and not result.owed  # no work is needed where nothing moves


@pytest.mark.parametrize("case", ["root-file", "models-link", "dest-dangling", "dest-present"])
def test_moves_the_release_cannot_make(tmp_path, case):
    if case in ("models-link", "dest-dangling"):
        require_symlinks(tmp_path)
    (tmp_path / "config.yaml").write_text(ENABLED)
    home = profile(tmp_path, "a", {"m.gguf": b"A"})
    if case == "root-file":
        (tmp_path / "models").write_text("")
    elif case == "models-link":
        (tmp_path / "elsewhere").mkdir()
        (tmp_path / "elsewhere" / "m.gguf").write_bytes(b"E")
        (home / "models" / "m.gguf").unlink()
        (home / "models").rmdir()
        (home / "models").symlink_to(tmp_path / "elsewhere")
    elif case == "dest-dangling":
        (tmp_path / "models").mkdir()
        (tmp_path / "models" / "m.gguf").symlink_to("missing.gguf")
    elif case == "dest-present":
        (tmp_path / "models").mkdir()
        (tmp_path / "models" / "m.gguf").write_bytes(b"R")
    result, _ = apply(tmp_path, "0.21.5", "0.21.6")
    if case == "models-link":
        # Files move out through the link; rmdir refuses the link itself.
        assert (tmp_path / "models" / "m.gguf").read_bytes() == b"E"
        assert (home / "models").is_symlink()
    elif case == "dest-dangling":
        # H10 (POSIX: os.rename would replace the link): left, and reported even with nothing else to do.
        # On Windows (the host machine's family) os.rename itself fails on the link: no report.
        assert (home / "models" / "m.gguf").exists()
        h10 = "H10: models/m.gguf is a dangling link; the profile's model was not moved."
        expected = [] if os.name == "nt" else [h10]
        assert [o.message for o in result.owed] == expected
    else:
        assert (home / "models" / "m.gguf").read_bytes() == b"A"


def test_windows_case_folding(tmp_path):
    (tmp_path / "config.yaml").write_text(ENABLED)
    profile(tmp_path, "a", {"Upper.GGUF": b"U", "lower.txt": b"l"})
    apply(tmp_path, "0.21.5", "0.21.6", fixed=machine(family="win32"))
    assert (tmp_path / "models" / "Upper.GGUF").read_bytes() == b"U"


def test_posix_is_case_sensitive(tmp_path):
    (tmp_path / "config.yaml").write_text(ENABLED)
    home = profile(tmp_path, "a", {"Upper.GGUF": b"U"})
    apply(tmp_path, "0.21.5", "0.21.6", fixed=machine(family="linux"))
    assert (home / "models" / "Upper.GGUF").exists() and not (tmp_path / "models").exists()


def test_later_targets_skip(tmp_path):
    (tmp_path / "config.yaml").write_text(ENABLED)
    profile(tmp_path, "a", {"m.gguf": b"A"})
    apply(tmp_path, "0.21.5", "0.21.6")
    image = tree(tmp_path)
    for after in ADOPTING[1:]:
        assert apply(tmp_path, RELEASES[RELEASES.index(after) - 1], after)[1] == [True]
    assert tree(tmp_path) == image


def enable(root: Path) -> None:
    path = root / "config.yaml"
    text = path.read_text() if path.exists() else ""
    path.write_text(text + ("" if not text or text.endswith("\n") else "\n") + ENABLED)


def golden_owned() -> list:
    return [
        harness.Owned("models"),
        harness.Owned("models/**"),
        harness.Owned("profiles/fixture/models"),
        harness.Owned("profiles/fixture/models/**"),
        harness.Owned("config.yaml"),
    ]


@pytest.mark.parametrize("pair", harness.pairs("0.21.6"), ids=str)
def test_golden(tmp_path, pair):
    lineage, before, after = pair
    root = harness.stage(lineage, before, tmp_path)
    # The reference driver called adopt_legacy_models() without the enabled gate (DRIVER.md: model-files
    # NOT EXERCISED, 'only adoption'). Disabled (the stored state): nothing moves.
    image = tree(root)
    assert all(apply(root, before, after)[1])
    assert tree(root) == image
    # Enabled (the gate the release reads): the adoption equals the reference's on the owned paths.
    enable(root)
    apply(root, before, after)
    harness.assert_owned_matches(root, lineage, after, owned=golden_owned()[:-1])
    harness.assert_rest_untouched(
        root,
        lineage,
        before,
        owned=[*golden_owned(), harness.Owned(".upgrade"), harness.Owned(".upgrade/**")],
    )


def test_crash_after_commit_intent_recovers(tmp_path):
    lineage, before, after = next(p for p in harness.pairs("0.21.6", "rich") if p.lineage == "0.21.5")
    root = harness.stage(lineage, before, tmp_path)
    enable(root)
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_model_files import apply,Path,sys; apply(Path(sys.argv[1]),*sys.argv[2:])",
            str(root),
            before,
            after,
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=60,
        check=False,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            "HERMES_UPGRADE_CRASH_IN_OP": "1",
        },
    )
    assert child.returncode == 70, child.stderr
    outcome = recover(discover(root), reporter=Mock(spec=Reporter))
    assert outcome and outcome.outcome == "completed"
    harness.assert_owned_matches(root, lineage, after, owned=golden_owned()[:-1])
    assert all(apply(root, before, after)[1])


# --- fix round DP1, DP2, DP3, DP8 (review-passes-desktop/REVIEW.md) ---


@pytest.mark.parametrize("hidden", [".hermes-upgrade-notes", ".upgrade"])
def test_models_directory_with_any_child_is_not_removed(tmp_path, hidden):
    # DP1: v0.21.6 bootstrap.py:128-130 rmdir() refuses a directory with any entry, hidden ones too.
    (tmp_path / "config.yaml").write_text(ENABLED)
    home = profile(tmp_path, "p", {"m.gguf": b"M", f"assets/{hidden}": b"user text"})
    (home / "models" / hidden).write_text("user text")
    result, skipped = apply(tmp_path, "0.21.5", "0.21.6")
    assert skipped == [False] and not result.owed
    assert (tmp_path / "models" / "m.gguf").read_bytes() == b"M"
    assert (home / "models" / hidden).read_text() == "user text"
    assert (home / "models" / "assets" / hidden).read_text() == "user text"
    image = tree(tmp_path)
    assert apply(tmp_path, "0.21.5", "0.21.6")[1] == [True]
    assert tree(tmp_path) == image


def test_denied_rename_is_logged_and_left(tmp_path):
    # DP2: os.rename raising PermissionError is caught per file (bootstrap.py:119-127); the others move.
    unprivileged()
    (tmp_path / "config.yaml").write_text(ENABLED)
    profile(tmp_path, "good", {"good.gguf": b"G"})
    locked = profile(tmp_path, "locked", {"locked.gguf": b"L"}) / "models"
    locked.chmod(0o500)
    try:
        result, skipped = apply(tmp_path, "0.21.5", "0.21.6")
        assert skipped == [False] and not result.owed
        assert (tmp_path / "models" / "good.gguf").read_bytes() == b"G"
        assert (locked / "locked.gguf").read_bytes() == b"L"
        assert apply(tmp_path, "0.21.5", "0.21.6")[1] == [True]
    finally:
        locked.chmod(0o700)


def test_denied_rename_still_makes_the_destination_directory(tmp_path):
    # DP2: dest_dir.mkdir(parents=True, exist_ok=True) runs before the rename that then fails.
    unprivileged()
    (tmp_path / "config.yaml").write_text(ENABLED)
    locked = profile(tmp_path, "locked", {"locked.gguf": b"L"}) / "models"
    locked.chmod(0o500)
    try:
        result, skipped = apply(tmp_path, "0.21.5", "0.21.6")
        assert skipped == [False] and not result.owed
        assert (tmp_path / "models").is_dir() and not any((tmp_path / "models").iterdir())
        assert (locked / "locked.gguf").read_bytes() == b"L"
    finally:
        locked.chmod(0o700)


def test_aliased_assets_directory_is_walked_sequentially(tmp_path):
    # DP3: a/models/assets -> ../../b/models. The release moves b's m.gguf while walking a's assets;
    # b's own listing then no longer has it (the walk mutates as it goes, bootstrap.py:109-130).
    require_symlinks(tmp_path)
    (tmp_path / "config.yaml").write_text(ENABLED)
    a = profile(tmp_path, "a", {})
    (a / "models").mkdir()
    b = profile(tmp_path, "b", {"m.gguf": b"B"})
    (a / "models" / "assets").symlink_to(Path("..") / ".." / "b" / "models", target_is_directory=True)
    result, skipped = apply(tmp_path, "0.21.5", "0.21.6")
    assert skipped == [False] and not result.owed
    assert (tmp_path / "models" / "assets" / "m.gguf").read_bytes() == b"B"
    assert not (tmp_path / "models" / "m.gguf").exists()
    assert (a / "models" / "assets").is_symlink()  # rmdir refuses the link
    assert not (b / "models").exists()  # emptied by a's walk, removed by b's
    image = tree(tmp_path)
    assert apply(tmp_path, "0.21.5", "0.21.6")[1] == [True]
    assert tree(tmp_path) == image


def test_dangling_destination_on_windows_is_the_release_own_failure(tmp_path):
    # On Windows os.rename raises FileExistsError onto any entry: caught, nothing owed (no H10).
    require_symlinks(tmp_path)
    (tmp_path / "config.yaml").write_text(ENABLED)
    home = profile(tmp_path, "a", {"m.gguf": b"A"})
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "m.gguf").symlink_to("missing.gguf")
    result, skipped = apply(tmp_path, "0.21.5", "0.21.6", fixed=machine(family="win32"))
    assert skipped == [True] and not result.owed
    assert (home / "models" / "m.gguf").read_bytes() == b"A"


# --- second fix round DP2, DP3 (review-desktop-fix/REVIEW.md) ---


@pytest.mark.parametrize("content", [False, True])
def test_unreadable_models_directory_affects_only_itself(tmp_path, content):
    # DP2: profiles/a/models at 0300 cannot be listed; glob() yields nothing there and the
    # suppressed rmdir removes it only when it is empty (v0.21.6 bootstrap.py:109-130). b still moves.
    unprivileged()
    (tmp_path / "config.yaml").write_text(ENABLED)
    a = profile(tmp_path, "a", {"x.gguf": b"X"} if content else {}) / "models"
    a.mkdir(exist_ok=True)
    profile(tmp_path, "b", {"good.gguf": b"G"})
    a.chmod(0o300)
    try:
        result, skipped = apply(tmp_path, "0.21.5", "0.21.6")
        assert skipped == [False] and not result.owed
        assert (tmp_path / "models" / "good.gguf").read_bytes() == b"G"
        assert a.exists() is content  # native rmdir removes the empty one, refuses the other
        if content:
            a.chmod(0o700)
            assert (a / "x.gguf").read_bytes() == b"X"
    finally:
        if a.exists():
            a.chmod(0o700)


def test_unlistable_empty_models_directory_alone_is_no_planned_work(tmp_path):
    # Unknown emptiness is never planned work on its own (no step that is needed forever).
    unprivileged()
    (tmp_path / "config.yaml").write_text(ENABLED)
    a = profile(tmp_path, "a", {}) / "models"
    a.mkdir()
    (a / "x.txt").write_text("x")
    a.chmod(0o300)
    try:
        assert apply(tmp_path, "0.21.5", "0.21.6")[1] == [True]
    finally:
        a.chmod(0o700)
    assert (a / "x.txt").read_text() == "x"


def test_alias_into_a_held_home_leaves_it_and_others_proceed(tmp_path):
    # DP3: a/models/assets -> ../../b/models with b held. The physical source is in b: left intact
    # (no rollback); c's ordinary model moves.
    require_symlinks(tmp_path)
    (tmp_path / "config.yaml").write_text(ENABLED)
    a = profile(tmp_path, "a", {})
    (a / "models").mkdir()
    b = profile(tmp_path, "b", {"held.gguf": b"H"})
    profile(tmp_path, "c", {"good.gguf": b"G"})
    (a / "models" / "assets").symlink_to(Path("..") / ".." / "b" / "models", target_is_directory=True)
    hold = Hold("fixture", lambda home: "held for fixture" if home.profile == "b" else None)
    result, skipped = apply(tmp_path, "0.21.5", "0.21.6", holds=(hold,))
    assert skipped == [False]
    assert [o.kind for o in result.owed] == ["held"]
    assert (b / "models" / "held.gguf").read_bytes() == b"H"
    assert not (tmp_path / "models" / "assets").exists()
    assert (tmp_path / "models" / "good.gguf").read_bytes() == b"G"
    assert (a / "models" / "assets").is_symlink()


def test_profile_models_link_into_a_held_home_is_left(tmp_path):
    # DP3: the whole models directory of a is an alias of held b's.
    require_symlinks(tmp_path)
    (tmp_path / "config.yaml").write_text(ENABLED)
    a = profile(tmp_path, "a", {})
    b = profile(tmp_path, "b", {"held.gguf": b"H"})
    profile(tmp_path, "c", {"good.gguf": b"G"})
    (a / "models").symlink_to(Path("..") / "b" / "models", target_is_directory=True)
    hold = Hold("fixture", lambda home: "held for fixture" if home.profile == "b" else None)
    _, skipped = apply(tmp_path, "0.21.5", "0.21.6", holds=(hold,))
    assert skipped == [False]
    assert (b / "models" / "held.gguf").read_bytes() == b"H"
    assert (tmp_path / "models" / "good.gguf").read_bytes() == b"G"
    assert not (tmp_path / "models" / "held.gguf").exists()
