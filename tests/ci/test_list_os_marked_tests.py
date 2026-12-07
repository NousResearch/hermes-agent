"""Tests for scripts/ci/list_os_marked_tests.py.

The properties this tool must keep are "finds real gates", "refuses to emit
nothing", and "rejects unknown platforms" — the macOS lane imports exactly
what it emits, so under-selection silently drops coverage while
over-selection is corrected by the per-test host skips.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "list_os_marked_tests.py"


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=REPO_ROOT,
        check=False,
    )


def _write(root: Path, relpath: str, body: str) -> Path:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


@pytest.mark.parametrize("platform", ["linux", "macos", "windows"])
def test_finds_decorator_and_pytestmark_forms(tmp_path, platform):
    """Both the decorator form and module-level ``pytestmark`` are detected."""
    _write(
        tmp_path,
        "test_decorated.py",
        f'import pytest\n\n\n@pytest.mark.platforms("{platform}")\ndef test_x():\n    pass\n',
    )
    _write(
        tmp_path,
        "nested/test_module_level.py",
        f'import pytest\n\npytestmark = pytest.mark.platforms("{platform}")\n\n\ndef test_y():\n    pass\n',
    )
    # A file with no gate at all must not be selected.
    _write(tmp_path, "test_plain.py", "def test_z():\n    pass\n")
    # A platforms() file gating a DIFFERENT platform must not be selected.
    other = "windows" if platform != "windows" else "linux"
    _write(
        tmp_path,
        "test_other_platform.py",
        f'import pytest\n\n\n@pytest.mark.platforms("{other}")\ndef test_w():\n    pass\n',
    )
    # A bare identifier that merely LOOKS like the platform name must not
    # match — the spec has to appear inside the quoted string literal.
    _write(
        tmp_path,
        "test_bare_identifier.py",
        f"import pytest\n\n\n@pytest.mark.parametrize(\"kind\", [\"{platform}\"])\ndef test_v():\n    assert kind\n",
    )

    result = _run(platform, str(tmp_path))

    assert result.returncode == 0, result.stderr
    listed = result.stdout.split()
    assert any(p.endswith("test_decorated.py") for p in listed)
    assert any(p.endswith("test_module_level.py") for p in listed)
    assert not any(p.endswith("test_plain.py") for p in listed)
    assert not any(p.endswith("test_other_platform.py") for p in listed)
    assert not any(p.endswith("test_bare_identifier.py") for p in listed)


def test_negated_spec_lists_for_that_lane(tmp_path):
    """``platforms("not macos")`` lists the file for the macOS lane import.

    The script only decides which files are IMPORTED; the per-test host
    skips remain authoritative. A negated-spec file may still contain other
    tests, so it must be imported on the macOS lane — under-selecting is
    the failure mode this tool exists to prevent.
    """
    _write(
        tmp_path,
        "test_negated.py",
        'import pytest\n\n\n@pytest.mark.platforms("not macos")\ndef test_x():\n    pass\n',
    )

    result = _run("macos", str(tmp_path))

    assert result.returncode == 0, result.stderr
    listed = result.stdout.split()
    assert any(p.endswith("test_negated.py") for p in listed)


@pytest.mark.parametrize("spec,lanes", [
    ("posix", {"linux", "macos"}), ("any", {"linux", "macos", "windows"}),
    ("not linux", {"linux", "macos", "windows"}),  # admits the others; named lane keeps its import
    ("macos", {"macos"}),
])
def test_specs_resolve_to_every_lane_they_admit(tmp_path, spec, lanes):
    """The selector resolves specs like the conftest gate: ``platforms("posix")``
    files must reach the macOS lane, not just files spelling out ``"macos"``."""
    _write(
        tmp_path,
        "test_gated.py",
        f'import pytest\n\n\n@pytest.mark.platforms("{spec}")\ndef test_x():\n    pass\n',
    )
    for platform in ("linux", "macos", "windows"):
        result = _run(platform, str(tmp_path))
        listed = any(p.endswith("test_gated.py") for p in result.stdout.split())
        assert listed is (platform in lanes), (platform, result.stdout, result.stderr)


def test_unknown_platform_is_rejected(tmp_path):
    result = _run("amiga", str(tmp_path))
    assert result.returncode == 2
    assert "unknown platform" in result.stderr


def test_exits_nonzero_when_no_file_gates_on_the_platform(tmp_path):
    """A platform with zero gated files must fail, not emit nothing."""
    _write(
        tmp_path,
        "test_unrelated.py",
        'import pytest\n\n\n@pytest.mark.platforms("linux")\ndef test_x():\n    pass\n',
    )

    result = _run("macos", str(tmp_path))

    # No genuine match: the helper must fail rather than emit nothing.
    assert result.returncode != 0
    assert "no test files" in result.stderr


def test_rejects_missing_root():
    result = _run("macos", "/nonexistent/path/for/this/test")
    assert result.returncode == 2
    assert "no such directory" in result.stderr


def test_emits_repo_relative_posix_paths():
    """Output feeds a bash command line on the Windows runner, so separators
    must be POSIX and paths repo-relative.

    Asserted against the real ``tests/`` tree, which is the only case CI
    exercises — an out-of-repo root can't be made repo-relative and is
    emitted absolute instead.
    """
    result = _run("windows")

    assert result.returncode == 0, result.stderr
    listed = result.stdout.split()
    assert listed
    for line in listed:
        assert "\\" not in line
        assert not Path(line).is_absolute()


def test_real_tree_selects_files_for_every_platform():
    """Against the actual ``tests/`` tree each platform resolves to real files."""
    for platform in ("linux", "macos", "windows"):
        result = _run(platform)
        assert result.returncode == 0, (platform, result.stderr)
        assert result.stdout.split(), f"{platform} selected nothing in the real tree"


_GATE = 'pytest.mark.platforms("windows")'
_INTEGRATION = f"pytestmark = [{_GATE}, pytest.mark.integration]\n"


@pytest.mark.parametrize("module_body,dropped", [
    # Module-level integration: ``-m "platforms and not integration"`` deselects every test.
    (f"pytestmark = [{_GATE}, pytest.mark.integration]\n", True),
    (f"pytestmark = [{_GATE}, pytest.mark.integration(reason='e2e')]\n", True),
    (f"from pytest import mark\npytestmark = [{_GATE}, mark.integration]\n", True),
    (f"pytestmark: list = [{_GATE}, pytest.mark.integration]\n", True),
    # Some test can still be selected: the file must stay listed.
    (f"pytestmark = {_GATE}\n\n@pytest.mark.integration\ndef test_live(): pass\n", False),
    (f"pytestmark = [{_GATE}, pytest.mark.integration]\npytestmark = [{_GATE}]\n", False),
    (f"pytestmark = [{_GATE}, pytest.mark.integration] if LIVE else [{_GATE}]\n", False),
    (f"pytestmark = [{_GATE}, pytest.mark.skipif(True, reason='integration')]\n", False),
    # pytest rejects a tuple at collection: keep the file so the lane reports it.
    (f"pytestmark = ({_GATE}, pytest.mark.integration)\n", False),
    (f"def helper():\n    pytestmark = [{_GATE}, pytest.mark.integration]\n", False),
    # pytestmark referenced again in any form: keep the file (fail-open), even
    # where the mark would survive (``+=``), since the scan does not model it.
    (f"{_INTEGRATION}pytestmark.pop()\n", False),
    (f"{_INTEGRATION}pytestmark.remove(pytestmark[1])\n", False),
    (f"{_INTEGRATION}_marks = pytestmark\n_marks.clear()\n", False),
    (f"{_INTEGRATION}pytestmark += [pytest.mark.slow]\n", False),
    (f"{_INTEGRATION}if not LIVE:\n    pytestmark = [{_GATE}]\n", False),
    (f"{_INTEGRATION}try:\n    import live_backend\nexcept ImportError:\n    pytestmark = [{_GATE}]\n", False),
    (f"{_INTEGRATION}pytestmark, X = [{_GATE}], 1\n", False),
    (f"{_INTEGRATION}*_, pytestmark = 1, [{_GATE}]\n", False),
    (f"{_INTEGRATION}globals()[\"pytestmark\"] = [{_GATE}]\n", False),
    (f"{_INTEGRATION}import sys\nsetattr(sys.modules[__name__], 'pytestmark', [{_GATE}])\n", False),
    (f"{_INTEGRATION}del pytestmark\n", False),
    (f"{_INTEGRATION}import sys\nsys.modules[__name__].pytestmark = [{_GATE}]\n", False),
    (f"{_INTEGRATION}from live_marks import pytestmark\n", False),
    (f"{_INTEGRATION}try:\n    import live_backend\nexcept ImportError as pytestmark:\n    pass\n", False),
    (f"{_INTEGRATION}match {{}}:\n    case {{**pytestmark}}:\n        pass\n", False),
    (f"{_INTEGRATION}def _strip():\n    global pytestmark\n    pytestmark = [{_GATE}]\n_strip()\n", False),
    (f"{_INTEGRATION}from live_marks import LIVE_MARKS as pytestmark\n", False),
    (f"pytestmark = _marks = [{_GATE}, pytest.mark.integration]\n_marks.pop()\n", False),
    (f"pytestmark = [{_GATE}, marks.integration, cfg.marks.integration]\n", False),
    (f"pytestmark = [{_GATE}, other.mark.integration]\n", False),
    (f"pytestmark = [{_GATE}, pytest.marks.integration]\n", False),
    (f"{_INTEGRATION}def broken(:\n", False),
])
def test_skip_integration_modules_drops_only_files_whose_every_test_is_integration(
    tmp_path, module_body, dropped
):
    """The OS lane runs ``not integration``: a file is dropped only when no test of it can run."""
    _write(tmp_path, "test_subject.py", f"import pytest\nLIVE = False\n{module_body}\ndef test_x(): pass\n")
    _write(tmp_path, "test_anchor.py", f"import pytest\npytestmark = {_GATE}\ndef test_y(): pass\n")

    full = _run("windows", str(tmp_path))
    narrowed = _run("--skip-integration-modules", "windows", str(tmp_path))

    assert full.returncode == 0 and narrowed.returncode == 0, (full.stderr, narrowed.stderr)
    assert {Path(p).name for p in full.stdout.split()} == {"test_subject.py", "test_anchor.py"}
    expected = {"test_anchor.py"} if dropped else {"test_subject.py", "test_anchor.py"}
    assert {Path(p).name for p in narrowed.stdout.split()} == expected


def test_files_the_windows_lane_drops_still_collect():
    """No PR lane collects a dropped file any more (the E2E lanes run on release or dispatch
    only), so a collection error it gains (a renamed helper or fake, a bad mark) fails here."""
    full, narrowed = _run("windows"), _run("--skip-integration-modules", "windows")
    assert full.returncode == 0 and narrowed.returncode == 0, (full.stderr, narrowed.stderr)
    dropped = sorted(set(full.stdout.split()) - set(narrowed.stdout.split()))
    if dropped:  # no paths would collect the whole suite
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
             "-o", "addopts=", *dropped],
            capture_output=True, text=True, timeout=300, cwd=REPO_ROOT, check=False,
        )
        assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
