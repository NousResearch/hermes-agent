"""Tests for the launch-time stale-bytecode sweep (checkout fingerprint guard).

Bug class: the checkout's ``.py`` files change (``hermes update``, manual
``git pull``, ZIP update) while ``__pycache__`` retains bytecode compiled
from the previous revision; the next process to import trusts the stale
``.pyc`` and dies with ``cannot import name ...`` (#6207, #60242).

The launch-time guard compares the current checkout fingerprint against the
last-validated stamp and sweeps ``__pycache__`` once when they diverge —
covering paths no update-time clear can reach (manual pulls, pre-hardening
updaters).
"""

from pathlib import Path

import pytest

from hermes_cli import main as hermes_main
from hermes_cli import main_web_build


def _make_repo(tmp_path: Path, sha: str = "a" * 40) -> Path:
    """Minimal git checkout layout that _read_git_revision_fingerprint groks."""
    repo = tmp_path / "repo"
    git_dir = repo / ".git"
    (git_dir / "refs" / "heads").mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (git_dir / "refs" / "heads" / "main").write_text(sha + "\n", encoding="utf-8")
    return repo


def _make_pycache(repo: Path, subdir: str = "hermes_cli") -> Path:
    cache = repo / subdir / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "main.cpython-311.pyc").write_bytes(b"stale")
    return cache


def test_sweep_clears_pycache_when_checkout_changed(monkeypatch, tmp_path):
    repo = _make_repo(tmp_path, sha="b" * 40)
    cache = _make_pycache(repo)
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)
    # Stamp records a different (older) fingerprint.
    (repo / main_web_build._BYTECODE_FINGERPRINT_FILE).write_text(
        "git:refs/heads/main:" + "a" * 40, encoding="utf-8"
    )

    hermes_main._sweep_stale_bytecode_if_checkout_changed()

    assert not cache.exists()
    # Stamp updated to the current fingerprint.
    recorded = (repo / main_web_build._BYTECODE_FINGERPRINT_FILE).read_text(encoding="utf-8")
    assert recorded.strip().endswith("b" * 40)







# ---------------------------------------------------------------------------
# Plugin-update sibling site: __pycache__ under ~/.hermes/plugins/<name>
# ---------------------------------------------------------------------------

def test_clear_plugin_bytecode_removes_nested_caches(tmp_path):
    from hermes_cli import plugins_cmd

    plugin = tmp_path / "myplugin"
    top = plugin / "__pycache__"
    nested = plugin / "sub" / "__pycache__"
    top.mkdir(parents=True)
    nested.mkdir(parents=True)
    (top / "a.pyc").write_bytes(b"stale")
    (nested / "b.pyc").write_bytes(b"stale")

    removed = plugins_cmd._clear_plugin_bytecode(plugin)

    assert removed == 2
    assert not top.exists()
    assert not nested.exists()




def test_a_package_the_checkout_moved_leaves_no_directory_behind(monkeypatch, tmp_path):
    """Git removes a moved package's files but keeps its directory while ``__pycache__`` is in it;
    the sweep emptied it, and the empty directory imported as a namespace package that hid the
    package's new location. A directory that still holds a user's file is kept."""
    import subprocess

    repo = tmp_path / "repo"

    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    (repo / "pkg" / "sub").mkdir(parents=True)
    (repo / "notes").mkdir()
    for rel in ("pkg/__init__.py", "pkg/sub/__init__.py", "notes/__init__.py", "kept.py"):
        (repo / rel).write_text("x = 1\n", encoding="utf-8")
    git("init", "-q", "-b", "main")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "Test")
    git("add", ".")
    git("commit", "-qm", "flat")
    flat = git("rev-parse", "HEAD")
    (repo / "src").mkdir()
    git("mv", "pkg", "src/pkg")
    git("rm", "-q", "notes/__init__.py")
    git("commit", "-qm", "move pkg under src")
    git("checkout", "-q", "--detach", flat)
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)
    hermes_main._sweep_stale_bytecode_if_checkout_changed()
    for cache in ("pkg/__pycache__", "pkg/sub/__pycache__", "notes/__pycache__"):
        (repo / cache).mkdir()
        (repo / cache / "m.cpython-311.pyc").write_bytes(b"stale")
    (repo / "notes" / "mine.txt").write_text("user file\n", encoding="utf-8")
    git("checkout", "-q", "main")
    assert (repo / "pkg" / "sub").is_dir(), "sanity: git leaves the directory while __pycache__ is in it"

    hermes_main._sweep_stale_bytecode_if_checkout_changed()

    assert not (repo / "pkg").exists()
    assert (repo / "notes" / "mine.txt").is_file()
    assert (repo / "src" / "pkg" / "sub" / "__init__.py").is_file()


def test_a_sweep_that_cannot_list_dropped_files_keeps_the_old_fingerprint(monkeypatch, tmp_path):
    """A failed ``git diff`` used to count as "nothing to prune", and the new fingerprint then hid the
    old commit from every later sweep. The old fingerprint stays, so the next launch retries."""
    import subprocess

    from hermes_cli import main_web_build as build

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.email=t@e.invalid", "-c", "user.name=T", "commit", "-q",
                    "--allow-empty", "-m", "c"], cwd=repo, check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True,
                          text=True).stdout.strip()
    recorded = f"git:refs/heads/main:{head}"
    (repo / build._BYTECODE_FINGERPRINT_FILE).write_text(recorded, encoding="utf-8")
    (repo / ".git" / "refs" / "heads" / "main").write_text("b" * 40 + "\n", encoding="utf-8")
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)

    hermes_main._sweep_stale_bytecode_if_checkout_changed()

    assert (repo / build._BYTECODE_FINGERPRINT_FILE).read_text(encoding="utf-8") == recorded


@pytest.mark.platforms("linux")
def test_dropped_directory_keeps_exact_filename_bytes(monkeypatch, tmp_path):
    import os
    import subprocess

    repo = tmp_path / "repo"
    dropped = repo / os.fsdecode(b"old-\xff")
    dropped.mkdir(parents=True)
    (dropped / "__init__.py").write_text("", encoding="utf-8")

    def git(*args):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, timeout=30)

    git("init", "-q", "-b", "main")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "Test")
    git("add", ".")
    git("commit", "-qm", "before")
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)
    hermes_main._sweep_stale_bytecode_if_checkout_changed()
    _make_pycache(repo, dropped.name)
    git("rm", "--", f"{dropped.name}/__init__.py")
    git("commit", "-qm", "drop package")
    unrelated = repo / "old-\ufffd"
    unrelated.mkdir()

    hermes_main._sweep_stale_bytecode_if_checkout_changed()

    assert unrelated.is_dir(), "lossy decoding must not target a different directory"
    assert not dropped.exists()


# ---------------------------------------------------------------------------
# Post-update sweep: precompile runtime bytecode after clearing __pycache__
# (Regression for #166346)
# ---------------------------------------------------------------------------

@pytest.mark.platforms("posix")
def test_update_bytecode_sweep_precompiles_runtime_packages_and_skips_tests(monkeypatch, tmp_path):
    """``_sweep_bytecode_after_update`` clears stale caches and precompiles runtime
    modules source-adjacent even when the completion process runs with a temporary
    ``sys.pycache_prefix`` or ``PYTHONDONTWRITEBYTECODE=1``."""
    import importlib.util
    import sys

    from hermes_cli import update_cmd_maint

    repo = _make_repo(tmp_path, sha="c" * 40)
    stale_cache = _make_pycache(repo)
    (repo / "hermes_cli" / "__init__.py").write_text("", encoding="utf-8")
    mod = repo / "hermes_cli" / "sample.py"
    mod.write_text("VALUE = 1\n", encoding="utf-8")
    root_mod = repo / "cli.py"
    root_mod.write_text("ENTRY = 2\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "__init__.py").write_text("", encoding="utf-8")
    test_mod = repo / "tests" / "test_sample.py"
    test_mod.write_text("def test_ok(): assert True\n", encoding="utf-8")

    expected_mod_pyc = Path(importlib.util.cache_from_source(str(mod)))
    expected_root_pyc = Path(importlib.util.cache_from_source(str(root_mod)))
    temp_cache = tmp_path / "ephemeral-pycache"

    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)
    monkeypatch.setattr(hermes_main, "_refresh_bootstrap_cache_scripts", lambda branch: None)
    monkeypatch.setattr(sys, "pycache_prefix", str(temp_cache))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(temp_cache))

    update_cmd_maint._sweep_bytecode_after_update("main")

    assert not (stale_cache / "main.cpython-311.pyc").exists()
    assert expected_mod_pyc.is_file()
    assert expected_root_pyc.is_file()
    assert not (repo / "tests" / "__pycache__").exists()
    assert not any(
        p.name.startswith(("sample.", "cli."))
        for p in (temp_cache.rglob("*.pyc") if temp_cache.exists() else ())
    )
    recorded = (repo / main_web_build._BYTECODE_FINGERPRINT_FILE).read_text(encoding="utf-8")
    assert recorded.strip().endswith("c" * 40)


@pytest.mark.platforms("posix")
def test_update_bytecode_sweep_best_effort_when_precompile_fails(monkeypatch, tmp_path, capsys):
    """A precompile failure never reverts the fingerprint stamp or records a bytecode_sweep follow-up."""
    from hermes_cli import update_cmd_maint, update_receipt

    repo = _make_repo(tmp_path, sha="d" * 40)
    stale_cache = _make_pycache(repo)
    (repo / "hermes_cli" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "hermes_cli" / "broken.py").write_text("def broken(:\n", encoding="utf-8")

    followups: list[tuple[str, str]] = []
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)
    monkeypatch.setattr(hermes_main, "_refresh_bootstrap_cache_scripts", lambda branch: None)
    monkeypatch.setattr(update_receipt, "record_followup", lambda step, reason, **kw: followups.append((step, reason)))

    update_cmd_maint._sweep_bytecode_after_update("main")

    assert not (stale_cache / "main.cpython-311.pyc").exists()
    assert not followups
    assert "Precompiled" not in capsys.readouterr().out
    recorded = (repo / main_web_build._BYTECODE_FINGERPRINT_FILE).read_text(encoding="utf-8")
    assert recorded.strip().endswith("d" * 40)


@pytest.mark.platforms("posix")
def test_update_keeps_unchanged_bytecode_and_invalidates_both_sides_of_move(tmp_path, monkeypatch):
    import subprocess
    from hermes_cli import update_cmd_maint as maint

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", tmp_path)
    git("init", "-q")
    for name in ("keep", "move"):
        (tmp_path / f"{name}.py").write_text("x = 1\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "initial")
    maint._refresh_checkout_bytecode(tmp_path)
    cache = tmp_path / "__pycache__"
    keep = next(cache.glob("keep.*.pyc"))
    original = keep.stat().st_mtime_ns
    git("mv", "move.py", "new.py")
    git("commit", "-qm", "rename")
    maint._refresh_checkout_bytecode(tmp_path)
    assert not list(cache.glob("move.*.pyc"))
    assert list(cache.glob("new.*.pyc"))
    assert keep.stat().st_mtime_ns == original
    monkeypatch.setattr(maint, "_changed_python_files", lambda *_: pytest.fail("unchanged revision"))
    maint._refresh_checkout_bytecode(tmp_path)


@pytest.mark.platforms("posix")
def test_update_falls_back_to_full_sweep_when_python_working_tree_is_dirty(tmp_path, monkeypatch):
    """Unstaged or autostash-restored ``.py`` edits are absent from ``git diff <since> HEAD``."""
    import subprocess
    from hermes_cli import update_cmd_maint as maint

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", tmp_path)
    git("init", "-q")
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "initial")
    maint._refresh_checkout_bytecode(tmp_path)

    stale = pkg / "__pycache__" / "ghost.cpython-311.pyc"
    stale.write_bytes(b"stale")
    (pkg / "mod.py").write_text("VALUE = 2\n", encoding="utf-8")
    monkeypatch.setattr(maint, "_changed_python_files", lambda *_: pytest.fail("dirty tree must full-sweep"))

    maint._refresh_checkout_bytecode(tmp_path)

    assert not stale.exists(), "dirty .py tree must clear stale __pycache__ even when HEAD did not move"
    assert list((pkg / "__pycache__").glob("mod.*.pyc"))


@pytest.mark.platforms("posix")
def test_incremental_compile_handles_eight_plus_changed_files_in_parallel(tmp_path, monkeypatch):
    """C1: incremental compiles of 8+ changed files use the parallel worker path and compile every valid file."""
    import importlib.util
    import subprocess
    from hermes_cli import _bytecode_sweep as sweep
    from hermes_cli import update_cmd_maint as maint

    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
            cwd=tmp_path, check=True, capture_output=True,
        )

    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", tmp_path)
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "untouched.py").write_text("KEEP = 1\n", encoding="utf-8")
    for i in range(10):
        (pkg / f"m{i}.py").write_text(f"VAL = {i}\n", encoding="utf-8")
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "initial")
    maint._refresh_checkout_bytecode(tmp_path)

    untouched_pyc = Path(importlib.util.cache_from_source(str(pkg / "untouched.py")))
    original_mtime = untouched_pyc.stat().st_mtime_ns
    for i in range(10):
        (pkg / f"m{i}.py").write_text(f"VAL = {i + 100}\n", encoding="utf-8")
    (pkg / "m10.py").write_text("VAL = 110\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "update 11 files")

    maint._refresh_checkout_bytecode(tmp_path)

    assert untouched_pyc.stat().st_mtime_ns == original_mtime
    for i in range(11):
        assert Path(importlib.util.cache_from_source(str(pkg / f"m{i}.py"))).is_file()
    assert (tmp_path / sweep.BYTECODE_COMPILED_FILE).read_text(encoding="utf-8").endswith(
        git_head := subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()
    )
    assert (tmp_path / main_web_build._BYTECODE_FINGERPRINT_FILE).read_text(encoding="utf-8").strip().endswith(git_head)


@pytest.mark.platforms("posix")
def test_launch_sweep_or_failed_compile_does_not_skip_updater_precompile(tmp_path, monkeypatch):
    """C4: ``.bytecode-fingerprint`` records sweep completion; ``.bytecode-compiled`` gates early return."""
    import importlib.util
    import subprocess
    from hermes_cli import _bytecode_sweep as sweep
    from hermes_cli import update_cmd_maint as maint

    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
            cwd=tmp_path, check=True, capture_output=True,
        )

    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", tmp_path)
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod = pkg / "mod.py"
    mod.write_text("VALUE = 1\n", encoding="utf-8")
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "initial")

    # Launch sweep stamps .bytecode-fingerprint without compiling.
    hermes_main._sweep_stale_bytecode_if_checkout_changed()
    mod_pyc = Path(importlib.util.cache_from_source(str(mod)))
    assert not mod_pyc.exists()
    assert not (tmp_path / sweep.BYTECODE_COMPILED_FILE).exists()

    # Updater must NOT treat the launch sweep stamp as compiled.
    maint._refresh_checkout_bytecode(tmp_path)
    assert mod_pyc.is_file()
    assert (tmp_path / sweep.BYTECODE_COMPILED_FILE).is_file()

    # A failed compile leaves .bytecode-compiled stale so a retry still compiles.
    broken = pkg / "broken.py"
    broken.write_text("def broken(:\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "add broken")
    maint._refresh_checkout_bytecode(tmp_path)
    head_broken = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()
    assert not (tmp_path / sweep.BYTECODE_COMPILED_FILE).read_text(encoding="utf-8").endswith(head_broken)

    broken.write_text("def fixed(): return 1\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "fix broken")
    maint._refresh_checkout_bytecode(tmp_path)
    assert Path(importlib.util.cache_from_source(str(broken))).is_file()
    head_fixed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()
    assert (tmp_path / sweep.BYTECODE_COMPILED_FILE).read_text(encoding="utf-8").endswith(head_fixed)


def test_alternating_interpreter_cache_tags_do_not_wipe_pycache_at_launch(tmp_path, monkeypatch):
    """C5: ``.bytecode-fingerprint`` is revision-only so alternating Python ABIs share __pycache__."""
    import sys

    repo = _make_repo(tmp_path, sha="e" * 40)
    cache = _make_pycache(repo)
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)
    hermes_main._record_bytecode_fingerprint()
    recorded = (repo / main_web_build._BYTECODE_FINGERPRINT_FILE).read_text(encoding="utf-8").strip()
    assert recorded == "git:refs/heads/main:" + "e" * 40

    monkeypatch.setattr(sys.implementation, "cache_tag", "cpython-399")
    hermes_main._sweep_stale_bytecode_if_checkout_changed()

    assert (cache / "main.cpython-311.pyc").is_file()


@pytest.mark.platforms("posix")
def test_bytecode_compiled_stamp_is_gitignored_by_repo_gitignore(tmp_path, monkeypatch):
    """R2-1: a sweep using the real repo ``.gitignore`` leaves ``git status --porcelain`` clean."""
    import shutil
    import subprocess
    from hermes_cli import _bytecode_sweep as sweep
    from hermes_cli import update_cmd_maint as maint

    repo_gitignore = Path(__file__).resolve().parents[2] / ".gitignore"
    shutil.copy2(repo_gitignore, tmp_path / ".gitignore")
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "mod.py").write_text("X = 1\n", encoding="utf-8")

    def git(*args):
        return subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
            cwd=tmp_path, check=True, capture_output=True, text=True,
        ).stdout

    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "initial")
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", tmp_path)

    maint._refresh_checkout_bytecode(tmp_path)

    assert (tmp_path / sweep.BYTECODE_FINGERPRINT_FILE).is_file()
    assert (tmp_path / sweep.BYTECODE_COMPILED_FILE).is_file()
    assert git("status", "--porcelain") == ""


@pytest.mark.platforms("posix")
def test_unresolved_fingerprint_always_full_sweeps_and_never_stamps_compiled(tmp_path, monkeypatch):
    """R2-2: reftable/unresolved fingerprints (``git:<ref>:unresolved``) must not early-return."""
    import importlib.util
    import os
    from hermes_cli import _bytecode_sweep as sweep
    from hermes_cli import update_cmd_maint as maint

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod = pkg / "mod.py"
    mod.write_text("Y = 1\n", encoding="utf-8")
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(main_web_build, "_bytecode_fingerprint", lambda _root: "git:refs/heads/.invalid:unresolved")

    maint._refresh_checkout_bytecode(tmp_path)
    pyc = Path(importlib.util.cache_from_source(str(mod)))
    assert pyc.is_file()
    assert not (tmp_path / sweep.BYTECODE_COMPILED_FILE).exists()

    # Same-size edit with preserved mtime: a skipped sweep would leave stale bytecode behind.
    st = mod.stat()
    mod.write_text("Y = 2\n", encoding="utf-8")
    os.utime(mod, ns=(st.st_atime_ns, st.st_mtime_ns))
    clear_calls: list[Path] = []
    real_clear = hermes_main._clear_bytecode_cache
    monkeypatch.setattr(hermes_main, "_clear_bytecode_cache", lambda r: (clear_calls.append(r), real_clear(r))[1])

    maint._refresh_checkout_bytecode(tmp_path)

    assert clear_calls == [tmp_path]
    assert not (tmp_path / sweep.BYTECODE_COMPILED_FILE).exists()
    spec = importlib.util.spec_from_file_location("unresolved_mod_probe", str(mod))
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    assert loaded.Y == 2


@pytest.mark.platforms("posix")
def test_launch_sweep_clears_compiled_stamp_so_checkout_roundtrip_recompiles(tmp_path, monkeypatch):
    """R2-4: clearing __pycache__ at launch drops ``.bytecode-compiled`` so A -> X -> A recompiles."""
    import importlib.util
    import subprocess
    from hermes_cli import _bytecode_sweep as sweep
    from hermes_cli import update_cmd_maint as maint

    def git(*args):
        return subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
            cwd=tmp_path, check=True, capture_output=True, text=True,
        ).stdout.strip()

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod = pkg / "mod.py"
    mod.write_text("V = 1\n", encoding="utf-8")
    git("init", "-q", "-b", "main")
    git("add", ".")
    git("commit", "-qm", "commit A")
    sha_a = git("rev-parse", "HEAD")
    mod.write_text("V = 2\n", encoding="utf-8")
    git("commit", "-qam", "commit X")
    sha_x = git("rev-parse", "HEAD")

    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", tmp_path)
    git("checkout", "-q", sha_a)
    maint._refresh_checkout_bytecode(tmp_path)
    pyc = Path(importlib.util.cache_from_source(str(mod)))
    assert pyc.is_file()
    assert (tmp_path / sweep.BYTECODE_COMPILED_FILE).is_file()

    # Check out X and launch (clears cache + drops .bytecode-compiled), then back to A and launch.
    git("checkout", "-q", sha_x)
    hermes_main._sweep_stale_bytecode_if_checkout_changed()
    assert not (tmp_path / sweep.BYTECODE_COMPILED_FILE).exists()
    git("checkout", "-q", sha_a)
    hermes_main._sweep_stale_bytecode_if_checkout_changed()
    assert not pyc.exists()

    # Updater must not trust the stale fingerprint as compiled; it must recompile.
    maint._refresh_checkout_bytecode(tmp_path)
    assert pyc.is_file()
    assert (tmp_path / sweep.BYTECODE_COMPILED_FILE).read_text(encoding="utf-8").endswith(sha_a)
