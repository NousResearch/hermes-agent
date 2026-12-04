"""Windows two-tier uv-cache seeding and transport-failure promotion contracts.

Online Windows bundle rebuilds seed only bundled sdist builds (``sdists-v*``,
``git-v*``, ``interpreter-v*``, root metadata, and the ``archive-v0/`` buckets
referenced by those sdists) rather than copying ~35k unpacked wheel files under
Windows Defender. Explicit ``--offline`` calls, 0-arg ``uv_cache_dir()``, and
non-Windows platforms keep the full merge, and an online Windows sync whose
download fails promotes once to the full payload cache and retries.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from pm import environment, packages, paths
from pm.environment import (
    BuildFailure,
    PythonEnvironment,
    ResolutionConflict,
    _is_transport_failure,
    _run_streaming,
    _use_selective_uv_cache_seed,
    classify_uv_failure,
)
from pm.package import InstallError


def _make_payload_cache(tmp_path: Path, monkeypatch, *, symlink_sdist: bool = False) -> tuple[Path, Path]:
    """Create a realistic sealed payload ``uv-cache/`` and isolated machine cache."""
    machine = tmp_path / "home" / "cache" / "uv"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(packages, "uv_cache_path", lambda: machine)
    code = tmp_path / "repo"
    code.mkdir()
    (code / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    monkeypatch.setattr(paths, "repo_root", lambda: code)

    payload = tmp_path / "payload"
    store = payload / "tools"
    store.mkdir(parents=True)
    monkeypatch.setattr(paths, "store_root", lambda: store)

    uv_cache = payload / "uv-cache"
    # 16-char archive bucket IDs matching uv's real 27-byte Windows pointer format ("archive-v0/<id>")
    sdist_bucket = "sdistBucket00001"
    wheel_bucket = "wheelBucket00001"
    (uv_cache / "archive-v0" / sdist_bucket / "pilk").mkdir(parents=True)
    (uv_cache / "archive-v0" / sdist_bucket / "pilk" / "__init__.py").write_text("PILK = 1\n", encoding="utf-8")
    (uv_cache / "archive-v0" / wheel_bucket / "httpx").mkdir(parents=True)
    (uv_cache / "archive-v0" / wheel_bucket / "httpx" / "__init__.py").write_text("HTTPX = 1\n", encoding="utf-8")

    # Sdist revision dir with built .whl + pointer + metadata
    rev = uv_cache / "sdists-v10" / "pypi" / "pilk" / "0.2.4" / "VeTTI3yY6UPI1P1w"
    rev.mkdir(parents=True)
    (uv_cache / "sdists-v10" / ".git").write_text("", encoding="utf-8")
    (uv_cache / "sdists-v10" / ".gitignore").write_text("", encoding="utf-8")
    (uv_cache / "sdists-v10" / "pypi" / "pilk" / "0.2.4" / "revision.http").write_text("rev", encoding="utf-8")
    (rev / "pilk-0.2.4-cp314-cp314-win_amd64.whl").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    (rev / "metadata.msgpack").write_bytes(b"meta")
    (rev / "0.2.4-cp314-cp314-win_amd64.lock").write_text("", encoding="utf-8")
    pointer = rev / "pilk-0.2.4-cp314-cp314-win_amd64"
    if symlink_sdist:
        os.symlink(f"../../../../../archive-v0/{sdist_bucket}", pointer)
    else:
        pointer.write_text(f"archive-v0/{sdist_bucket}", encoding="utf-8")

    # Stale CI editable sdist leftovers (excluded from selective seed)
    editable = uv_cache / "sdists-v10" / "editable" / "41249dcef36e59ed" / "rev0"
    editable.mkdir(parents=True)
    (editable / "hermes_agent-0.0.0-0.editable-py3-none-any.whl").write_bytes(b"editable")

    # Pure wheel pointer + simple index (excluded from selective seed)
    wheel_dir = uv_cache / "wheels-v7" / "pypi" / "httpx"
    wheel_dir.mkdir(parents=True)
    (wheel_dir / "0.28.1-py3-none-any").write_text(f"archive-v0/{wheel_bucket}", encoding="utf-8")
    (wheel_dir / "0.28.1-py3-none-any.http").write_text("http", encoding="utf-8")
    (uv_cache / "simple-v27" / "pypi").mkdir(parents=True)
    (uv_cache / "simple-v27" / "pypi" / "httpx.rkyv").write_bytes(b"simple")

    # Interpreter, git checkout, and root cache metadata (included in selective seed)
    (uv_cache / "interpreter-v4").mkdir(parents=True)
    (uv_cache / "interpreter-v4" / "python.msgpack").write_bytes(b"interp")
    (uv_cache / "git-v0" / "db" / "repo").mkdir(parents=True)
    (uv_cache / "git-v0" / "db" / "repo" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (uv_cache / "CACHEDIR.TAG").write_text("Signature: 8a477f597d28d172789f06886806bc55\n", encoding="utf-8")
    (uv_cache / ".gitignore").write_text("*\n", encoding="utf-8")

    return uv_cache, machine


def _ship(uv_cache: Path, layout: str) -> None:
    """Ship the staged tree as the bundle would: loose on POSIX, packed into ``uv-cache.hpkg`` on Windows."""
    if layout == "hpkg":
        from scripts.bundles.native import pack_uv_cache_archive

        pack_uv_cache_archive(uv_cache, uv_cache.parent / packages.UV_CACHE_ARCHIVE_NAME)
        shutil.rmtree(uv_cache)


LAYOUTS = pytest.mark.parametrize("layout", ["dir", "hpkg"])


@pytest.mark.parametrize(
    ("target", "offline", "explicit_cache", "expected"),
    [
        ("win32-x64", False, False, True),
        ("win32-arm64", False, False, True),
        ("win32-x64", True, False, False),
        ("win32-x64", False, True, False),
        ("linux-x64", False, False, False),
        ("linux-arm64", False, False, False),
        ("darwin-arm64", False, False, False),
    ],
)
def test_selective_seed_target_gate(target, offline, explicit_cache, expected):
    assert _use_selective_uv_cache_seed(
        target=target, offline=offline, explicit_cache=explicit_cache,
    ) is expected


@LAYOUTS
def test_sdist_scope_seeds_only_sdists_and_promotes_monotonically(tmp_path, monkeypatch, layout):
    uv_cache, machine = _make_payload_cache(tmp_path, monkeypatch)
    _ship(uv_cache, layout)

    packages.uv_cache_dir(scope="sdists")

    assert (machine / ".seeded-sdists").is_file()
    assert not (machine / ".seeded").exists()
    assert (machine / "archive-v0" / "sdistBucket00001" / "pilk" / "__init__.py").is_file()
    assert (machine / "sdists-v10" / "pypi" / "pilk" / "0.2.4" / "VeTTI3yY6UPI1P1w" / "pilk-0.2.4-cp314-cp314-win_amd64").is_file()
    assert (machine / "git-v0" / "db" / "repo" / "HEAD").is_file()
    assert (machine / "interpreter-v4" / "python.msgpack").is_file()
    assert (machine / "CACHEDIR.TAG").is_file()
    assert not (machine / "archive-v0" / "wheelBucket00001").exists()
    assert not (machine / "wheels-v7").exists()
    assert not (machine / "simple-v27").exists()
    assert not (machine / "sdists-v10" / "editable").exists()
    assert packages.uv_cache_full_seed_pending() is True
    assert packages.uv_cache_seed_bytes() > 0

    # 0-arg uv_cache_dir() promotes to a full merge and records .seeded.
    packages.uv_cache_dir()
    assert (machine / ".seeded").is_file()
    assert (machine / "archive-v0" / "wheelBucket00001" / "httpx" / "__init__.py").is_file()
    assert (machine / "wheels-v7" / "pypi" / "httpx" / "0.28.1-py3-none-any").is_file()
    assert packages.uv_cache_full_seed_pending() is False
    assert packages.uv_cache_seed_bytes() == 0

    # Once .seeded is current, scope="sdists" is a no-op and never downgrades .seeded.
    (machine / ".seeded-sdists").unlink()
    packages.uv_cache_dir(scope="sdists")
    assert not (machine / ".seeded-sdists").exists()
    assert (machine / ".seeded").is_file()


def test_sdist_scope_writes_no_marker_on_seedless_install(tmp_path, monkeypatch):
    uv_cache, machine = _make_payload_cache(tmp_path, monkeypatch)
    uv_cache.rename(tmp_path / "uv-cache-absent")

    packages.uv_cache_dir(scope="sdists")

    assert not (machine / ".seeded-sdists").exists()
    assert not (machine / ".seeded").exists()
    assert packages.uv_cache_full_seed_pending() is False


def test_sdist_scope_publishes_archives_before_sdist_pointers_and_retries(tmp_path, monkeypatch):
    _, machine = _make_payload_cache(tmp_path, monkeypatch)
    real_copy = packages._copy_seed_file
    failed_once: list[int] = []

    def fail_archive_copy(src, dst):
        if "archive-v0" in Path(src).parts and not failed_once:
            failed_once.append(1)
            raise OSError("disk full")
        return real_copy(src, dst)

    monkeypatch.setattr(packages, "_copy_seed_file", fail_archive_copy)
    packages.uv_cache_dir(scope="sdists")

    assert not (machine / "sdists-v10").exists(), "sdist pointers were published before their archive bucket"
    assert not (machine / ".seeded-sdists").exists()

    packages.uv_cache_dir(scope="sdists")
    assert (machine / "archive-v0" / "sdistBucket00001" / "pilk" / "__init__.py").is_file()
    assert (machine / "sdists-v10" / "pypi" / "pilk").is_dir()
    assert (machine / ".seeded-sdists").is_file()


@LAYOUTS
def test_sdist_scope_falls_back_to_full_merge_when_a_built_wheel_has_no_pointer(tmp_path, monkeypatch, layout):
    """Without its pointer, nothing says which ``archive-v0`` bucket the built wheel unpacked to."""
    uv_cache, machine = _make_payload_cache(tmp_path, monkeypatch)
    pointer = uv_cache / "sdists-v10" / "pypi" / "pilk" / "0.2.4" / "VeTTI3yY6UPI1P1w" / "pilk-0.2.4-cp314-cp314-win_amd64"
    pointer.unlink()
    _ship(uv_cache, layout)

    packages.uv_cache_dir(scope="sdists")

    assert (machine / ".seeded").is_file()
    assert not (machine / ".seeded-sdists").exists()
    assert (machine / "archive-v0" / "wheelBucket00001" / "httpx" / "__init__.py").is_file()


@pytest.mark.parametrize(("layout", "stale"), [
    ("dir", "archive-v0/missingBucket001"),
    ("hpkg", "archive-v0/missingBucket001"),
    ("dir", "archive-v0/../escape"),
    ("hpkg", "archive-v0/../escape"),
    # A bucket the payload holds: one wheel still cannot name two buckets.
    ("dir", "archive-v0/wheelBucket00001"),
    ("hpkg", "archive-v0/wheelBucket00001"),
    # An archive holds no links: the packer refuses them.
    pytest.param("dir", "symlink", marks=pytest.mark.platforms("posix")),
])
def test_sdist_scope_falls_back_to_full_merge_on_a_stale_pointer_beside_a_built_wheel(tmp_path, monkeypatch, layout,
                                                                                      stale):
    """A leftover pointer beside the revision's one valid ``.whl`` pointer: the layout is not one
    bucket per wheel, so the selective seed must not guess which bucket the wheel unpacked to."""
    uv_cache, machine = _make_payload_cache(tmp_path, monkeypatch)
    leftover = uv_cache / "sdists-v10" / "pypi" / "pilk" / "0.2.4" / "VeTTI3yY6UPI1P1w" / "pilk-0.2.3-cp314-cp314-win_amd64"
    if stale == "symlink":
        os.symlink("../../../../../archive-v0/missingBucket001", leftover)
    else:
        leftover.write_text(stale, encoding="utf-8")
    _ship(uv_cache, layout)

    packages.uv_cache_dir(scope="sdists")

    assert (machine / ".seeded").is_file()
    assert not (machine / ".seeded-sdists").exists()
    assert (machine / "archive-v0" / "wheelBucket00001" / "httpx" / "__init__.py").is_file()


@pytest.mark.parametrize("bad", ["archive-v0/missingBucket001", "archive-v0/sdistBucket00001/pilk"])
@LAYOUTS
def test_sdist_scope_falls_back_to_full_merge_when_a_built_wheels_only_pointer_is_unresolved(tmp_path, monkeypatch,
                                                                                            layout, bad):
    """One wheel, one pointer, so the pairing holds: only the pointer's own check stops the seed
    from publishing a pointer to a bucket the payload lacks (or to a path inside one)."""
    uv_cache, machine = _make_payload_cache(tmp_path, monkeypatch)
    pointer = uv_cache / "sdists-v10" / "pypi" / "pilk" / "0.2.4" / "VeTTI3yY6UPI1P1w" / "pilk-0.2.4-cp314-cp314-win_amd64"
    pointer.write_text(bad, encoding="utf-8")
    _ship(uv_cache, layout)

    packages.uv_cache_dir(scope="sdists")

    assert (machine / ".seeded").is_file()
    assert not (machine / ".seeded-sdists").exists()
    assert (machine / "archive-v0" / "wheelBucket00001" / "httpx" / "__init__.py").is_file()


@LAYOUTS
def test_sdist_scope_falls_back_to_full_merge_when_sdist_layout_has_no_wheel_revision(tmp_path, monkeypatch, layout):
    uv_cache, machine = _make_payload_cache(tmp_path, monkeypatch)
    whl = uv_cache / "sdists-v10" / "pypi" / "pilk" / "0.2.4" / "VeTTI3yY6UPI1P1w" / "pilk-0.2.4-cp314-cp314-win_amd64.whl"
    whl.unlink()
    _ship(uv_cache, layout)

    packages.uv_cache_dir(scope="sdists")

    assert (machine / ".seeded").is_file()
    assert not (machine / ".seeded-sdists").exists()
    assert (machine / "archive-v0" / "wheelBucket00001" / "httpx" / "__init__.py").is_file()


@LAYOUTS
def test_sdist_scope_judges_each_sdists_tree_on_its_own(tmp_path, monkeypatch, layout):
    """A second ``sdists-v*`` tree (another uv's layout) without a wheel revision is unrecognized,
    even when ``sdists-v10`` beside it has one: both formats fall back to the full merge."""
    uv_cache, machine = _make_payload_cache(tmp_path, monkeypatch)
    older = uv_cache / "sdists-v9" / "pypi" / "pilk" / "0.2.3" / "rev0"
    older.mkdir(parents=True)
    (older / "metadata.msgpack").write_bytes(b"meta")
    _ship(uv_cache, layout)

    packages.uv_cache_dir(scope="sdists")

    assert (machine / ".seeded").is_file()
    assert not (machine / ".seeded-sdists").exists()
    assert (machine / "archive-v0" / "wheelBucket00001" / "httpx" / "__init__.py").is_file()


@pytest.mark.platforms("posix")
def test_sdist_scope_discovers_posix_symlink_sdist_buckets(tmp_path, monkeypatch):
    _, machine = _make_payload_cache(tmp_path, monkeypatch, symlink_sdist=True)

    packages.uv_cache_dir(scope="sdists")

    assert (machine / ".seeded-sdists").is_file()
    assert (machine / "archive-v0" / "sdistBucket00001" / "pilk" / "__init__.py").is_file()
    link = machine / "sdists-v10" / "pypi" / "pilk" / "0.2.4" / "VeTTI3yY6UPI1P1w" / "pilk-0.2.4-cp314-cp314-win_amd64"
    assert link.is_symlink()
    assert link.resolve() == (machine / "archive-v0" / "sdistBucket00001").resolve()
    assert not (machine / "archive-v0" / "wheelBucket00001").exists()


def test_promoting_selective_seed_over_uv_populated_cache_keeps_every_pointer_valid(tmp_path, monkeypatch):
    """uv downloads wheels into its own 16-char bucket IDs with the same 27-byte pointer length
    as the payload's pointers. Promoting to a full merge must leave every pointer resolving to
    an existing archive bucket."""
    _, machine = _make_payload_cache(tmp_path, monkeypatch)
    packages.uv_cache_dir(scope="sdists")

    # Simulate uv downloading httpx online into its own bucket with an equal-length 27B pointer.
    uv_bucket = "uvDownloaded0001"
    (machine / "archive-v0" / uv_bucket / "httpx").mkdir(parents=True)
    (machine / "archive-v0" / uv_bucket / "httpx" / "__init__.py").write_text("HTTPX_UV = 1\n", encoding="utf-8")
    uv_ptr = machine / "wheels-v7" / "pypi" / "httpx" / "0.28.1-py3-none-any"
    uv_ptr.parent.mkdir(parents=True)
    uv_ptr.write_text(f"archive-v0/{uv_bucket}", encoding="utf-8")
    assert uv_ptr.stat().st_size == 27

    packages.uv_cache_dir(scope="full")

    assert (machine / ".seeded").is_file()
    for ptr in (
        machine / "wheels-v7" / "pypi" / "httpx" / "0.28.1-py3-none-any",
        machine / "sdists-v10" / "pypi" / "pilk" / "0.2.4" / "VeTTI3yY6UPI1P1w" / "pilk-0.2.4-cp314-cp314-win_amd64",
    ):
        target = ptr.read_text(encoding="utf-8-sig").strip()
        assert target.startswith("archive-v0/")
        assert (machine / target).is_dir(), f"pointer {ptr} targets missing bucket {target}"


def test_streamed_output_preserves_transport_and_conflict_markers_independently(tmp_path):
    """Verbose output >2000 chars must not drop _HTTP_FAILURE_MARKERS, and an early fetch error
    must not evict a later resolver or build marker from the diagnostic tail."""
    script = tmp_path / "emit.py"
    script.write_text(
        "import sys\n"
        "for line in sys.argv[1:]:\n"
        "    print(line)\n"
        "print('X' * 3500)\n"
        "raise SystemExit(1)\n",
        encoding="utf-8",
    )

    transport_only = _run_streaming(
        [sys.executable, str(script), "Failed to download `botocore==1.42.97`"],
        cwd=tmp_path, env=dict(os.environ), timeout=30, output=io.StringIO(),
    )
    assert _is_transport_failure(transport_only) is True

    both_resolver = _run_streaming(
        [sys.executable, str(script), "Failed to fetch: https://pypi.org/simple/x/", "No solution found"],
        cwd=tmp_path, env=dict(os.environ), timeout=30, output=io.StringIO(),
    )
    assert _is_transport_failure(both_resolver) is False
    assert isinstance(classify_uv_failure("sync", 1, both_resolver.stderr), ResolutionConflict)

    both_build = _run_streaming(
        [sys.executable, str(script), "Failed to fetch: https://pypi.org/simple/x/", "The build backend returned an error"],
        cwd=tmp_path, env=dict(os.environ), timeout=30, output=io.StringIO(),
    )
    assert _is_transport_failure(both_build) is False
    assert isinstance(classify_uv_failure("sync", 1, both_build.stderr), BuildFailure)


@pytest.mark.parametrize(
    ("evicted", "tail_head", "exc_type"),
    [
        ("failed to download", "no solution found", ResolutionConflict),
        ("the build backend returned an error", "failed to fetch", BuildFailure),
    ],
)
def test_streamed_output_keeps_a_marker_that_opens_the_tail_when_restoring_an_evicted_one(
        tmp_path, evicted, tail_head, exc_type):
    """Room for a restored marker comes off the head of the tail; a marker sitting there survives too.

    Losing ``no solution found`` there read a resolver conflict as a download failure: an online
    Windows sync copied the full cache, retried offline, and reported a plain InstallError.
    """
    script = tmp_path / "emit.py"
    script.write_text(
        "import sys\n"
        "print(sys.argv[1])\n"
        "print('X' * 3500)\n"
        "head = sys.argv[2] + '\\n'\n"
        "sys.stdout.write(head + 'Y' * (2000 - len(head)))\n"
        "raise SystemExit(1)\n",
        encoding="utf-8",
    )

    result = _run_streaming(
        [sys.executable, str(script), evicted, tail_head],
        cwd=tmp_path, env=dict(os.environ), timeout=30, output=io.StringIO(),
    )

    lowered = result.stderr.lower()
    assert len(result.stderr) <= 2000
    assert evicted in lowered
    assert tail_head in lowered
    assert _is_transport_failure(result) is False
    assert isinstance(classify_uv_failure("sync", 1, result.stderr), exc_type)


def test_streamed_output_keeps_a_resolver_marker_seen_after_an_evicted_build_marker(tmp_path):
    """One slot held the first resolver/build/bytecode marker seen, so restoring an evicted build
    marker cut a later resolver marker opening the tail, and a conflict read as BuildFailure."""
    script = tmp_path / "emit.py"
    # Over 64 KiB apart, so no single pipe read holds both markers and the build one comes first.
    script.write_text(
        "import sys\n"
        "print('The build backend returned an error')\n"
        "print('X' * 70000)\n"
        "head = 'No solution found\\n'\n"
        "sys.stdout.write(head + 'Y' * (2000 - len(head)))\n"
        "raise SystemExit(1)\n",
        encoding="utf-8",
    )

    result = _run_streaming(
        [sys.executable, str(script)], cwd=tmp_path, env=dict(os.environ), timeout=30, output=io.StringIO(),
    )

    lowered = result.stderr.lower()
    assert len(result.stderr) <= 2000
    assert "the build backend returned an error" in lowered
    assert "no solution found" in lowered
    assert isinstance(classify_uv_failure("sync", 1, result.stderr), ResolutionConflict)


def _selective_env(tmp_path: Path, cache: Path, *, output=None, offline: bool = False, selective: bool = True) -> PythonEnvironment:
    return PythonEnvironment(
        uv=tmp_path / "uv",
        python=tmp_path / "python",
        destination=tmp_path / "venv",
        cache=cache,
        env={},
        offline=offline,
        output=output,
        _selective_seed=selective,
    )


def test_streamed_sync_promotes_to_full_seed_on_long_transport_failure(tmp_path, monkeypatch):
    """A streamed online sync with a selective seed that fails on an HTTP download error
    (evicted past 2000 chars) promotes once to the full seed, retries cleanly, and emits no failure banner."""
    _, machine = _make_payload_cache(tmp_path, monkeypatch)
    packages.uv_cache_dir(scope="sdists")

    fake_uv = tmp_path / "fake_uv.py"
    fake_uv.write_text(
        "import pathlib, sys\n"
        f"seeded = pathlib.Path({str(machine / '.seeded')!r})\n"
        "if not seeded.is_file():\n"
        "    print('  x Failed to download `botocore==1.42.97`')\n"
        "    print('  `-> Failed to fetch: https://files.pythonhosted.org/botocore.whl')\n"
        "    print('N' * 3500)\n"
        "    raise SystemExit(1)\n",
        encoding="utf-8",
    )
    calls: list[list[str]] = []
    real_stream = environment._run_streaming

    def spawn_fake_uv(command, **kwargs):
        calls.append(command[1:])
        return real_stream([sys.executable, str(fake_uv), *command[1:]], **kwargs)

    monkeypatch.setattr(environment, "_run_streaming", spawn_fake_uv)
    monkeypatch.setattr(environment, "verbose_output", lambda: False)
    notes = io.StringIO()

    _selective_env(tmp_path, machine, output=notes).sync(tmp_path)

    assert len(calls) == 2
    assert "--offline" not in calls[0]
    assert "--offline" in calls[1]
    assert (machine / ".seeded").is_file()
    assert (machine / "archive-v0" / "wheelBucket00001" / "httpx" / "__init__.py").is_file()
    assert "✗" not in notes.getvalue()


def test_promoted_sync_retains_bytecode_compile_fallback(tmp_path, monkeypatch):
    _, machine = _make_payload_cache(tmp_path, monkeypatch)
    packages.uv_cache_dir(scope="sdists")
    calls: list[tuple[bool, list[str]]] = []

    def fake_run(self, args, *, cwd, timeout):
        calls.append((self.offline, list(args)))
        if len(calls) == 1:
            return subprocess.CompletedProcess(args, 1, "", "Failed to download `httpx==0.28.1`")
        if "--compile-bytecode" in args:
            return subprocess.CompletedProcess(args, 1, "", "error: Failed to bytecode-compile Python file")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(PythonEnvironment, "_run", fake_run)
    _selective_env(tmp_path, machine).sync(tmp_path, compile_bytecode=True)

    assert len(calls) == 3
    assert calls[0][0] is False
    assert calls[1][0] is True and "--compile-bytecode" in calls[1][1]
    assert calls[2][0] is True and "--compile-bytecode" not in calls[2][1]
    assert (machine / ".seeded").is_file()


def test_double_failure_after_promotion_preserves_original_diagnostic_and_runs_once(tmp_path, monkeypatch):
    _, machine = _make_payload_cache(tmp_path, monkeypatch)
    packages.uv_cache_dir(scope="sdists")
    promote_calls: list[str] = []
    real_uv_cache_dir = packages.uv_cache_dir

    def track_promote(*, scope="full"):
        promote_calls.append(scope)
        return real_uv_cache_dir(scope=scope)

    monkeypatch.setattr(packages, "uv_cache_dir", track_promote)
    calls: list[list[str]] = []

    def fake_run(self, args, *, cwd, timeout):
        calls.append(list(args))
        if len(calls) == 1:
            return subprocess.CompletedProcess(args, 1, "", "Failed to download `uncached-plugin==9.9.9` (original)")
        return subprocess.CompletedProcess(args, 1, "", "Failed to download `uncached-plugin==9.9.9` (retry)")

    monkeypatch.setattr(PythonEnvironment, "_run", fake_run)
    with pytest.raises(InstallError) as exc_info:
        _selective_env(tmp_path, machine).sync(tmp_path)

    assert len(calls) == 2
    assert promote_calls == ["full"]
    assert "(original)" in str(exc_info.value)


def test_promotion_guard_runs_at_most_once_even_when_full_seed_errors(tmp_path, monkeypatch):
    _, machine = _make_payload_cache(tmp_path, monkeypatch)
    packages.uv_cache_dir(scope="sdists")
    promote_calls: list[str] = []

    def broken_promote(*, scope="full"):
        promote_calls.append(scope)
        # Simulates uv_cache_dir logging OSError without writing .seeded, leaving full seed pending.
        return machine

    monkeypatch.setattr(packages, "uv_cache_dir", broken_promote)
    calls: list[int] = []

    def fake_run(self, args, *, cwd, timeout):
        calls.append(1)
        return subprocess.CompletedProcess(args, 1, "", "Failed to fetch: https://pypi.org/simple/x/")

    monkeypatch.setattr(PythonEnvironment, "_run", fake_run)
    with pytest.raises(InstallError):
        _selective_env(tmp_path, machine).sync(tmp_path)

    assert promote_calls == ["full"]
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("stderr", "exc_type"),
    [
        ("error: No solution found when resolving dependencies", ResolutionConflict),
        ("error: The build backend returned an error", BuildFailure),
        ("Failed to fetch: https://pypi.org/simple/x/\nNo solution found", ResolutionConflict),
    ],
)
def test_sync_does_not_promote_on_resolver_or_build_errors(tmp_path, monkeypatch, stderr, exc_type):
    _, machine = _make_payload_cache(tmp_path, monkeypatch)
    packages.uv_cache_dir(scope="sdists")
    calls: list[int] = []

    def fake_run(self, args, *, cwd, timeout):
        calls.append(1)
        return subprocess.CompletedProcess(args, 1, "", stderr)

    monkeypatch.setattr(PythonEnvironment, "_run", fake_run)
    with pytest.raises(exc_type):
        _selective_env(tmp_path, machine).sync(tmp_path)

    assert len(calls) == 1
    assert not (machine / ".seeded").exists()


@pytest.mark.platforms("windows")
def test_managed_environment_selects_sdist_seed_only_for_online_windows_pm_cache(tmp_path, monkeypatch):
    from pm import _uv

    _, machine = _make_payload_cache(tmp_path, monkeypatch)
    fake_uv = tmp_path / "uv.exe"
    fake_py = tmp_path / "python.exe"
    fake_uv.write_bytes(b"")
    fake_py.write_bytes(b"")
    monkeypatch.setattr(_uv, "_toolchain", lambda **kw: (fake_uv, fake_py))
    monkeypatch.setattr(environment, "_same_executable", lambda a, b: False)

    online_env = environment.managed_environment(tmp_path / "venv-online", offline=False)
    assert online_env._selective_seed is True
    assert online_env.cache == machine
    assert (machine / ".seeded-sdists").is_file()
    assert not (machine / ".seeded").exists()

    custom_cache = tmp_path / "custom-cache"
    custom_env = environment.managed_environment(tmp_path / "venv-custom", cache=custom_cache, offline=False)
    assert custom_env._selective_seed is False
    assert custom_env.cache == custom_cache.absolute()

    offline_env = environment.managed_environment(tmp_path / "venv-offline", offline=True)
    assert offline_env._selective_seed is False
    assert (machine / ".seeded").is_file()


def test_slim_sdist_only_hpkg_marks_full_seed_complete_and_skips_doomed_offline_retry(tmp_path, monkeypatch):
    """A Windows uv-cache.hpkg already pruned to pre-built sdists has nothing left to promote
    after scope='sdists'; seeding it records .seeded directly so an HTTP download failure surfaces
    immediately without a misleading doomed --offline retry."""
    from pm.uv_cache_prune import prune_uv_cache_to_sdists
    from scripts.bundles.native import pack_uv_cache_archive

    loose, machine = _make_payload_cache(tmp_path, monkeypatch)
    pruned = prune_uv_cache_to_sdists(loose)
    assert pruned is not None and pruned > 0
    pack_uv_cache_archive(loose, loose.parent / packages.UV_CACHE_ARCHIVE_NAME)
    shutil.rmtree(loose)

    seeded = packages.uv_cache_dir(scope="sdists")

    assert seeded == machine
    assert (machine / "archive-v0" / "sdistBucket00001" / "pilk" / "__init__.py").is_file()
    assert (machine / "sdists-v10" / "pypi" / "pilk" / "0.2.4" / "VeTTI3yY6UPI1P1w" / "pilk-0.2.4-cp314-cp314-win_amd64.whl").is_file()
    assert not (machine / "archive-v0" / "wheelBucket00001").exists()
    assert (machine / ".seeded").is_file()
    assert not (machine / ".seeded-sdists").exists()
    assert packages.uv_cache_full_seed_pending() is False
    assert packages.uv_cache_seed_bytes() == 0

    calls: list[bool] = []
    stream = io.StringIO()

    def fake_run(self, args, *, cwd, timeout):
        calls.append(self.offline)
        return subprocess.CompletedProcess(args, 1, "", "Failed to fetch: https://pypi.org/simple/requests/")

    monkeypatch.setattr(PythonEnvironment, "_run", fake_run)
    with pytest.raises(InstallError):
        _selective_env(tmp_path, machine, output=stream).sync(tmp_path)

    assert calls == [False]
    assert "seeding the bundled cache" not in stream.getvalue()
