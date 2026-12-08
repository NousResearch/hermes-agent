"""Tests for exact-to-lock uv cache pruning with ``[build-system].requires`` retention."""

from __future__ import annotations

from functools import partial
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import zipfile

import pytest

from pm.uv_cache_prune import prune_uv_cache_to_lock
from scripts.bundles.native import stage_uv_cache

REPO = Path(__file__).resolve().parents[2]


def _write_wheel(
    directory: Path,
    dist: str,
    version: str,
    files: dict[str, str],
    *,
    requires_dist: tuple[str, ...] = (),
) -> Path:
    """Create a minimal PEP 427 pure-Python wheel in ``directory``."""
    slug = dist.replace("-", "_")
    wheel_path = directory / f"{slug}-{version}-py3-none-any.whl"
    dist_info = f"{slug}-{version}.dist-info"
    metadata_lines = [
        "Metadata-Version: 2.1",
        f"Name: {dist}",
        f"Version: {version}",
        *[f"Requires-Dist: {req}" for req in requires_dist],
        "",
    ]
    wheel_meta = (
        "Wheel-Version: 1.0\n"
        "Generator: test\n"
        "Root-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    )
    with zipfile.ZipFile(wheel_path, "w") as archive:
        for rel, body in files.items():
            archive.writestr(rel, body)
        archive.writestr(f"{dist_info}/METADATA", "\n".join(metadata_lines))
        archive.writestr(f"{dist_info}/WHEEL", wheel_meta)
        archive.writestr(f"{dist_info}/RECORD", "")
    return wheel_path


def test_prune_retains_build_system_requires_and_transitive_deps_but_not_extras(tmp_path):
    """Build-backend packages (like ``wheel``) and their non-optional transitive deps survive
    pruning even when absent from ``uv.lock``, while optional extras and stale pins are pruned."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "uv.lock").write_text(
        '[[package]]\nname = "setuptools"\nversion = "84.1.0"\n',
        encoding="utf-8",
    )
    (repo / "pyproject.toml").write_text(
        "[build-system]\n"
        'requires = ["setuptools==84.1.0", "wheel==0.48.0", "my_tool[ext]>=1.0"]\n'
        'build-backend = "setuptools.build_meta"\n',
        encoding="utf-8",
    )

    cache = tmp_path / "cache"
    # Kept: in uv.lock
    (cache / "archive-v0" / "b-st" / "setuptools-84.1.0.dist-info").mkdir(parents=True)
    (cache / "archive-v0" / "b-st" / "setuptools-84.1.0.dist-info" / "METADATA").write_text(
        'Metadata-Version: 2.1\nName: setuptools\nVersion: 84.1.0\n'
        'Requires-Dist: pytest>=8; extra == "test"\n',
        encoding="utf-8",
    )
    # Kept: direct [build-system].requires (absent from uv.lock) + its unconditional dep
    (cache / "archive-v0" / "b-wh" / "wheel-0.48.0.dist-info").mkdir(parents=True)
    (cache / "archive-v0" / "b-wh" / "wheel-0.48.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: wheel\nVersion: 0.48.0\n"
        "Requires-Dist: packaging >= 24.0\n",
        encoding="utf-8",
    )
    (cache / "archive-v0" / "b-pk" / "packaging-26.3.dist-info").mkdir(parents=True)
    # Kept: explicitly requested extra [ext] on build-system requirement
    (cache / "archive-v0" / "b-mt" / "my_tool-1.2.0.dist-info").mkdir(parents=True)
    (cache / "archive-v0" / "b-mt" / "my_tool-1.2.0.dist-info" / "METADATA").write_text(
        'Metadata-Version: 2.1\nName: my-tool\nVersion: 1.2.0\n'
        'Requires-Dist: ext-helper>=1.0; extra == "ext"\n'
        'Requires-Dist: unused-doc>=1.0; extra == "doc"\n',
        encoding="utf-8",
    )
    (cache / "archive-v0" / "b-eh" / "ext_helper-1.0.0.dist-info").mkdir(parents=True)
    # Pruned: unrequested extra deps + stale unrelated package
    (cache / "archive-v0" / "b-pt" / "pytest-8.3.0.dist-info").mkdir(parents=True)
    (cache / "archive-v0" / "b-ud" / "unused_doc-1.0.0.dist-info").mkdir(parents=True)
    (cache / "archive-v0" / "b-st2" / "stale_pkg-0.1.0.dist-info").mkdir(parents=True)

    for pkg in ("setuptools", "wheel", "packaging", "my-tool", "ext-helper", "pytest", "unused-doc", "stale-pkg"):
        (cache / "wheels-v7" / "pypi" / pkg).mkdir(parents=True)

    pruned = prune_uv_cache_to_lock(cache, repo)

    assert pruned == 6  # 3 archive buckets + 3 wheels-v7/pypi dirs
    for kept_bucket in ("b-st", "b-wh", "b-pk", "b-mt", "b-eh"):
        assert (cache / "archive-v0" / kept_bucket).is_dir()
    for kept_wheel in ("setuptools", "wheel", "packaging", "my-tool", "ext-helper"):
        assert (cache / "wheels-v7" / "pypi" / kept_wheel).is_dir()
    for gone_bucket in ("b-pt", "b-ud", "b-st2"):
        assert not (cache / "archive-v0" / gone_bucket).exists()
    for gone_wheel in ("pytest", "unused-doc", "stale-pkg"):
        assert not (cache / "wheels-v7" / "pypi" / gone_wheel).exists()


def _backend_cache(tmp_path: Path, requires_dist: str, requirement: str = "backend[ext]==1.0") -> tuple[Path, Path]:
    """A repo whose only build requirement, *requirement*, names ``helper`` under *requires_dist*."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "uv.lock").write_text('[[package]]\nname = "runtime"\nversion = "1.0"\n', encoding="utf-8")
    (repo / "pyproject.toml").write_text(f'[build-system]\nrequires = ["{requirement}"]\n', encoding="utf-8")
    cache = tmp_path / "cache"
    backend = cache / "archive-v0" / "b-backend" / "backend-1.0.dist-info"
    backend.mkdir(parents=True)
    (backend / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: backend\nVersion: 1.0\nRequires-Dist: helper>=1; {requires_dist}\n",
        encoding="utf-8")
    (cache / "archive-v0" / "b-helper" / "helper-1.0.dist-info").mkdir(parents=True)
    return repo, cache


@pytest.mark.parametrize("marker, kept", [
    ('extra != "test"', True),  # holds with no extra
    ('sys_platform == "win32" or extra == "test"', True),  # another target may need it
    ('extra == "ext"', True),  # the build requirement asks for [ext]
    ('(extra == "test" or extra == "ext") and os_name == "nt"', True),
    ('python_version ~= "3.11"', True),  # unparseable here: kept, the prune fails open
    ('extra == "test"', False),
    ('sys_platform != "cygwin" and extra == "check"', False),
    ('extra == "test" or extra == "doc"', False),
])
def test_prune_keeps_a_build_dependency_unless_its_marker_needs_an_unrequested_extra(tmp_path, marker, kept):
    """Greptile on #161256: a regex that only matched ``extra == '...'`` dropped dependencies whose
    marker holds without one, and an offline editable rebuild then could not install the backend."""
    repo, cache = _backend_cache(tmp_path, marker)

    prune_uv_cache_to_lock(cache, repo)

    assert (cache / "archive-v0" / "b-helper").is_dir() is kept
    assert (cache / "archive-v0" / "b-backend").is_dir()


def test_prune_reads_a_bom_prefixed_pyproject(tmp_path):
    """PM's other pyproject readers decode utf-8-sig; a BOM must not fail ``--exact-lock`` here."""
    repo, cache = _backend_cache(tmp_path, 'extra == "ext"')
    pyproject = repo / "pyproject.toml"
    pyproject.write_bytes(b"\xef\xbb\xbf" + pyproject.read_bytes())

    prune_uv_cache_to_lock(cache, repo)

    assert (cache / "archive-v0" / "b-backend").is_dir()
    assert (cache / "archive-v0" / "b-helper").is_dir()


@pytest.mark.parametrize("requirement, old_deps_kept", [
    ("backend==2.0", False),
    ("backend (==2.0)", False),
    ("backend==2.0; python_version >= '3.8'", False),
    ("backend>=1", True),  # a range reads every cached version: no PEP 440 matching here
    ("backend==3.0", True),  # a pin with no cached match does too: the prune fails open
])
def test_prune_reads_a_pinned_build_dependency_from_its_own_cached_version(tmp_path, requirement, old_deps_kept):
    """Greptile on #161256: a cache restored across a backend bump holds both versions, and the
    old one's dependencies outlived the bump. ``helper==1.0`` checks the same for a transitive pin."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "uv.lock").write_text('[[package]]\nname = "runtime"\nversion = "1.0"\n', encoding="utf-8")
    (repo / "pyproject.toml").write_text(f'[build-system]\nrequires = ["{requirement}"]\n', encoding="utf-8")
    cache = tmp_path / "cache"
    dists = {
        "b-new": ("backend-2.0.dist-info", "helper==1.0"),
        "b-local": ("backend-2.0+vendor.dist-info", "vendor-helper"),  # ==2.0 admits it, so uv may pick it
        "b-vendor-helper": ("vendor_helper-1.0.dist-info",),
        "b-old": ("backend-1.0.dist-info", "old-helper", "helper==1.0"),
        "b-old-helper": ("old_helper-1.0.dist-info",),
        "b-helper": ("helper-1.0.dist-info",),
        "b-helper-old": ("helper-0.9.dist-info", "older-helper"),
        "b-older-helper": ("older_helper-1.0.dist-info",),
    }
    for bucket, (dist_info, *requires) in dists.items():
        path = cache / "archive-v0" / bucket / dist_info
        path.mkdir(parents=True)
        path.joinpath("METADATA").write_text(
            "Metadata-Version: 2.1\n" + "".join(f"Requires-Dist: {req}\n" for req in requires), encoding="utf-8")

    prune_uv_cache_to_lock(cache, repo)

    assert (cache / "archive-v0" / "b-old-helper").is_dir() is old_deps_kept
    assert not (cache / "archive-v0" / "b-older-helper").exists()
    assert (cache / "archive-v0" / "b-vendor-helper").is_dir()
    for bucket in ("b-new", "b-local", "b-old", "b-helper", "b-helper-old"):  # every version of a kept name stays
        assert (cache / "archive-v0" / bucket).is_dir()


def test_a_pin_with_only_a_local_build_matching_still_reads_every_cached_version(tmp_path):
    """``==2.0`` also admits ``2.0.0``, which no string match finds; a cached ``2.0+vendor`` must
    not narrow the read to itself and prune what ``2.0.0`` needs (Sol S7 on #161256)."""
    repo, cache = _backend_cache(tmp_path, 'extra == "test"', requirement="backend==2.0")
    shutil.rmtree(cache / "archive-v0" / "b-backend")
    for bucket, dist_info, dep in (("b-padded", "backend-2.0.0.dist-info", "padded-helper"),
                                   ("b-local", "backend-2.0+vendor.dist-info", "vendor-helper")):
        (cache / "archive-v0" / bucket / dist_info).mkdir(parents=True)
        (cache / "archive-v0" / bucket / dist_info / "METADATA").write_text(f"Requires-Dist: {dep}\n", encoding="utf-8")
        (cache / "archive-v0" / f"b-{dep}" / f"{dep.replace('-', '_')}-1.0.dist-info").mkdir(parents=True)

    prune_uv_cache_to_lock(cache, repo)

    assert (cache / "archive-v0" / "b-padded-helper").is_dir()
    assert (cache / "archive-v0" / "b-vendor-helper").is_dir()


def test_exact_lock_prune_runs_without_third_party_packages(tmp_path):
    """CI's setup-pm post step runs ``pm.build_env --exact-lock`` from PM's empty command venv, so
    the prune and its marker reading must import nothing outside the standard library."""
    repo, cache = _backend_cache(tmp_path, 'os_name == "nt" or extra == "test"', requirement="backend==1.0")
    stray = cache / "archive-v0" / "b-stray" / "stray-1.0.dist-info"
    stray.mkdir(parents=True)

    result = subprocess.run(
        [sys.executable, "-S", "-m", "pm.build_env", "--exact-lock", "--cache", str(cache), "--lock-source", str(repo)],
        cwd=REPO, capture_output=True, text=True, timeout=60, check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert (cache / "archive-v0" / "b-helper").is_dir()
    assert not stray.parent.exists()


def test_pruned_cache_supports_offline_editable_sync_with_build_backend_not_in_lock(tmp_path):
    """End-to-end with real ``uv``: an editable project whose ``[build-system].requires``
    package (and its transitive helper) are absent from ``uv.lock`` still rebuilds offline
    after ``prune_uv_cache_to_lock``."""
    uv = shutil.which("uv")
    assert uv, "requires uv on PATH"

    dist = tmp_path / "dist"
    dist.mkdir()
    helper_whl = _write_wheel(
        dist,
        "mini-helper",
        "1.0.0",
        {"mini_helper.py": "TAG = 'from-helper'\n"},
    )
    backend_code = (
        "import os, zipfile\n"
        "import mini_helper\n"
        "def build_editable(wheel_directory, config_settings=None, metadata_directory=None):\n"
        "    name = 'editable_app-0.1.0-py3-none-any.whl'\n"
        "    with zipfile.ZipFile(os.path.join(wheel_directory, name), 'w') as zf:\n"
        "        zf.writestr('editable_app.pth', os.getcwd() + '\\n')\n"
        "        zf.writestr('editable_app-0.1.0.dist-info/METADATA',\n"
        "                    'Metadata-Version: 2.1\\nName: editable-app\\nVersion: 0.1.0\\n')\n"
        "        zf.writestr('editable_app-0.1.0.dist-info/WHEEL',\n"
        "                    'Wheel-Version: 1.0\\nGenerator: mini\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n')\n"
        "        zf.writestr('editable_app-0.1.0.dist-info/RECORD', '')\n"
        "    return name\n"
        "build_wheel = build_editable\n"
    )
    backend_whl = _write_wheel(
        dist,
        "mini-backend",
        "1.0.0",
        {"mini_backend.py": backend_code},
        requires_dist=("mini-helper==1.0.0",),
    )
    runtime_whl = _write_wheel(
        dist,
        "runtime-dep",
        "1.0.0",
        {"runtime_dep.py": "VALUE = 42\n"},
    )
    for pkg_name, whl in (
        ("mini-helper", helper_whl),
        ("mini-backend", backend_whl),
        ("runtime-dep", runtime_whl),
    ):
        idx = dist / "simple" / pkg_name
        idx.mkdir(parents=True)
        digest = hashlib.sha256(whl.read_bytes()).hexdigest()
        (idx / "index.html").write_text(
            f'<a href="../../{whl.name}#sha256={digest}">{whl.name}</a>',
            encoding="utf-8",
        )

    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        "[build-system]\n"
        'requires = ["mini-backend==1.0.0"]\n'
        'build-backend = "mini_backend"\n'
        "[project]\n"
        'name = "editable-app"\n'
        'version = "0.1.0"\n'
        'requires-python = ">=3.11"\n'
        'dependencies = ["runtime-dep==1.0.0"]\n',
        encoding="utf-8",
    )
    (project / "editable_app.py").write_text("APP_OK = True\n", encoding="utf-8")

    cache = tmp_path / "uv-cache"
    env = {**os.environ, "UV_CACHE_DIR": str(cache), "UV_NO_CONFIG": "1", "UV_PYTHON_DOWNLOADS": "never"}
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(dist)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    index_url = f"http://127.0.0.1:{server.server_port}/simple"
    try:
        locked = subprocess.run(
            [uv, "lock", "--python", sys.executable, "--index-url", index_url],
            env=env, cwd=project, capture_output=True, text=True, timeout=60, check=False,
        )
        assert locked.returncode == 0, locked.stderr
        lock_text = (project / "uv.lock").read_text(encoding="utf-8")
        assert 'name = "mini-backend"' not in lock_text
        assert 'name = "mini-helper"' not in lock_text

        warmed = subprocess.run(
            [uv, "sync", "--python", sys.executable, "--frozen", "--index-url", index_url],
            env=env, cwd=project, capture_output=True, text=True, timeout=60, check=False,
        )
        assert warmed.returncode == 0, warmed.stderr
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    # Stage and prune the cache as the bundle does, then rebuild from a fresh workspace path
    # (as Venv.apply does in environments/<gen>/workspace) so uv must invoke the build backend.
    # The backend's editable wheel holds editable_app.pth, not a PEP 660 __editable__*.pth, so
    # only the sdists-v*/editable pointers identify its bucket.
    shipped = tmp_path / "shipped-cache"
    stage_uv_cache(cache, shipped)
    prune_uv_cache_to_lock(shipped, project)
    assert not list(shipped.glob("sdists-v*/editable"))
    assert not list(shipped.glob("archive-v0/*/editable_app.pth"))
    assert not list(shipped.glob("archive-v0/*/editable_app-0.1.0.dist-info"))
    env["UV_CACHE_DIR"] = str(shipped)
    rebuild_workspace = tmp_path / "rebuild-workspace"
    shutil.copytree(project, rebuild_workspace, ignore=shutil.ignore_patterns(".venv"))

    rebuilt = subprocess.run(
        [uv, "sync", "--python", sys.executable, "--frozen", "--offline", "--index-url", index_url],
        env=env, cwd=rebuild_workspace, capture_output=True, text=True, timeout=60, check=False,
    )
    assert rebuilt.returncode == 0, rebuilt.stderr
    py = rebuild_workspace / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    probe = subprocess.run(
        [str(py), "-I", "-c", "import editable_app, runtime_dep; print(editable_app.APP_OK, runtime_dep.VALUE)"],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=True, timeout=30,
    )
    assert probe.stdout.strip() == "True 42"


def test_prune_drops_builder_editable_buckets_and_sdist_editable_metadata(tmp_path):
    """Builder-local editable project caches carry the runner's temp path and a fresh random
    archive-v0 id on every CI run; pruning drops them even though the project name is in uv.lock,
    while preserving real third-party wheels (including setuptools' editable_wheel.py)."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "uv.lock").write_text(
        'version = 1\n\n[[package]]\nname = "hermes-agent"\nversion = "0.23.5"\n'
        '\n[[package]]\nname = "setuptools"\nversion = "75.0.0"\n',
        encoding="utf-8",
    )
    cache = tmp_path / "uv-cache"
    editable_bucket = cache / "archive-v0" / "EPSXV4nc1zSmWrMZ"
    (editable_bucket / "hermes_agent-0.23.5.dist-info").mkdir(parents=True)
    (editable_bucket / "__editable__.hermes_agent-0.23.5.pth").write_text("C:/runner/tmp\n", encoding="utf-8")
    (editable_bucket / "__editable___hermes_agent_0_23_5_finder.py").write_text("# finder\n", encoding="utf-8")

    editable_sdist = cache / "sdists-v10" / "editable" / "41249dcef36e59ed"
    editable_sdist.mkdir(parents=True)
    (editable_sdist / "revision.rev").write_bytes(b"rev")

    real_wheel = cache / "archive-v0" / "REALWHEEL1234567"
    (real_wheel / "setuptools-75.0.0.dist-info").mkdir(parents=True)
    (real_wheel / "setuptools" / "command").mkdir(parents=True)
    (real_wheel / "setuptools" / "command" / "editable_wheel.py").write_text("# real\n", encoding="utf-8")

    pruned = prune_uv_cache_to_lock(cache, repo)

    assert pruned >= 2
    assert not editable_bucket.exists()
    assert not (cache / "sdists-v10" / "editable").exists()
    assert (real_wheel / "setuptools" / "command" / "editable_wheel.py").is_file()


def _write_windows_sdist_cache(cache: Path, *, include_sdist: bool = True, broken_pointer: bool = False) -> None:
    wheel_bucket = cache / "archive-v0" / "wheelBucket00001"
    (wheel_bucket / "requests-2.32.3.dist-info").mkdir(parents=True)
    (wheel_bucket / "requests-2.32.3.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: requests\nVersion: 2.32.3\n", encoding="utf-8"
    )
    (wheel_bucket / "requests").mkdir()
    (wheel_bucket / "requests" / "__init__.py").write_text("# wheel\n", encoding="utf-8")

    wheel_rev = cache / "wheels-v7" / "pypi" / "requests" / "2.32.3" / "rev1"
    wheel_rev.mkdir(parents=True)
    (wheel_rev / "requests-2.32.3-py3-none-any").write_text("archive-v0/wheelBucket00001", encoding="utf-8")

    simple = cache / "simple-v27" / "pypi"
    simple.mkdir(parents=True)
    (simple / "requests.rkyv").write_bytes(b"index")

    builds = cache / "builds-v0" / "ephemeral"
    builds.mkdir(parents=True)
    (builds / "temp.py").write_text("# build\n", encoding="utf-8")

    editable_bucket = cache / "archive-v0" / "editBucket000001"
    (editable_bucket / "hermes_agent-0.23.6.dist-info").mkdir(parents=True)
    (editable_bucket / "__editable__.hermes_agent.pth").write_text("C:/runner\n", encoding="utf-8")
    editable_rev = cache / "sdists-v10" / "editable" / "abc123" / "rev1"
    editable_rev.mkdir(parents=True)
    (editable_rev / "hermes_agent-0.23.6-py3-none-any").write_text("archive-v0/editBucket000001", encoding="utf-8")

    if include_sdist:
        sdist_bucket = cache / "archive-v0" / "sdistBucket00001"
        (sdist_bucket / "pilk-0.2.4.dist-info").mkdir(parents=True)
        (sdist_bucket / "pilk-0.2.4.dist-info" / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: pilk\nVersion: 0.2.4\n", encoding="utf-8"
        )
        (sdist_bucket / "pilk").mkdir()
        (sdist_bucket / "pilk" / "core.pyd").write_bytes(b"MZ-native")

        sdist_rev = cache / "sdists-v10" / "pypi" / "pilk" / "0.2.4" / "rev1"
        sdist_rev.mkdir(parents=True)
        pointer = "archive-v0/missingBucket999" if broken_pointer else "archive-v0/sdistBucket00001"
        (sdist_rev / "pilk-0.2.4-cp314-cp314-win_amd64").write_text(pointer, encoding="utf-8")
        (sdist_rev / "pilk-0.2.4-cp314-cp314-win_amd64.whl").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
        (sdist_rev / "metadata.msgpack").write_bytes(b"meta")
        (cache / "sdists-v10" / ".gitignore").write_text("*\n", encoding="utf-8")

    git_dir = cache / "git-v0" / "db" / "repo"
    git_dir.mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    interp_dir = cache / "interpreter-v4"
    interp_dir.mkdir(parents=True)
    (interp_dir / "py314.rkyv").write_bytes(b"py")

    (cache / "CACHEDIR.TAG").write_text("Signature: 8a477f597d28d172789f06886806bc55\n", encoding="utf-8")
    (cache / ".gitignore").write_text("*\n", encoding="utf-8")
    (cache / ".seeded").write_text("stale-marker\n", encoding="utf-8")


def test_prune_to_sdists_drops_registry_wheels_and_keeps_built_sdists(tmp_path):
    """Windows bundle payloads drop downloadable registry wheels while retaining pre-built native
    sdists, their referenced archive-v0 buckets, git/interpreter caches, and root metadata."""
    from pm.uv_cache_prune import prune_uv_cache_to_sdists

    cache = tmp_path / "uv-cache"
    _write_windows_sdist_cache(cache, include_sdist=True)

    pruned = prune_uv_cache_to_sdists(cache)

    assert pruned is not None and pruned > 0
    assert (cache / "archive-v0" / "sdistBucket00001" / "pilk" / "core.pyd").is_file()
    assert (cache / "sdists-v10" / "pypi" / "pilk" / "0.2.4" / "rev1" / "pilk-0.2.4-cp314-cp314-win_amd64.whl").is_file()
    assert (cache / "sdists-v10" / ".gitignore").is_file()
    assert (cache / "git-v0" / "db" / "repo" / "HEAD").is_file()
    assert (cache / "interpreter-v4" / "py314.rkyv").is_file()
    assert (cache / "CACHEDIR.TAG").is_file()
    assert (cache / ".gitignore").is_file()

    assert not (cache / "archive-v0" / "wheelBucket00001").exists()
    assert not (cache / "archive-v0" / "editBucket000001").exists()
    assert not (cache / "sdists-v10" / "editable").exists()
    assert not (cache / "wheels-v7").exists()
    assert not (cache / "simple-v27").exists()
    assert not (cache / "builds-v0").exists()
    assert not (cache / ".seeded").exists()


def test_prune_to_sdists_removes_archive_and_sdist_dirs_when_no_sdists_exist(tmp_path):
    """When a lock resolves purely to downloadable wheels, sdist pruning removes archive-v0 and
    sdists-v* entirely while keeping interpreter/git/root metadata."""
    from pm.uv_cache_prune import prune_uv_cache_to_sdists

    cache = tmp_path / "uv-cache"
    _write_windows_sdist_cache(cache, include_sdist=False)

    pruned = prune_uv_cache_to_sdists(cache)

    assert pruned is not None and pruned > 0
    assert not (cache / "archive-v0").exists()
    assert not (cache / "sdists-v10").exists()
    assert not (cache / "wheels-v7").exists()
    assert not (cache / "simple-v27").exists()
    assert (cache / "interpreter-v4" / "py314.rkyv").is_file()
    assert (cache / "CACHEDIR.TAG").is_file()


def test_prune_to_sdists_fails_open_when_sdist_layout_unrecognized(tmp_path):
    """An unresolved sdist pointer or unfamiliar sdists-v* layout fails open without deleting
    wheels or archive buckets, so a uv cache layout change can never drop compiled sdists."""
    from pm.uv_cache_prune import prune_uv_cache_to_sdists

    cache = tmp_path / "uv-cache"
    _write_windows_sdist_cache(cache, include_sdist=True, broken_pointer=True)

    assert prune_uv_cache_to_sdists(cache) is None
    assert (cache / "archive-v0" / "wheelBucket00001" / "requests" / "__init__.py").is_file()
    assert (cache / "wheels-v7" / "pypi" / "requests" / "2.32.3" / "rev1" / "requests-2.32.3-py3-none-any").is_file()
    assert (cache / "simple-v27" / "pypi" / "requests.rkyv").is_file()
