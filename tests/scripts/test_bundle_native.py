"""The native bundle pipeline publishes only after a real staged sync succeeds."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.bundles import native


def test_bundle_stages_git_tree_and_runs_native_children_before_manifest(tmp_path, monkeypatch):
    import importlib
    import inspect

    from pm.environments import site_packages
    from pm.lock import Facts
    from pm.registry import get_package
    from pm.store import tree_digest
    from tests.pm._fixtures import _wheel, stage_host_python

    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    output = tmp_path / "payload"
    canonical = tmp_path / "canonical"
    lock, target = native._lockfile(), native.current_target()
    python_package = get_package("python")
    python_entry = python_package.store_entry(lock.version("python"), target)
    source_python = python_package.binary(canonical / python_entry, target)
    assert source_python is not None
    target_python = output / "tools" / source_python.relative_to(canonical)
    source_python.parent.mkdir(parents=True)
    # Keep a real payload-owned interpreter and stdlib. The Linux fixture
    # excludes unused SDK libraries and duplicate executable aliases, which
    # otherwise dominate each of the repeated admission digests below.
    if sys.platform == "linux":
        stage_host_python(source_python)
    elif os.name == "nt":
        shutil.copytree(Path(sys.base_prefix), source_python.parent, dirs_exist_ok=True)
    else:
        shutil.copytree(Path(sys._base_executable).resolve().parents[1],
                        source_python.parents[1], dirs_exist_ok=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    source = Path(__file__).resolve().parents[2]
    shutil.copytree(source / "pm", repo / "pm", ignore=shutil.ignore_patterns("__pycache__"))
    (repo / "hermes_cli").mkdir()
    for name in ("__init__.py", "runtime_state.py"):
        shutil.copy2(source / "hermes_cli" / name, repo / "hermes_cli" / name)
    shutil.copy2(source / "hermes_constants.py", repo / "hermes_constants.py")
    # The Windows launcher imports the payload's bootstrap before the entry
    # point; the real one needs all of hermes_cli, which this fixture omits.
    (repo / "hermes_bootstrap.py").write_text('"""Fixture payload bootstrap."""\n', encoding="utf-8")
    wheels = repo / "wheels"
    wheels.mkdir()
    witness = tmp_path / "inventory-python.json"
    wheel = _wheel(wheels, "bundle_probe")
    import zipfile
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("bundle_probe/witness/__init__.py", "import json,pathlib,sys\n"
                         f"pathlib.Path({str(witness)!r}).write_text(json.dumps(sys.executable), encoding='utf-8')\n")
        archive.writestr("bundle_probe/witness/present.py", "")
    (repo / "pyproject.toml").write_text(
        '[project]\nname="fixture"\nversion="1.0.0"\nrequires-python=">=3.11"\n'
        '[project.scripts]\nprobe="entry:main"\n[project.optional-dependencies]\npayloadtest=["bundle-probe==1.0"]\n'
        '[tool.uv]\npackage=false\nno-index=true\nfind-links=["wheels"]\n', encoding="utf-8")
    selected = {"chromium", "uv", "python"}
    # agent-browser: a retired package a pre-upgrade store still records.
    stale = {"agent-browser", "chromium-headless-shell", "retired-tool"}
    user_store = tmp_path / "user-tools"
    for store in (output / "tools", user_store):
        store.mkdir(parents=True, exist_ok=True)
        facts = Facts(store / "facts.json")
        for name in selected | stale:
            entry = store / f"cached-{name}"
            entry.mkdir(exist_ok=True)
            (entry / "payload").write_text(name, encoding="utf-8")
            facts.record(name, f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}", entry.name, {}, store)
        (store / "orphaned-version").mkdir()
        (store / ".partials").mkdir()
    user_before = {path.relative_to(user_store): path.read_bytes() if path.is_file() else None for path in user_store.rglob("*")}

    from scripts.build.inputs import RESOURCE_ENV
    for name in RESOURCE_ENV:
        (repo / name).mkdir()
        (repo / name / "asset").write_text("required", encoding="utf-8")
    (repo / "entry.py").write_text("import bundle_probe\ndef main(): print(bundle_probe.__version__); return 7\n", encoding="utf-8")
    uv = shutil.which("uv")
    assert uv, "native bundle test requires uv"
    uv_package = get_package("uv")
    uv_entry = canonical / uv_package.store_entry(lock.version("uv"), target)
    uv_entry.mkdir(parents=True)
    shutil.copy2(uv, uv_package.binary(uv_entry, target))
    # Browser payloads are inert: this test exercises their real dependency
    # closure, admission and pruning, not browser execution or downloads.
    chromium = get_package("chromium")
    entry = canonical / chromium.store_entry(lock.version("chromium"), target)
    binary = entry / ("chrome.exe" if os.name == "nt" else "chrome")
    binary.parent.mkdir(parents=True)
    binary.write_text("inert browser fixture", encoding="utf-8")
    (entry / "INSTALLATION_COMPLETE").touch()
    facts = Facts(canonical / "facts.json")
    for name in selected:
        package = get_package(name)
        entry = canonical / package.store_entry(lock.version(name), target)
        (entry / "payload").write_text(name, encoding="utf-8")
        facts.record(name, lock.version(name), entry.name, package.env(entry, target), canonical,
                     target=target, artifacts=[row["sha256"] for row in lock.artifacts(name, target)],
                     digest=tree_digest(entry))
    canonical_before = {name: tree_digest(canonical / facts.get(name)["entry"]) for name in selected}
    canonical_facts = (canonical / "facts.json").read_bytes()
    env = {**os.environ, "UV_OFFLINE": "1", "UV_PYTHON_DOWNLOADS": "never",
           "UV_CACHE_DIR": str(tmp_path / "cache"), "HERMES_PAYLOAD_VERSION": "9.9.9"}
    subprocess.run([uv, "lock", "--python", sys.executable], cwd=repo, env=env, check=True, capture_output=True)
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "-m", "fixture"], cwd=repo, check=True, capture_output=True)
    monkeypatch.setattr("pm.paths.repo_root", lambda: repo)
    (repo / "untracked").write_text("must not ship", encoding="utf-8")
    monkeypatch.setattr(native, "_bundle_package_names", lambda: ["chromium", "uv"])
    monkeypatch.setattr(importlib.import_module("pm.install"), "_prepare_artifacts",
                        lambda *args, **kwargs: pytest.fail("prepared tools reached acquisition"))
    monkeypatch.setattr("pm.client.is_runtime", lambda: True)
    monkeypatch.setattr("pm._uv._toolchain", lambda **kwargs: (Path(uv), Path(sys.executable)))
    monkeypatch.setattr("pm.extras.ANCHORS", {"payloadtest": "bundle_probe.witness.present"})
    import pm
    real_stage = pm.stage_manager_runtime

    def stage(**kwargs):
        assert kwargs["cache"] == tmp_path / "cache"
        assert kwargs["python"] == target_python
        assert kwargs["project"] == output / "hermes-agent/pm"
        return real_stage(**kwargs)

    monkeypatch.setattr(pm, "stage_manager_runtime", stage)
    real_build = pm.build_environment
    install_timeout = inspect.signature(real_build).parameters["timeout"].default
    calls = []
    fail_inventory = False

    def build(**kwargs):
        assert "uv" not in kwargs
        assert kwargs["sealed"] is True
        assert kwargs["python"] == target_python
        assert kwargs["source"] == output / "hermes-agent"
        assert kwargs.get("timeout", install_timeout) > install_timeout
        calls.append(kwargs)
        assert not (output / "manifest.json").exists()
        marker_path = output / "pm-runtime/pm-runtime.json"
        assert marker_path.is_file(), "PM must be staged before the application environment"
        marker = json.loads(marker_path.read_text())
        assert (output / "pm-runtime" / marker["python"]).resolve() == target_python
        assert (output / "pm-runtime" / marker["sitePackages"]).is_dir()
        result = real_build(**kwargs)
        site = site_packages(output / "venv")
        if fail_inventory:
            shutil.rmtree(site)
        return result

    monkeypatch.setattr(pm, "build_environment", build)
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(user_store))
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "cache"))
    prepared = native.prepare_native(out=output, ref="HEAD", source=repo, cache=tmp_path / "cache", tools=canonical, env=env)
    assert {name: tree_digest(canonical / facts.get(name)["entry"]) for name in selected} == canonical_before
    assert (canonical / "facts.json").read_bytes() == canonical_facts
    assert not target_python.samefile(source_python)
    assert prepared == output.with_name(output.name + ".prepared.json")
    assert not prepared.is_relative_to(output)
    assert prepared.is_file()
    assert not (output / "manifest.json").exists()
    from scripts.bundles.native_prepared import load_prepared, preparation_lock
    with preparation_lock(output):
        with pytest.raises(ValueError, match="already in use"):
            native.finish_native(prepared, {})
    assert prepared.is_file()
    # Dependencies are already installed. Reject changed bytes rather than
    # healing them, including a substituted directory with identical bytes.
    inventory = json.loads(prepared.read_text())
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    assert inventory["revision"] == revision
    assert inventory["inputs"]["ref"] == "HEAD"
    changed_inputs = json.loads(prepared.read_text())
    changed_inputs["inputs"]["project"] = str(repo / "pyproject.toml")
    prepared.write_text(json.dumps(changed_inputs), encoding="utf-8")
    with pytest.raises(ValueError, match="run preparation again"):
        load_prepared(prepared)
    prepared.write_text(json.dumps(inventory), encoding="utf-8")
    for relative in ("hermes-agent/entry.py", "hermes-agent/uv.lock",
                     "venv/pyvenv.cfg", "pm-runtime/pm-runtime.json",
                     "enabled-features.json"):
        changed = output / relative
        original = changed.read_bytes()
        changed.write_bytes(original + b"\nchanged")
        with pytest.raises(ValueError, match="run preparation again"):
            load_prepared(prepared)
        changed.write_bytes(original)
    moved = output / "hermes-agent"
    outside = tmp_path / "substituted-source"
    moved.rename(outside)
    moved.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="run preparation again"):
        load_prepared(prepared)
    moved.unlink()
    outside.rename(moved)
    # A source entry linked outside the payload must never be admitted, even
    # when its link text itself is freshly covered by the stored digest.
    linked = moved / "escape"
    linked.symlink_to(witness)
    from scripts.bundles.native_prepared import _source_digest
    inventory["digests"]["hermes-agent"] = _source_digest(moved)
    prepared.write_text(json.dumps(inventory), encoding="utf-8")
    with pytest.raises(ValueError, match="run preparation again"):
        load_prepared(prepared)
    linked.unlink()
    inventory["digests"]["hermes-agent"] = _source_digest(moved)
    prepared.write_text(json.dumps(inventory), encoding="utf-8")
    frontend = tmp_path / "web-product"
    frontend.mkdir()
    (frontend / "index.html").write_text("built web", encoding="utf-8")
    webapp = tmp_path / "webapp-product"
    webapp.mkdir()
    (webapp / "index.html").write_text("built webapp", encoding="utf-8")
    with monkeypatch.context() as strict:
        def forbidden(*args, **kwargs):
            pytest.fail("strict finish entered dependency acquisition or a child process")
        strict.setattr(pm, "build_environment", forbidden)
        strict.setattr(pm, "stage_manager_runtime", forbidden)
        strict.setattr(pm, "prepare_tools", forbidden)
        strict.setattr(pm, "stage_tools", forbidden)
        strict.setattr(subprocess, "run", forbidden)
        assert native.finish_native(prepared, {"web": frontend, "webapp": webapp}) == 0
        (output / "hermes-agent/install-stamp.json").write_text('{"variant":"bundled"}', encoding="utf-8")
        (output / "manifest.json").write_text('{"variant":"bundled"}', encoding="utf-8")
        launcher = output / ("bin/probe.exe" if os.name == "nt" else "bin/probe")
        launcher.rename(launcher.with_name("renamed-launcher"))
        (frontend / "index.html").write_text("store web", encoding="utf-8")
        (webapp / "index.html").write_text("store webapp", encoding="utf-8")
        assert native.finish_native(prepared, {"web": frontend, "webapp": webapp}) == 0
    assert (output / "hermes-agent/hermes_cli/web_dist/index.html").read_text() == "store web"
    assert (output / "hermes-agent/apps/desktop/dist-webapp/index.html").read_text() == "store webapp"
    assert calls[0]["all_extras"] is True
    assert calls[0]["cache"] == tmp_path / "cache"
    assert (output / "hermes-agent/pyproject.toml").is_file()
    assert 'version="1.0.0"' in (output / "hermes-agent/pyproject.toml").read_text()
    assert not (output / "hermes-agent/hermes_cli/_version.py").exists()
    assert not (output / "hermes-agent/untracked").exists()
    assert not (output / "hermes-agent/.git").exists()
    facts = Facts(output / "tools/facts.json")
    venv_fact = facts.get("venv")
    assert venv_fact is not None
    assert venv_fact["extras"] == json.loads((output / "enabled-features.json").read_text())["extras"]
    assert "environment" not in venv_fact
    from pm.install import venv_is_current
    with monkeypatch.context() as patch:
        # The desktop app points the bundled backend's store at the payload's tools dir.
        patch.setenv("HERMES_RUNTIME_DIR", str(output / "tools"))
        patch.setattr("pm.paths.repo_root", lambda: output / "hermes-agent")
        assert venv_is_current(project_root=output / "hermes-agent")
    for name in stale:
        assert facts.get(name) is None
        assert not (output / "tools" / f"cached-{name}").exists()
    for name in selected:
        entry = get_package(name).store_entry(lock.version(name), target)
        assert facts.get(name)["entry"] == entry
        assert facts.get(name)["version"] == lock.version(name)
        assert facts.get(name)["target"] == target
        assert facts.get(name)["artifacts"] == [row["sha256"] for row in lock.artifacts(name, target)]
        assert (output / "tools" / entry / "payload").read_text(encoding="utf-8-sig") == name
        assert not (output / "tools" / f"cached-{name}").exists()
    assert not (output / "tools/orphaned-version").exists()
    assert (output / "tools/.partials").is_dir()
    assert user_before == {path.relative_to(user_store): path.read_bytes() if path.is_file() else None for path in user_store.rglob("*")}

    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["repo"] == "hermes-agent"
    command = "bin/probe.exe" if os.name == "nt" else "bin/probe"
    assert manifest["runtime"]["commands"] == {"probe": command}
    feature_file = output / "enabled-features.json"
    assert os.environ["HERMES_RUNTIME_DIR"] == str(user_store)

    moved = tmp_path / "installed elsewhere"
    output.rename(moved)
    try:
        run = subprocess.run([str(moved / command)], cwd=tmp_path, capture_output=True, text=True, timeout=30, check=False)
        assert run.returncode == 7, run.stderr
        assert run.stdout.strip() == "1.0"
        from pm import runtime as runtime_api, paths
        with monkeypatch.context() as patch:
            patch.setattr(paths, "repo_root", lambda: moved / "hermes-agent")
            run = subprocess.run(runtime_api.runtime_command(moved / "hermes-agent/pm/launch.py", ["status"]),
                                 cwd=tmp_path, env=runtime_api.runtime_environment(), capture_output=True, text=True, timeout=30, check=False)
        assert run.returncode == 0, run.stderr
        assert "no pm sync receipt" in run.stdout
    finally:
        moved.rename(output)
    assert json.loads(feature_file.read_text(encoding="utf-8"))["extras"] == ["payloadtest"]
    assert Path(json.loads(witness.read_text(encoding="utf-8-sig"))) == target_python
    before = feature_file.read_bytes()
    fail_inventory = True
    args = SimpleNamespace(out=str(output), ref="HEAD", source=repo, cache=tmp_path / "cache", tools=canonical)
    assert native._stage_native(args) == 1
    assert not (output / "manifest.json").exists()
    assert feature_file.read_bytes() == before
    assert os.environ["HERMES_RUNTIME_DIR"] == str(user_store)

    from pm.package import InstallError
    def fail_build(**kwargs):
        raise InstallError("venv", "injected failure")
    monkeypatch.setattr(pm, "build_environment", fail_build)
    assert native._stage_native(args) == 1
    assert not (output / "manifest.json").exists()
    assert os.environ["HERMES_RUNTIME_DIR"] == str(user_store)

    (repo / "pm/lock.json").write_text("{}", encoding="utf-8")
    subprocess.run(["git", "add", "pm/lock.json"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=f@example.test", "commit", "-m", "different pins"], cwd=repo, check=True, capture_output=True)
    monkeypatch.setattr("pm.prepare_tools", lambda names, **kwargs: pytest.fail("mismatched pins reached provisioning"))
    with pytest.raises(ValueError, match="PM lock differs"):
        native._stage_native(args)


def test_staged_cache_prunes_entries_the_lock_cannot_resolve(tmp_path, monkeypatch):
    """Ship gate: a rolled CI cache snapshot carries wheels for superseded pins;
    the staged payload cache must contain exactly what the shipped lock resolves."""
    lock = tmp_path / "repo"
    lock.mkdir()
    (lock / "uv.lock").write_text(
        "[[package]]\n"
        'name = "keep-me"\n'
        'version = "1.0.0"\n'
        'source = { registry = "https://pypi.org/simple" }\n'
        "\n"
        "[[package]]\n"
        'name = "also-keep"\n'
        'version = "2.0.0"\n'
        'source = { registry = "https://pypi.org/simple" }\n',
        encoding="utf-8",
    )
    cache = tmp_path / "cache"
    buckets = {
        "keep-me": ("keep_me-1.0.0.dist-info", True),
        "also-keep": ("also_keep-2.0.0.dist-info", True),
        "superseded-pin": ("superseded_pin-0.9.9.dist-info", False),
        "old-dependency": ("old_dependency-3.2.1.dist-info", False),
    }
    for bucket, (dist_info, _keep) in buckets.items():
        path = cache / "archive-v0" / bucket / dist_info
        path.parent.mkdir(parents=True)
        path.write_text("", encoding="utf-8")
    # an unversioned bucket (no dist-info) must survive — it is not identifiable
    unknown = cache / "archive-v0" / "unknownbucket"
    unknown.mkdir(parents=True)
    (unknown / "data.bin").write_bytes(b"x")
    pruned = native.prune_uv_cache_to_lock(cache, lock)
    assert pruned == 2
    assert (cache / "archive-v0" / "keep-me").is_dir()
    assert (cache / "archive-v0" / "also-keep").is_dir()
    assert not (cache / "archive-v0" / "superseded-pin").exists()
    assert not (cache / "archive-v0" / "old-dependency").exists()
    assert (unknown / "data.bin").exists()


def test_staged_cache_prunes_wheel_index_entries_outside_the_lock(tmp_path):
    lock = tmp_path / "repo"
    lock.mkdir()
    (lock / "uv.lock").write_text(
        "[[package]]\n"
        'name = "keep-me"\n'
        'version = "1.0.0"\n'
        'source = { registry = "https://pypi.org/simple" }\n',
        encoding="utf-8",
    )
    cache = tmp_path / "cache"
    for entry in ("keep-me", "superseded-pin"):
        path = cache / "wheels-v6" / "pypi" / entry
        path.mkdir(parents=True)
        (path / "metadata.msgpack").write_bytes(b"")
    sdist = cache / "sdists-v9" / "pypi" / "old-sdist-only"
    sdist.mkdir(parents=True)
    (sdist / "metadata.msgpack").write_bytes(b"")
    native.prune_uv_cache_to_lock(cache, lock)
    assert (cache / "wheels-v6" / "pypi" / "keep-me").is_dir()
    assert not (cache / "wheels-v6" / "pypi" / "superseded-pin").exists()
    assert not (cache / "sdists-v9" / "pypi" / "old-sdist-only").exists()


def test_staged_cache_keeps_a_dotted_dist_the_lock_resolves(tmp_path):
    """``ruamel.yaml`` and ``jaraco.classes`` keep the dot in their dist-info names, while
    uv.lock lists them as ``ruamel-yaml``; the prune must compare normalized names or it
    deletes the archive the shipped venv was installed from."""
    lock = tmp_path / "repo"
    lock.mkdir()
    (lock / "uv.lock").write_text(
        "[[package]]\n"
        'name = "ruamel-yaml"\n'
        'version = "0.18.16"\n'
        'source = { registry = "https://pypi.org/simple" }\n',
        encoding="utf-8",
    )
    cache = tmp_path / "cache"
    bucket = cache / "archive-v0" / "bucket"
    (bucket / "ruamel.yaml-0.18.16.dist-info").mkdir(parents=True)
    index = cache / "wheels-v6" / "pypi" / "ruamel-yaml"
    index.mkdir(parents=True)

    assert native.prune_uv_cache_to_lock(cache, lock) == 0
    assert bucket.is_dir()
    assert index.is_dir()


@pytest.mark.platforms("posix")
def test_prune_drops_a_url_wheel_link_whose_archive_it_pruned(tmp_path):
    """A URL, git or named-index wheel sits a hash directory deeper than ``pypi``. Once the
    prune deletes its bucket, the link must go too: a payload that ships a link with no target
    fails ``publish_prepared``. A link the lock still resolves stays."""
    lock = tmp_path / "repo"
    lock.mkdir()
    (lock / "uv.lock").write_text('[[package]]\nname = "keep-me"\nversion = "1.0"\n', encoding="utf-8")
    cache = tmp_path / "cache"
    (cache / "archive-v0" / "gone" / "gone_dep-1.0.dist-info").mkdir(parents=True)
    (cache / "archive-v0" / "kept" / "keep_me-1.0.dist-info").mkdir(parents=True)
    url = cache / "wheels-v7" / "url" / "d87c3d39b3c6ef8c"
    (url / "gone-dep").mkdir(parents=True)
    (url / "keep-me").mkdir()
    os.symlink("../../../../archive-v0/gone", url / "gone-dep" / "1.0-py3-none-any")
    os.symlink("../../../../archive-v0/kept", url / "keep-me" / "1.0-py3-none-any")

    native.prune_uv_cache_to_lock(cache, lock)

    assert not (url / "gone-dep" / "1.0-py3-none-any").is_symlink(), "a dangling wheel link survived the prune"
    assert (url / "keep-me" / "1.0-py3-none-any").resolve() == (cache / "archive-v0" / "kept").resolve()


@pytest.mark.parametrize("pointer, shard", [("revision.http", ""), ("revision.rev", "build-settings")])
def test_staged_cache_skips_build_inputs_before_copying(tmp_path, monkeypatch, pointer, shard):
    cache = tmp_path / "cache"
    revision = Path("sdists-v9/index/package/revision")
    wheels = revision / shard
    waste = {
        revision / "src/target/release/build.exe": b"build output",
    }
    kept = {
        wheels / "metadata.msgpack": b"wheel metadata",
        wheels / "cache_proof-1.0-py3-none-any.whl": b"built wheel ZIP ships for offline rebuilds",
        revision.parent / pointer: b"revision pointer",
        wheels / "cache_proof-1.0-py3-none-any/src/template.whl": b"package data",
        Path("archive-v0/entry/cache_proof/src/__init__.py"): b"archive data",
        Path("other-bucket/src/keep.whl"): b"unrelated data",
    }
    for relative, data in {**waste, **kept}.items():
        path = cache / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    copyfile = shutil.copyfile

    def record_copy(source, destination, **kwargs):
        assert Path(source).relative_to(cache) not in waste, "build inputs must never be copied"
        return copyfile(source, destination, **kwargs)

    shipped = tmp_path / "payload/uv-cache"
    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", record_copy)
        native.stage_uv_cache(cache, shipped)
    assert all(not (shipped / relative).exists() for relative in waste)
    assert all((shipped / relative).read_bytes() == data for relative, data in kept.items())
    assert all((cache / relative).read_bytes() == data for relative, data in {**waste, **kept}.items())


@pytest.mark.parametrize("target", ["darwin-arm64", "darwin-x64", "linux-x64", "linux-arm64"])
def test_macos_and_linux_bundles_leave_chromium_to_the_first_use_install(target):
    """macOS and Linux bundles leave Chromium to browser.launcher's first-use install into the writable store."""
    bundled = native._bundle_package_names(target)
    assert "chromium" not in bundled
    assert {"python", "uv"} <= set(bundled)


@pytest.mark.parametrize("target", ["win32-x64", "win32-arm64"])
def test_windows_bundles_ship_chromium_for_the_signing_pass(target):
    """Smart App Control blocks PM's unsigned Chrome for Testing download, so Windows bundles carry Chromium
    in the payload store, where the bundle's signing pass signs every .exe and .dll."""
    bundled = native._bundle_package_names(target)
    assert "chromium" in bundled
    assert {"python", "uv"} <= set(bundled)


@pytest.mark.parametrize(
    "target",
    ["win32-x64", "win32-arm64", "darwin-arm64", "darwin-x64", "linux-x64", "linux-arm64"],
)
def test_desktop_bundles_leave_llamacpp_engines_to_on_demand_install(target):
    """Desktop bundles omit every optional llama.cpp engine so installers do not pack
    unused GPU backends; Local Models installs the matching backend on demand."""
    from hermes_cli.local_runtime.binaries import BACKEND_PACKAGES

    bundled = set(native._bundle_package_names(target))
    assert not (bundled & set(BACKEND_PACKAGES.values()))
    assert {"python", "uv"} <= bundled


@pytest.mark.platforms("posix")
def test_staged_cache_keeps_wheel_entries_as_links(tmp_path):
    """uv stores each cached wheel as a relative link into ``archive-v0/``. Following it
    shipped every unpacked wheel twice and handed the seed a directory where uv renames
    its own link (#141891); the payload must carry the link itself."""
    cache = tmp_path / "cache"
    bucket = cache / "archive-v0" / "bucket"
    (bucket / "pkg").mkdir(parents=True)
    (bucket / "pkg" / "__init__.py").write_text("shipped = True\n", encoding="utf-8")
    wheel = cache / "wheels-v6" / "pypi" / "pkg"
    wheel.mkdir(parents=True)
    os.symlink("../../../archive-v0/bucket", wheel / "1.0-py3-none-any")

    shipped = tmp_path / "payload" / "uv-cache"
    native.stage_uv_cache(cache, shipped)

    link = shipped / "wheels-v6" / "pypi" / "pkg" / "1.0-py3-none-any"
    assert link.is_symlink(), "staging followed the wheel link and copied the archive again"
    assert os.readlink(link) == "../../../archive-v0/bucket"
    assert (link / "pkg" / "__init__.py").read_text(encoding="utf-8") == "shipped = True\n"


@pytest.mark.platforms("posix")
def test_cache_files_the_venv_holds_byte_for_byte_ship_as_links_into_it(tmp_path):
    payload = tmp_path / "payload"
    site = payload / "venv" / "lib" / "python3.14" / "site-packages"
    bucket = payload / "uv-cache" / "archive-v0" / "bucket"
    files = {
        "pkg/core.py": (b"same bytes\n", b"same bytes\n"),
        "pkg-1.0.dist-info/RECORD": (b"as in the wheel\n", b"as the installer rewrote it\n"),
        "pkg-1.0.data/scripts/tool": (b"installed elsewhere\n", None),
    }
    for relative, (cached, installed) in files.items():
        (bucket / relative).parent.mkdir(parents=True, exist_ok=True)
        (bucket / relative).write_bytes(cached)
        if installed is not None:
            (site / relative).parent.mkdir(parents=True, exist_ok=True)
            (site / relative).write_bytes(installed)

    assert native.link_cache_to_venv(payload / "uv-cache", site) == 1

    link = bucket / "pkg" / "core.py"
    assert link.is_symlink() and not os.path.isabs(os.readlink(link))
    assert link.resolve() == (site / "pkg" / "core.py").resolve()
    for relative in ("pkg-1.0.dist-info/RECORD", "pkg-1.0.data/scripts/tool"):
        assert not (bucket / relative).is_symlink()
        assert (bucket / relative).read_bytes() == files[relative][0]
    moved = tmp_path / "relocated"
    payload.rename(moved)
    assert (moved / "uv-cache" / "archive-v0" / "bucket" / "pkg" / "core.py").read_bytes() == b"same bytes\n"


@pytest.mark.platforms("posix")
def test_linked_payload_cache_seeds_an_offline_rebuild_without_the_payload(tmp_path, monkeypatch):
    """An update replaces the payload whose venv the links point into; the machine cache the seed
    filled from it must still rebuild a venv offline on its own."""
    from pm import packages, paths
    from tests.pm._fixtures import _wheel

    uv = shutil.which("uv")
    assert uv, "native bundle test requires uv"
    dist = tmp_path / "dist"
    dist.mkdir()
    wheel = _wheel(dist, "link_proof", extra={"link_proof/core.py": "VALUE = 'from the seeded cache'\n"})
    index = dist / "simple" / "link-proof"
    index.mkdir(parents=True)
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    (index / "index.html").write_text(f'<a href="../../{wheel.name}#sha256={digest}">{wheel.name}</a>',
                                      encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname="link-proof-app"\nversion="1.0"\nrequires-python=">=3.11"\n'
        'dependencies=["link-proof==1.0"]\n[tool.uv]\npackage=false\n',
        encoding="utf-8",
    )
    cache = tmp_path / "build-cache"
    env = {**os.environ, "UV_CACHE_DIR": str(cache), "UV_NO_CONFIG": "1", "UV_PYTHON_DOWNLOADS": "never"}
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(dist)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    index_url = f"http://127.0.0.1:{server.server_port}/simple"
    try:
        for command in ([uv, "lock", "--python", sys.executable, "--index-url", index_url],
                        [uv, "sync", "--python", sys.executable, "--frozen", "--index-url", index_url]):
            built = subprocess.run(command, env=env, cwd=project, capture_output=True, text=True,
                                   timeout=60, check=False)
            assert built.returncode == 0, built.stderr
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    payload = tmp_path / "payload"
    shutil.copytree(project / ".venv", payload / "venv", symlinks=True)
    site = next((payload / "venv").glob("lib/python*/site-packages"))
    native.stage_uv_cache(cache, payload / "uv-cache")
    assert native.link_cache_to_venv(payload / "uv-cache", site) > 0
    module = next((payload / "uv-cache" / "archive-v0").glob("*/link_proof/core.py"))
    assert module.is_symlink() and module.resolve().is_relative_to(site.resolve())

    (payload / "tools").mkdir()
    monkeypatch.setattr(paths, "store_root", lambda: payload / "tools")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    machine = packages.uv_cache_dir()
    assert machine.is_relative_to(tmp_path) and (machine / ".seeded").is_file()
    for gone in (payload, cache, project / ".venv"):
        shutil.rmtree(gone)

    rebuilt = subprocess.run(
        [uv, "sync", "--python", sys.executable, "--frozen", "--offline"],
        env={**env, "UV_CACHE_DIR": str(machine)}, cwd=project,
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert rebuilt.returncode == 0, rebuilt.stderr
    probe = subprocess.run(
        [str(project / ".venv" / "bin" / "python"), "-I", "-c", "import link_proof.core as c; print(c.VALUE)"],
        cwd=tmp_path, capture_output=True, text=True, check=True, timeout=30,
    )
    assert probe.stdout.strip() == "from the seeded cache"


SELF_BUILD_BACKEND = '''import os, zipfile


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    name = "cache_proof-1.0.0-py3-none-any.whl"
    path = os.path.join(wheel_directory, name)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("cache_proof/__init__.py", "VALUE = 'installed from cached wheel'\\n")
        info = "cache_proof-1.0.0.dist-info/"
        zf.writestr(info + "METADATA", "Metadata-Version: 2.1\\nName: cache-proof\\nVersion: 1.0.0\\n")
        zf.writestr(
            info + "WHEEL",
            "Wheel-Version: 1.0\\nGenerator: selfbuild\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n",
        )
        zf.writestr(info + "RECORD", "")
    return name


def build_sdist(sdist_directory, config_settings=None):
    raise NotImplementedError


def get_requires_for_build_wheel(config_settings=None):
    return []


def get_requires_for_build_sdist(config_settings=None):
    return []


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    path = os.path.join(metadata_directory, "cache_proof-1.0.0.dist-info")
    os.mkdir(path)
    with open(os.path.join(path, "METADATA"), "w") as handle:
        handle.write("Metadata-Version: 2.1\\nName: cache-proof\\nVersion: 1.0.0\\n")
    return "cache_proof-1.0.0.dist-info"
'''


def test_staged_cache_ships_full_wheel_set_and_rebuilds_offline(tmp_path):
    from tests.pm._fixtures import _wheel

    uv = shutil.which("uv")
    assert uv, "native bundle test requires uv"
    package = tmp_path / "package"
    package.mkdir()
    # Self-contained PEP 517 backend (stdlib only, requires=[]): the offline
    # rebuild below must not depend on build tools absent from the fixture.
    (package / "pyproject.toml").write_text(
        '[build-system]\nrequires=[]\nbuild-backend="selfbuild"\nbackend-path=["."]\n',
        encoding="utf-8",
    )
    (package / "selfbuild.py").write_text(SELF_BUILD_BACKEND, encoding="utf-8")
    (package / "cache_proof.py").write_text("VALUE = 'installed from cached wheel'\n", encoding="utf-8")
    dist = tmp_path / "dist"
    dist.mkdir()
    archive = dist / "cache_proof-1.0.0.tar.gz"
    with tarfile.open(archive, "w:gz") as source:
        source.add(package, arcname="cache_proof-1.0.0")
    wheel = _wheel(dist, "wheel_proof")
    for name, artifact in (("cache-proof", archive), ("wheel-proof", wheel)):
        index = dist / "simple" / name
        index.mkdir(parents=True)
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        (index / "index.html").write_text(
            f'<a href="../../{artifact.name}#sha256={digest}">{artifact.name}</a>', encoding="utf-8",
        )
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname="offline-proof"\nversion="1.0"\nrequires-python=">=3.11"\n'
        'dependencies=["cache-proof==1.0.0", "wheel-proof==1.0"]\n[tool.uv]\npackage=false\n',
        encoding="utf-8",
    )
    cache = tmp_path / "build-cache"
    env = {**os.environ, "UV_CACHE_DIR": str(cache), "UV_NO_CONFIG": "1", "UV_PYTHON_DOWNLOADS": "never"}
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(dist)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    index_url = f"http://127.0.0.1:{server.server_port}/simple"
    try:
        warm = subprocess.run(
            [uv, "pip", "install", "--python", sys.executable, "--target", str(tmp_path / "first"),
             "--no-deps", "--index-url", index_url,
             "cache-proof==1.0.0", "wheel-proof==1.0"],
            env=env, cwd=tmp_path, capture_output=True, text=True, timeout=60,
            check=False,
        )
        assert warm.returncode == 0, warm.stderr + warm.stdout
        locked = subprocess.run(
            [uv, "lock", "--python", sys.executable, "--index-url", index_url],
            env=env, cwd=project, capture_output=True, text=True, timeout=60,
            check=False,
        )
        assert locked.returncode == 0, locked.stderr
        warmed = subprocess.run(
            [uv, "sync", "--python", sys.executable, "--frozen", "--index-url", index_url],
            env=env, cwd=project, capture_output=True, text=True, timeout=60,
            check=False,
        )
        assert warmed.returncode == 0, warmed.stderr

        built_zips = list(cache.rglob("*.whl"))
        assert built_zips, "the actual uv build must create the redundant ZIP"
        sources = [path for bucket in cache.glob("sdists-v*") for path in bucket.rglob("src") if path.is_dir()]
        assert sources, "the actual uv build must leave its source tree in the cache"
        shipped = tmp_path / "payload/uv-cache"
        native.stage_uv_cache(cache, shipped)
        assert all(not (shipped / path.relative_to(cache)).exists() for path in sources)
        assert all(path.exists() for path in [*built_zips, *sources]), "the build machine's cache must not change"
        # The full cache ships every wheel the build resolved, downloadable
        # or built: a per-install venv rebuild must not depend on network
        # reachability for any package the payload already shipped.
        assert any(shipped.rglob("wheel_proof*")), "downloadable wheels ship in the full cache"
        # uv's wheel entries are links into archive-v0/ (POSIX); each ships as the same link.
        for link in (path for path in cache.rglob("*") if path.is_symlink()):
            copy = shipped / link.relative_to(cache)
            assert copy.is_symlink() and os.readlink(copy) == os.readlink(link), copy
        # The payload prunes its cache to the lock after staging; the rebuild below reads that.
        native.prune_uv_cache_to_lock(shipped, project)

        # A fresh mutable venv rebuilds OFFLINE from the shipped cache alone.
        shutil.rmtree(cache, ignore_errors=True)
        shutil.rmtree(tmp_path / "first", ignore_errors=True)
        shutil.rmtree(project / ".venv", ignore_errors=True)
        result = subprocess.run(
            [uv, "sync", "--python", sys.executable, "--frozen", "--offline"],
            env={**env, "UV_CACHE_DIR": str(shipped)}, cwd=project,
            capture_output=True, text=True, timeout=60,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert "Building" not in result.stderr and "Built" not in result.stdout, result.stderr + result.stdout
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    python = project / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    probe = subprocess.run(
        [str(python), "-I", "-c",
         "import cache_proof, wheel_proof; print(cache_proof.VALUE); print(wheel_proof.__version__)"],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=True, timeout=30,
    )
    assert probe.stdout.splitlines() == ["installed from cached wheel", "1.0"]


def test_native_dispatch_isolates_process_state_on_real_child_failure(tmp_path, monkeypatch):
    # Compiler provisioning has its own native test; this probe must stop
    # at the invalid revision without installing tools on a developer host.
    monkeypatch.setattr("pm.native_build.prepare_windows_environment", lambda **kwargs: dict(kwargs["env"]))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "user-home"))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "user-tools"))
    before = dict(os.environ)
    out = tmp_path / "output"
    assert native.stage_native(SimpleNamespace(out=str(out), ref="missing-build-test-ref", cache=tmp_path / "cache")) != 0
    assert dict(os.environ) == before
    assert not (tmp_path / "user-home").exists()
    assert not (tmp_path / "user-tools").exists()
    assert not (out / "manifest.json").exists()
    assert not list(out.glob(".build-*"))


def test_native_preparation_refuses_symlinked_output_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr("pm.prepare_tools", lambda *args, **kwargs: pytest.fail("unsafe output reached acquisition"))
    output = tmp_path / "payload"
    output.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("untouched", encoding="utf-8")
    (output / "hermes-agent").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink|escaped"):
        native.prepare_native(out=output, ref="HEAD", source=Path(__file__).resolve().parents[2],
                              cache=tmp_path / "cache")
    assert (outside / "keep").read_text() == "untouched"
    assert not output.with_name(output.name + ".prepared.json").exists()


@pytest.mark.parametrize("cache_source,explicit_compilers,status", [
    ("explicit", True, 17), ("ambient", False, 0), ("default", False, 17),
])
def test_native_dispatch_child_environment(tmp_path, monkeypatch, cache_source, explicit_compilers, status):
    from pm.packages import uv_cache_dir

    monkeypatch.setattr(Path, "home", lambda: tmp_path / "host")
    monkeypatch.setattr("pm.native_build.prepare_windows_environment", lambda **kwargs: dict(kwargs["env"]))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "user"))
    monkeypatch.delenv("UV_CACHE_DIR", raising=False)
    ambient = tmp_path / "ambient"
    if cache_source != "default":
        monkeypatch.setenv("UV_CACHE_DIR", str(ambient))
    cache = {"explicit": tmp_path / "explicit", "ambient": ambient, "default": uv_cache_dir()}[cache_source]
    compilers = {}
    for key, name in (("CARGO_HOME", ".cargo"), ("RUSTUP_HOME", ".rustup")):
        home = tmp_path / ("custom" if explicit_compilers else "host") / name
        home.mkdir(parents=True)
        (home / "fixture-state").write_text(key, encoding="utf-8")
        compilers[key] = str(home)
        monkeypatch.delenv(key, raising=False)
        if explicit_compilers:
            monkeypatch.setenv(key, str(home))
    before, run, homes = dict(os.environ), subprocess.run, []
    observed = tmp_path / "child.json"

    def child(command, *, cwd, env, check):
        assert command[command.index("-m") + 1] == "scripts.bundles.native"
        return run([sys.executable, "-c",
                    "import os,json,sys; from pathlib import Path; "
                    "Path(sys.argv[1]).write_text(json.dumps(dict(os.environ))); "
                    "assert all((Path(os.environ[k])/'fixture-state').read_text() == k for k in ('CARGO_HOME','RUSTUP_HOME')); "
                    "p=Path(os.environ['UV_CACHE_DIR']); p.mkdir(parents=True,exist_ok=True); "
                    "f=p/'reused'; f.write_text(f.read_text()+'x' if f.exists() else 'x'); sys.exit(int(sys.argv[2]))",
                    str(observed), str(status)], cwd=cwd, env=env, check=check)

    monkeypatch.setattr(native.subprocess, "run", child)
    out = tmp_path / "payload"
    for _ in range(2):
        assert native.stage_native(SimpleNamespace(out=out, ref="HEAD", cache=cache if cache_source == "explicit" else None)) == status
        env = json.loads(observed.read_text(encoding="utf-8-sig"))
        homes.append(Path(env["HOME"]))
        assert env["HOME"] == env["USERPROFILE"] != str(tmp_path / "host")
        assert {key: env[key] for key in compilers} == compilers
        assert Path(env["UV_CACHE_DIR"]) == cache
        assert Path(env["HERMES_RUNTIME_DIR"]) == out / "tools"
        assert Path(env["HERMES_HOME"]) == homes[-1] / ".hermes"
    assert (cache / "reused").read_text(encoding="utf-8-sig") == "xx"
    assert all(not home.exists() for home in homes)
    assert dict(os.environ) == before


@pytest.mark.require_symlinks
def test_pack_uv_cache_archive_rejects_symlinks(tmp_path):
    source = tmp_path / "uv-cache"
    (source / "archive-v0" / "bucket").mkdir(parents=True)
    (source / "archive-v0" / "bucket" / "file.py").write_text("ok\n", encoding="utf-8")
    os.symlink("file.py", source / "archive-v0" / "bucket" / "link.py")
    with pytest.raises(ValueError, match="symlink"):
        native.pack_uv_cache_archive(source, tmp_path / "bad.hpkg")
    assert not (tmp_path / "bad.hpkg").exists()


def test_native_prepared_validates_windows_archive(tmp_path, monkeypatch):
    """Windows native preparation ships uv-cache.hpkg instead of a loose directory, and
    native_prepared validates the archive digest on win32 targets while rejecting mixed layouts."""
    from scripts.build.inputs import AgentInputs, RESOURCE_ENV
    from scripts.bundles import native_prepared

    source = tmp_path / "uv-cache"
    (source / "archive-v0" / "bucket").mkdir(parents=True)
    (source / "archive-v0" / "bucket" / "file.py").write_text("ok\n", encoding="utf-8")

    out = tmp_path / "win-payload"
    for rel in ("hermes-agent/pyproject.toml", "tools/python/python.exe",
                "venv/Lib/site-packages/marker.py", "pm-runtime/Lib/site-packages/marker.py",
                "enabled-features.json"):
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('[project]\nname = "hermes-agent"\nversion = "0.1.0"\n' if rel.endswith(".toml") else "ok\n",
                     encoding="utf-8")
    (out / "pm-runtime" / "pm-runtime.json").write_text(
        json.dumps({"python": "../tools/python/python.exe", "sitePackages": "Lib/site-packages"}),
        encoding="utf-8",
    )
    for name in RESOURCE_ENV:
        d = out / "hermes-agent" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "keep").write_text("ok\n", encoding="utf-8")
    native.pack_uv_cache_archive(source, out / "uv-cache.hpkg")

    inputs = AgentInputs(
        project=out / "hermes-agent" / "pyproject.toml",
        code=out / "hermes-agent",
        repo="hermes-agent",
        placement="contained",
        target="win32-x64",
        python=out / "tools" / "python" / "python.exe",
        site_packages=out / "venv" / "Lib" / "site-packages",
        environment=out / "venv",
        tools=out / "tools",
        pm_runtime=out / "pm-runtime",
        ref="HEAD",
        resources={name: out / "hermes-agent" / name for name in RESOURCE_ENV},
        features=out / "enabled-features.json",
    )
    monkeypatch.setattr(native_prepared, "current_target", lambda: "win32-x64")
    prepared = native_prepared.publish_prepared(out, tmp_path, "a" * 40, inputs)
    loaded = native_prepared.load_prepared(prepared)
    assert loaded.target == "win32-x64"

    # Tampering with uv-cache.hpkg invalidates the prepared record.
    (out / "uv-cache.hpkg").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="prepared bytes changed"):
        native_prepared.load_prepared(prepared)

    # A loose cache beside the archive is a mixed layout, refused before anything is recorded.
    (out / "uv-cache").mkdir()
    with pytest.raises(ValueError, match="without loose uv-cache/"):
        native_prepared.publish_prepared(out, tmp_path, "a" * 40, inputs)


def test_pack_uv_cache_archive_packs_a_member_too_big_for_a_plain_zip_header(tmp_path, monkeypatch):
    """zipfile picks a member's ZIP64 header from the size it is told before writing, so a cache
    file past the plain header's 2 GiB limit must be announced up front or the pack aborts."""
    import zipfile

    source = tmp_path / "uv-cache"
    bucket = source / "archive-v0" / "bucket"
    bucket.mkdir(parents=True)
    (bucket / "big.dll").write_bytes(b"x" * 8192)
    (bucket / "small.py").write_bytes(b"ok\n")
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 4096)  # stands in for 2 GiB - 1

    archive = tmp_path / "uv-cache.hpkg"
    assert native.pack_uv_cache_archive(source, archive) == 2
    with zipfile.ZipFile(archive) as zf:
        assert zf.read("archive-v0/bucket/big.dll") == b"x" * 8192
        assert zf.read("archive-v0/bucket/small.py") == b"ok\n"


def test_pack_uv_cache_archive_fails_when_a_cache_dir_cannot_be_listed(tmp_path, monkeypatch):
    """``os.walk`` skips a directory it cannot list unless told otherwise. The archive would then
    lack that subtree, and preparation deletes the loose cache it was packed from."""
    for bucket in ("readable", "unlistable"):
        (tmp_path / "uv-cache" / "archive-v0" / bucket).mkdir(parents=True)
        (tmp_path / "uv-cache" / "archive-v0" / bucket / "module.py").write_text("ok\n", encoding="utf-8")
    listing = os.scandir

    def scandir(path="."):
        if os.path.basename(path) == "unlistable":
            raise PermissionError(13, "Permission denied", path)
        return listing(path)

    monkeypatch.setattr(os, "scandir", scandir)
    archive = tmp_path / "uv-cache.hpkg"
    with pytest.raises(PermissionError):
        native.pack_uv_cache_archive(tmp_path / "uv-cache", archive)
    assert not archive.exists()


def _killed_pack(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Pack in a child that dies mid-write (``os._exit``, so no ``finally`` runs); return the
    source, the payload directory and the partial file the child left there."""
    source = tmp_path / "uv-cache"
    (source / "archive-v0" / "bucket").mkdir(parents=True)
    (source / "archive-v0" / "bucket" / "module.py").write_text("ok\n", encoding="utf-8")
    out = tmp_path / "payload"
    out.mkdir()
    killed = subprocess.run(
        [sys.executable, "-c",
         "import os, shutil, sys\n"
         "from pathlib import Path\n"
         "from scripts.bundles import native\n"
         "shutil.copyfileobj = lambda *args, **kwargs: os._exit(9)\n"
         "native.pack_uv_cache_archive(Path(sys.argv[1]), Path(sys.argv[2]))\n",
         str(source), str(out / "uv-cache.hpkg")],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, check=False)
    assert killed.returncode == 9, killed.stderr
    [partial] = out.iterdir()
    return source, out, partial


def test_repacking_after_a_killed_pack_leaves_only_the_archive(tmp_path):
    """Desktop packaging ships the whole payload directory, so the partial archive a killed pack
    leaves there must be gone once the next preparation packs again."""
    source, out, _ = _killed_pack(tmp_path)

    native.pack_uv_cache_archive(source, out / "uv-cache.hpkg")

    assert [entry.name for entry in out.iterdir()] == ["uv-cache.hpkg"]


def test_repacking_replaces_a_link_left_at_the_staging_name_without_writing_through_it(tmp_path):
    """Whatever an earlier run left at the staging name is replaced, never opened for writing: a
    link there would truncate the file it points to."""
    source, out, partial = _killed_pack(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"not the payload's\n")
    partial.unlink()
    os.link(outside, partial)

    native.pack_uv_cache_archive(source, out / "uv-cache.hpkg")

    assert outside.read_bytes() == b"not the payload's\n"
    assert [entry.name for entry in out.iterdir()] == ["uv-cache.hpkg"]


# Git for Windows builds x64 PortableGit under ucrt64/ and arm64 under clangarm64/.
@pytest.mark.parametrize(("mingw", "target"), [("ucrt64", "win32-x64"), ("clangarm64", "win32-arm64")])
def test_trim_portable_git_removes_allowlisted_docs_and_vim_while_preserving_runtime_and_licenses(
        tmp_path, mingw, target):
    """PortableGit trimming removes only audited non-license files under usr/share/vim and
    <mingw>/share/doc/git-doc, keeping bash.exe, git.exe, coreutils, zoneinfo, and all licenses."""
    from pm.lock import Facts, Lockfile
    from pm.store import current_target, tree_digest
    from scripts.bundles.payload import record_tools

    root = tmp_path / "payload"
    store = root / "tools"
    git_dir = store / f"git-2.56.1+1-{target}"
    keep_files = [
        "cmd/git.exe",
        "usr/bin/bash.exe",
        "usr/bin/sh.exe",
        "usr/bin/ssh.exe",
        f"{mingw}/libexec/git-core/git-remote-https.exe",
        "usr/share/licenses/git/COPYING",
        f"{mingw}/share/doc/xz/COPYING",
        f"{mingw}/share/doc/xz/COPYING.GPLv2",
        "usr/share/vim/vim92/LICENSE",
        f"{mingw}/lib/tcl8.6/license.terms",
        f"{mingw}/share/zoneinfo/UTC",
        # Non-license siblings of the trimmed trees bound the allowlist.
        "usr/share/perl5/core_perl/strict.pm",
        f"{mingw}/share/doc/xz/README",
    ]
    drop_files = [
        "usr/share/vim/vim92/doc/help.txt",
        "usr/share/vim/vim92/syntax/python.vim",
        f"{mingw}/share/doc/git-doc/git-commit.adoc",
        f"{mingw}/share/doc/git-doc/RelNotes/2.56.0.adoc",
        f"{mingw}/lib/tcl8.6/init.tcl",
        f"{mingw}/lib/tk8.6/tk.tcl",
        f"{mingw}/share/git-gui/lib/about.tcl",
        f"{mingw}/share/gitk/lib/msgs/de.msg",
    ]
    for rel in keep_files + drop_files:
        p = git_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rel, encoding="utf-8")

    facts_path = store / "facts.json"
    untrimmed = tree_digest(git_dir)
    facts_path.write_text(json.dumps({
        "schema": 1,
        "packages": {
            "git": {
                "entry": git_dir.name,
                "version": "2.56.1+1",
                "target": target,
                "artifacts": ["a" * 64],
                "digest": untrimmed,
            }
        },
    }), encoding="utf-8")

    removed = native.trim_portable_git(git_dir)
    assert removed == len(drop_files)
    for rel in drop_files:
        assert not (git_dir / rel).exists(), f"should have been trimmed: {rel}"
    for rel in keep_files:
        assert (git_dir / rel).is_file(), f"must be preserved: {rel}"
    # Empty trimmed subdirectory pruned cleanly.
    assert not (git_dir / f"{mingw}/share/doc/git-doc").exists()

    # Preparation trims before record_tools, which must publish the trimmed tree's
    # digest rather than keep the staged (untrimmed) one.
    lock = Lockfile(tmp_path / "lock.json")
    lock.set_pin("git", "2.56.1+1", {current_target(): {
        "url": "https://example.invalid/git.zip", "sha256": "a" * 64,
    }})
    lock.save()
    record_tools(root, lock.path, current_target(), {"git": git_dir.name})
    published = Facts(facts_path, strict=True).get("git")["digest"]
    assert published == tree_digest(git_dir) != untrimmed


@pytest.mark.platforms("posix")
def test_trim_portable_git_leaves_a_symlinked_trim_root_and_its_target_alone(tmp_path):
    """A trim root that is a link is skipped, so nothing outside the staged tree is deleted."""
    outside = tmp_path / "outside"
    (outside / "vim92").mkdir(parents=True)
    (outside / "vim92" / "defaults.vim").write_text("outside", encoding="utf-8")
    git_dir = tmp_path / "tools" / "git-2.56.1+1-win32-x64"
    (git_dir / "usr/share").mkdir(parents=True)
    (git_dir / "usr/share/vim").symlink_to(outside, target_is_directory=True)

    assert native.trim_portable_git(git_dir) == 0
    assert (outside / "vim92" / "defaults.vim").is_file()
    assert (git_dir / "usr/share/vim").is_symlink()


def test_pack_uv_cache_archive_aligns_buckets_on_64k_boundaries_for_msix_deltas(tmp_path):
    """Each archive-v0/<bucket> and the non-archive tail start on a 64 KiB MSIX block boundary
    with LFH-only padding so changing an early wheel never cascades block-hash changes across
    unchanged subsequent buckets."""
    import hashlib
    import zipfile

    block = 65_536

    def _populate_cache(root: Path, bucket_a_payload: bytes, extra_early_bucket: bool = False) -> None:
        if extra_early_bucket:
            b0 = root / "archive-v0" / "0000early"
            b0.mkdir(parents=True)
            (b0 / "a.bin").write_bytes(b"E" * 50_000)
            (b0 / "b.txt").write_text("early\n", encoding="utf-8")
        ba = root / "archive-v0" / "bucket-a"
        ba.mkdir(parents=True)
        (ba / "mod.bin").write_bytes(bucket_a_payload)
        (ba / "meta.txt").write_text("a\n", encoding="utf-8")
        for idx in range(1, 6):
            bk = root / "archive-v0" / f"bucket-{idx}"
            bk.mkdir(parents=True)
            # Distinct deterministic bytes spanning >1 MSIX 64 KiB block per bucket.
            payload = bytes(((idx * 31 + i) & 0xFF) for i in range(90_000))
            (bk / "wheel.bin").write_bytes(payload)
            (bk / "RECORD").write_text(f"bucket-{idx}\n", encoding="utf-8")
        tail = root / "wheels-v6" / "pypi" / "pkg"
        tail.mkdir(parents=True)
        (tail / "index.msgpack").write_bytes(b"T" * 1024)

    def _block_hashes(archive: Path) -> set[str]:
        raw = archive.read_bytes()
        return {hashlib.sha256(raw[i:i + block]).hexdigest() for i in range(0, len(raw), block)}

    src1 = tmp_path / "cache1"
    src2 = tmp_path / "cache2"
    _populate_cache(src1, b"A" * 70_000, extra_early_bucket=False)
    _populate_cache(src2, b"A" * 70_017, extra_early_bucket=True)  # size shift + inserted early bucket

    hpkg1 = tmp_path / "v1.hpkg"
    hpkg2 = tmp_path / "v2.hpkg"
    native.pack_uv_cache_archive(src1, hpkg1)
    native.pack_uv_cache_archive(src2, hpkg2)

    for hpkg in (hpkg1, hpkg2):
        with zipfile.ZipFile(hpkg) as zf:
            assert zf.testzip() is None
            seen_sections: set[tuple[int, str]] = set()
            for info in zf.infolist():
                # Central Directory stays free of LFH-only alignment padding.
                assert info.extra == b""
                sec = (0, info.filename.split("/", 2)[1]) if info.filename.startswith("archive-v0/") else (1, "")
                if sec not in seen_sections:
                    seen_sections.add(sec)
                    assert info.header_offset % block == 0, f"{info.filename} started at unaligned {info.header_offset}"

    # Every unchanged bucket-1..5 must keep 100% of its 64 KiB block hashes across the update.
    raw1, raw2 = hpkg1.read_bytes(), hpkg2.read_bytes()
    h1 = _block_hashes(hpkg1)
    with zipfile.ZipFile(hpkg2) as zf:
        infos = zf.infolist()
        for idx in range(1, 6):
            prefix = f"archive-v0/bucket-{idx}/"
            sec_infos = [i for i in infos if i.filename.startswith(prefix)]
            start = sec_infos[0].header_offset
            next_idx = infos.index(sec_infos[-1]) + 1
            end = infos[next_idx].header_offset
            assert start % block == 0 and end % block == 0
            for off in range(start, end, block):
                assert hashlib.sha256(raw2[off:off + block]).hexdigest() in h1
    assert raw1 != raw2


def _next_bucket_offset_after_sized_member(tmp_path: Path, monkeypatch, *, band: str, end_mod: int) -> int:
    """Pack bucket a (1.bin of 10 bytes, then 2.bin) and bucket b; return b's first header offset.

    2.bin is sized so bucket a ends *end_mod* bytes past a 64 KiB block before padding. ZIP64_LIMIT
    shrinks to 200,000 bytes the way CPython's own ZIP64 tests shrink it: a ``past_limit`` 2.bin is
    over it, a ``near_limit`` one is within the 5% below it, where zipfile writes a ZIP64 record too,
    and a ``small`` one gets no record.
    """
    import zipfile

    limit = 200_000
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", limit)
    floor = {"past_limit": limit + 1, "near_limit": int(limit / 1.05) + 1, "small": 1_000}[band]
    record = 0 if band == "small" else 20
    # Unpadded, bucket a is two 30-byte headers, two 18-byte names, 1.bin, 2.bin's ZIP64 record and 2.bin.
    fixed = 2 * 30 + 2 * len("archive-v0/a/1.bin") + 10 + record
    size = floor + (end_mod - fixed - floor) % 65_536
    assert (size * 1.05 > limit) == bool(record) and (band == "past_limit" or size <= limit)

    cache = tmp_path / "cache"
    (cache / "archive-v0" / "a").mkdir(parents=True)
    (cache / "archive-v0" / "a" / "1.bin").write_bytes(b"x" * 10)
    (cache / "archive-v0" / "a" / "2.bin").write_bytes(b"y" * size)
    (cache / "archive-v0" / "b").mkdir()
    (cache / "archive-v0" / "b" / "1.bin").write_bytes(b"z" * 10)
    hpkg = tmp_path / "uv-cache.hpkg"
    native.pack_uv_cache_archive(cache, hpkg)
    with zipfile.ZipFile(hpkg) as zf:
        assert zf.testzip() is None
        assert zf.read("archive-v0/a/2.bin") == b"y" * size
        return zf.getinfo("archive-v0/b/1.bin").header_offset


@pytest.mark.parametrize("end_mod", [1_000, 25], ids=["record-uncounted", "pad-and-record-overflow-the-extra-field"])
def test_pack_uv_cache_archive_counts_the_zip64_record_zipfile_adds_below_the_limit(tmp_path, monkeypatch, end_mod):
    """Sized without that record, the padding left the next bucket 20 bytes off its block, or with
    the record overflowed the header's 65,535-byte extra field and the pack failed."""
    offset = _next_bucket_offset_after_sized_member(tmp_path, monkeypatch, band="near_limit", end_mod=end_mod)

    assert offset % 65_536 == 0


@pytest.mark.parametrize("band, end_mod", [
    ("past_limit", 5),
    ("past_limit", 65_534),
    ("near_limit", 65_534),
    ("small", 65_534),
], ids=["zip64-remainder-past-its-room", "zip64-after-a-1-to-3-byte-remainder",
        "near-limit-after-a-1-to-3-byte-remainder", "no-zip64-after-a-1-to-3-byte-remainder"])
def test_pack_uv_cache_archive_splits_padding_the_last_header_cannot_hold(tmp_path, monkeypatch, band, end_mod):
    """A ZIP64 header has 65,515 bytes of extra field left, and padding is 0 or 4+ bytes. A remainder
    over 65,515 bytes, or of 1-3 bytes (taken as one more block), is split with the member before."""
    offset = _next_bucket_offset_after_sized_member(tmp_path, monkeypatch, band=band, end_mod=end_mod)

    assert offset % 65_536 == 0


def test_staged_uv_cache_prune_drops_an_editable_bucket_only_its_pointer_names(tmp_path):
    """The bundle stages the uv cache, then prunes it. An editable wheel without a PEP 660
    ``__editable__*.pth`` is found only through its ``sdists-v*/editable`` pointer (on Windows an
    ``archive-v0/<id>`` text file), so staging keeps the pointer for the prune to read."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "uv.lock").write_text(
        'version = 1\n\n[[package]]\nname = "editable-app"\nversion = "0.1.0"\n'
        '\n[[package]]\nname = "pkg"\nversion = "1.0"\n',
        encoding="utf-8",
    )
    src = tmp_path / "src-cache"
    editable = src / "archive-v0" / "EDITBUCKET123456"
    (editable / "editable_app-0.1.0.dist-info").mkdir(parents=True)
    (editable / "editable_app.pth").write_text("C:/runner/tmp/project\n", encoding="utf-8")
    revision = src / "sdists-v10" / "editable" / "41249dcef36e59ed" / "rev1"
    revision.mkdir(parents=True)
    (revision.parent / "revision.rev").write_bytes(b"rev")
    (revision / "editable_app-0.1.0-py3-none-any").write_text("archive-v0/EDITBUCKET123456", encoding="utf-8")
    built = Path("sdists-v10", "pypi", "pkg", "1.0", "abc", "pkg-1.0.whl")
    (src / built).parent.mkdir(parents=True)
    (src / built).write_bytes(b"w")

    shipped = tmp_path / "shipped-cache"
    native.stage_uv_cache(src, shipped)
    native.prune_uv_cache_to_lock(shipped, repo)

    assert not (shipped / "archive-v0" / "EDITBUCKET123456").exists()
    assert not (shipped / "sdists-v10" / "editable").exists()
    assert (shipped / built).is_file()


def _make_seal_payload_fixture(root: Path) -> tuple[Path, Path, Path]:
    import shlex

    lib = f"lib/python{sys.version_info.major}.{sys.version_info.minor}"
    (root / "hermes-agent").mkdir(parents=True)
    (root / "hermes-agent" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    (root / "pm-runtime" / lib / "site-packages").mkdir(parents=True)
    (root / "pm-runtime" / lib / "site-packages" / "pmdep.py").write_text("Y = 2\n", encoding="utf-8")
    stdlib = root / "tools" / "python-staged" / lib
    stdlib.mkdir(parents=True)
    (stdlib / "os.py").write_text("Z = 3\n", encoding="utf-8")
    staged_python = root / "tools" / "python-staged" / "bin" / "python3"
    staged_python.parent.mkdir(parents=True)
    staged_python.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} \"$@\"\n", encoding="utf-8")
    staged_python.chmod(0o755)
    site = root / "venv" / lib / "site-packages"
    site.mkdir(parents=True)
    cache = root / "uv-cache"
    cache.mkdir(parents=True)
    return site, cache, staged_python


@pytest.mark.platforms("posix")
def test_seal_prepared_site_packs_hpkg_before_linking_uv_cache_on_darwin(tmp_path):
    """On macOS, .hpkg packing removes loose pilot SDK trees before uv-cache links into site-packages
    so uv-cache holds zero dangling symlinks while non-pilot packages still deduplicate via links."""
    from scripts.bundles import native_prepared

    darwin_payload = tmp_path / "darwin-payload"
    site, cache, staged_python = _make_seal_payload_fixture(darwin_payload)
    for pkg, version, bucket in (("lark_oapi", "1.7.5", "bucket-lark"), ("keep_loose", "1.0.0", "bucket-loose")):
        src_body = f'"""Synthetic {pkg}."""\nVALUE = "{pkg}"\n'
        meta_body = f"Metadata-Version: 2.1\nName: {pkg.replace('_', '-')}\nVersion: {version}\n"
        for base in (site, cache / "archive-v0" / bucket):
            (base / pkg).mkdir(parents=True)
            (base / pkg / "__init__.py").write_text(src_body, encoding="utf-8")
            dist = base / f"{pkg}-{version}.dist-info"
            dist.mkdir()
            (dist / "METADATA").write_text(meta_body, encoding="utf-8")

    linux_payload = tmp_path / "linux-payload"
    shutil.copytree(darwin_payload, linux_payload, symlinks=True)

    result = native._seal_prepared_site(
        out=darwin_payload, site=site, payload_cache=cache, python_bin=staged_python, target="darwin-arm64",
    )
    assert [item["package"] for item in result["packed"]] == ["lark_oapi"]
    assert result["linked"] == 2
    assert (site / "lark_oapi.hpkg").is_file()
    assert ((site / "lark_oapi.hpkg").stat().st_mode & 0o777) == 0o644
    assert not (site / "lark_oapi").exists()
    assert not (site / "lark_oapi-1.7.5.dist-info").exists()

    lark_cached = cache / "archive-v0" / "bucket-lark" / "lark_oapi" / "__init__.py"
    loose_cached = cache / "archive-v0" / "bucket-loose" / "keep_loose" / "__init__.py"
    assert lark_cached.is_file() and not lark_cached.is_symlink()
    assert loose_cached.is_symlink() and loose_cached.resolve() == (site / "keep_loose" / "__init__.py").resolve()
    native_prepared._check_links(cache, darwin_payload)

    linux_lib = f"lib/python{sys.version_info.major}.{sys.version_info.minor}"
    linux_site = linux_payload / "venv" / linux_lib / "site-packages"
    linux_cache = linux_payload / "uv-cache"
    linux_python = linux_payload / "tools" / "python-staged" / "bin" / "python3"
    linux_result = native._seal_prepared_site(
        out=linux_payload, site=linux_site, payload_cache=linux_cache, python_bin=linux_python, target="linux-x64",
    )
    assert linux_result["packed"] == []
    assert not (linux_site / "lark_oapi.hpkg").exists()
    assert (linux_cache / "archive-v0" / "bucket-lark" / "lark_oapi" / "__init__.py").is_symlink()


@pytest.mark.platforms("posix")
def test_darwin_hpkg_and_linked_uv_cache_seed_complete_offline_rebuild(tmp_path, monkeypatch):
    """After macOS .hpkg packing + post-pack uv-cache linking, seeding the machine cache from the
    payload still rebuilds both packed and unpacked packages offline with zero dangling links."""
    from pm import packages, paths
    from tests.pm._fixtures import _wheel

    uv = shutil.which("uv")
    assert uv, "native bundle test requires uv"
    dist = tmp_path / "dist"
    dist.mkdir()
    lark_wheel = _wheel(dist, "lark_oapi", "1.7.5", extra={"lark_oapi/core.py": "VALUE = 'lark from cache'\n"})
    loose_wheel = _wheel(dist, "keep_loose", "1.0", extra={"keep_loose/core.py": "VALUE = 'loose from cache'\n"})
    for slug, wheel in (("lark-oapi", lark_wheel), ("keep-loose", loose_wheel)):
        index = dist / "simple" / slug
        index.mkdir(parents=True)
        digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
        (index / "index.html").write_text(f'<a href="../../{wheel.name}#sha256={digest}">{wheel.name}</a>', encoding="utf-8")

    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname="hpkg-cache-proof"\nversion="1.0"\nrequires-python=">=3.11"\n'
        'dependencies=["lark-oapi==1.7.5", "keep-loose==1.0"]\n[tool.uv]\npackage=false\n',
        encoding="utf-8",
    )
    build_cache = tmp_path / "build-cache"
    env = {**os.environ, "UV_CACHE_DIR": str(build_cache), "UV_NO_CONFIG": "1", "UV_PYTHON_DOWNLOADS": "never"}
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(dist)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    index_url = f"http://127.0.0.1:{server.server_port}/simple"
    try:
        for command in ([uv, "lock", "--python", sys.executable, "--index-url", index_url],
                        [uv, "sync", "--python", sys.executable, "--frozen", "--index-url", index_url]):
            built = subprocess.run(command, env=env, cwd=project, capture_output=True, text=True, timeout=60, check=False)
            assert built.returncode == 0, built.stderr
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    payload = tmp_path / "payload"
    _, _, staged_python = _make_seal_payload_fixture(payload)
    shutil.rmtree(payload / "venv")
    shutil.copytree(project / ".venv", payload / "venv", symlinks=True)
    for link in (payload / "venv" / "bin").iterdir():
        if link.is_symlink() and os.path.isabs(os.readlink(link)):
            link.unlink()
            link.symlink_to(staged_python)
    site = next((payload / "venv").glob("lib/python*/site-packages"))
    shutil.rmtree(payload / "uv-cache")
    native.stage_uv_cache(build_cache, payload / "uv-cache")
    sealed = native._seal_prepared_site(
        out=payload, site=site, payload_cache=payload / "uv-cache", python_bin=staged_python, target="darwin-arm64",
    )
    assert [item["package"] for item in sealed["packed"]] == ["lark_oapi"]
    assert (site / "lark_oapi.hpkg").is_file()
    assert not (site / "lark_oapi").exists()
    loose_cached = next((payload / "uv-cache" / "archive-v0").glob("*/keep_loose/core.py"))
    lark_cached = next((payload / "uv-cache" / "archive-v0").glob("*/lark_oapi/core.py"))
    assert loose_cached.is_symlink() and loose_cached.resolve().is_relative_to(site.resolve())
    assert lark_cached.is_file() and not lark_cached.is_symlink()

    monkeypatch.setattr(paths, "store_root", lambda: payload / "tools")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    machine = packages.uv_cache_dir()
    assert (machine / ".seeded").is_file()
    for gone in (payload, build_cache, project / ".venv"):
        shutil.rmtree(gone)

    rebuilt = subprocess.run(
        [uv, "sync", "--python", sys.executable, "--frozen", "--offline"],
        env={**env, "UV_CACHE_DIR": str(machine)}, cwd=project,
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert rebuilt.returncode == 0, rebuilt.stderr
    probe = subprocess.run(
        [str(project / ".venv" / "bin" / "python"), "-I", "-c",
         "import lark_oapi.core as a, keep_loose.core as b; print(a.VALUE); print(b.VALUE)"],
        cwd=tmp_path, capture_output=True, text=True, check=True, timeout=30,
    )
    assert probe.stdout.splitlines() == ["lark from cache", "loose from cache"]
