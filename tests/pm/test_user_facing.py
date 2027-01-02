"""The terminal runs the user's own tools first and Hermes's after them (pm.user_facing)."""
from __future__ import annotations

import os

import pytest

import pm.install
import pm.user_facing
from pm.user_facing import user_facing_path


def test_user_tools_come_before_hermes_and_python_stops_at_the_store_stub(tmp_path, monkeypatch):
    monkeypatch.setattr(pm.install.paths, "store_root", lambda: tmp_path / "store")
    npm, node, python, rg = (str(tmp_path / "store" / name) for name in ("npm", "node", "python", "rg"))
    stub = tmp_path / "AppData" / "Local" / "Microsoft" / "WindowsApps"
    stub.mkdir(parents=True)
    monkeypatch.setattr(pm.install, "_store_path_dirs", lambda: [npm, node, python, rg])
    monkeypatch.setattr(pm.user_facing, "_python_dirs", lambda: [python])
    path = os.pathsep.join([npm, node, python, rg, "/usr/bin", str(stub), "/home/u/bin"])

    # The stub alias would open the Store, so a machine without Python still runs ours.
    assert user_facing_path(path).split(os.pathsep) == [
        "/usr/bin", python, str(stub), "/home/u/bin", npm, node, rg]

    # A real Store Python ships python3.N.exe beside its alias: then the user's Python wins.
    (stub / "python3.13.exe").write_bytes(b"")
    assert user_facing_path(path).split(os.pathsep) == [
        "/usr/bin", str(stub), "/home/u/bin", python, npm, node, rg]

    monkeypatch.setattr(pm.install, "_store_path_dirs", list)
    assert user_facing_path(path) == path


def test_a_sealed_windows_payload_swaps_packaged_tools_for_writable_copies(tmp_path, monkeypatch):
    """cmd.exe cannot start an exe inside WindowsApps; a verified copy outside it can."""
    from pm import paths, registry
    from pm.lock import Facts, Lockfile
    from pm.packages import Nodejs, Python
    from pm.store import current_target, tree_digest
    from pm.user_facing import copies

    shipped, writable = tmp_path / "payload" / "tools", tmp_path / "home" / "tools"
    target, digest = current_target(), "1" * 64
    lock, facts = Lockfile(tmp_path / "lock.json"), Facts(shipped / "facts.json")
    bins = {}
    for package in (Nodejs(), Python()):
        package.verify = lambda entry, target: ""
        monkeypatch.setitem(registry._packages, package.name, package)
        lock.set_pin(package.name, "test", {target: {"url": "https://test.invalid", "sha256": digest}})
        entry = shipped / package.store_entry("test", target)
        binary = package.binary(entry, target)
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"pinned " + package.name.encode())
        facts.record(package.name, "test", entry.name, package.env(entry, target), shipped,
                     target=target, artifacts=[digest], digest=tree_digest(entry))
        bins[package.name] = {root: str(package.binary(root / entry.name, target).parent)
                              for root in (shipped, writable)}
    lock.save()
    monkeypatch.setattr(paths, "lockfile_path", lambda: lock.path)
    monkeypatch.setattr(paths, "store_root", lambda: shipped)
    monkeypatch.setattr(paths, "writable_store_root", lambda: writable)
    monkeypatch.setattr(pm.user_facing, "applies", lambda: True)
    path = os.pathsep.join([bins["python"][shipped], bins["node"][shipped], "/usr/bin"])

    # Lazy installs off: PM makes no copy, so the packaged dirs stay as the fallback.
    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: False)
    assert user_facing_path(path).split(os.pathsep) == [
        "/usr/bin", bins["python"][shipped], bins["node"][shipped]]
    assert pm.user_facing.user_cli_path(path) == path
    assert not writable.exists()

    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: True)
    assert pm.user_facing.user_cli_path(path).split(os.pathsep) == [
        bins["python"][shipped], bins["node"][writable], "/usr/bin"]
    assert user_facing_path(path).split(os.pathsep) == [
        "/usr/bin", bins["python"][writable], bins["node"][writable]]
    assert copies([bins["node"][shipped]]) == [bins["node"][writable]]


def _seed_sealed_and_writable_python(tmp_path, monkeypatch, *, shipped_bytes: bytes, writable_bytes: bytes):
    """Seed a sealed payload store and a pre-existing writable store for the same Python pin."""
    from pm import paths, registry
    from pm.lock import Facts, Lockfile
    from pm.packages import Python
    from pm.store import current_target, tree_digest

    shipped, writable = tmp_path / "payload" / "tools", tmp_path / "home" / "tools"
    target, artifact_sha = current_target(), "2" * 64
    lock = Lockfile(tmp_path / "lock.json")
    package = Python()
    package.verify = lambda entry, target: ""
    monkeypatch.setitem(registry._packages, package.name, package)
    lock.set_pin(package.name, "test", {target: {"url": "https://test.invalid", "sha256": artifact_sha}})
    lock.save()

    entry_name = package.store_entry("test", target)
    digests = {}
    for root, content in ((shipped, shipped_bytes), (writable, writable_bytes)):
        entry = root / entry_name
        binary = package.binary(entry, target)
        binary.parent.mkdir(parents=True)
        binary.write_bytes(content)
        digest = tree_digest(entry)
        digests[root] = digest
        Facts(root / "facts.json").record(
            package.name, "test", entry.name, package.env(entry, target), root,
            target=target, artifacts=[artifact_sha], digest=digest,
        )

    monkeypatch.setattr(paths, "lockfile_path", lambda: lock.path)
    monkeypatch.setattr(paths, "store_root", lambda: shipped)
    monkeypatch.setattr(paths, "writable_store_root", lambda: writable)
    return package, lock, target, shipped, writable, entry_name, digests


def test_writable_copy_replaces_stale_digest_copy_from_prior_install(tmp_path, monkeypatch):
    """A sealed signed payload must replace an unsigned writable copy left by install.ps1."""
    import pytest
    from pm.filesystem import long_root
    from pm.package import InstallError
    from pm.user_facing import writable_copy

    package, _lock, target, shipped, writable, entry_name, digests = _seed_sealed_and_writable_python(
        tmp_path, monkeypatch, shipped_bytes=b"signed python", writable_bytes=b"unsigned python",
    )
    writable_bin = package.binary(writable / entry_name, target)

    # Read-only probe must not return the unsigned copy or overwrite disk.
    assert writable_copy("python", realize=False) is None
    assert writable_bin.read_bytes() == b"unsigned python"

    # Lazy installs off must refuse rather than handing back the unsigned copy.
    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: False)
    with pytest.raises(InstallError):
        writable_copy("python")
    assert writable_bin.read_bytes() == b"unsigned python"

    # Realizing refreshes the writable copy from the sealed payload and records its digest.
    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: True)
    refreshed = writable_copy("python")
    assert refreshed is not None
    copy_facts, copy_store = refreshed
    assert copy_store.root == long_root(writable)
    assert writable_bin.read_bytes() == b"signed python"
    assert copy_facts.get("python")["digest"] == digests[shipped]

    # Subsequent calls see matching digests: read-only probe hits and realize does not re-copy.
    assert writable_copy("python", realize=False) is not None
    monkeypatch.setattr(pm.install, "_install", lambda *a, **kw: pytest.fail("should reuse matching copy"))
    reused = writable_copy("python")
    assert reused is not None
    assert reused[0].get("python")["digest"] == digests[shipped]


def test_install_copy_from_refreshes_stale_digest_and_skips_matching_digest(tmp_path, monkeypatch):
    """Under the store lock, _install(copy_from=...) replaces stale digests and skips matches."""
    from pm.install import _install
    from pm.lock import Facts
    from pm.store import Store

    package, lock, target, shipped, writable, entry_name, digests = _seed_sealed_and_writable_python(
        tmp_path, monkeypatch, shipped_bytes=b"signed python", writable_bytes=b"unsigned python",
    )
    source = (Facts(shipped / "facts.json"), Store(shipped))
    copy_facts, copy_store = Facts(writable / "facts.json"), Store(writable)
    # A racing caller read the stale facts before the first copy published.
    racing_facts = Facts(writable / "facts.json")
    writable_bin = package.binary(writable / entry_name, target)

    # Known-stale digests short-circuit before _entry_current hashes the stale writable tree.
    stale_hash_targets = []
    real_digest_matches = pm.install.digest_matches

    def tracking_digest_matches(root, recorded):
        if root == copy_store.entry(entry_name):
            stale_hash_targets.append(root)
        return real_digest_matches(root, recorded)

    monkeypatch.setattr(pm.install, "digest_matches", tracking_digest_matches)
    _install(package, lock, copy_facts, copy_store, target, copy_from=source)
    assert stale_hash_targets == []
    assert writable_bin.read_bytes() == b"signed python"
    assert copy_facts.get("python")["digest"] == digests[shipped]

    # Once the destination matches the source digest, a second locked call is a no-op, even
    # for the caller holding the pre-copy snapshot: the check reads the facts reloaded under the lock.
    copy_calls = 0
    real_copy = pm.install._copy_verified_source

    def counting_copy(*args, **kwargs):
        nonlocal copy_calls
        copy_calls += 1
        return real_copy(*args, **kwargs)

    monkeypatch.setattr(pm.install, "_copy_verified_source", counting_copy)
    assert racing_facts.get("python")["digest"] == digests[writable]
    _install(package, lock, racing_facts, copy_store, target, copy_from=source)
    assert copy_calls == 0


@pytest.mark.platforms("any")
@pytest.mark.parametrize("failure", [None, "disabled", "read-only"])
def test_msix_search_and_terminal_use_the_same_verified_ripgrep(tmp_path, monkeypatch, failure, caplog):
    from types import SimpleNamespace

    from pm import paths, registry
    from pm.lock import Facts, Lockfile
    from pm.packages import Ripgrep
    from pm.store import current_target, tree_digest
    from tools.builtin.files.operations import Shell
    from tools.builtin.files.search import _bundled_rg

    programs = tmp_path / "Program Files"
    shipped = programs / "WindowsApps/Hermes_1.0.0.0_x64__publisher/payload/tools"
    writable = tmp_path / "writable"
    package, target = Ripgrep(), current_target()
    package.verify = lambda entry, target: ""
    monkeypatch.setitem(registry._packages, package.name, package)
    lock, digest = Lockfile(tmp_path / "lock.json"), "1" * 64
    lock.set_pin(package.name, "test", {target: {"url": "https://test.invalid", "sha256": digest}})
    lock.save()
    entry = shipped / package.store_entry("test", target)
    binary = package.binary(entry, target)
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"pinned ripgrep")
    binary.chmod(0o755)
    (shipped.parent / "manifest.json").write_text("{}", encoding="utf-8")
    Facts(shipped / "facts.json").record(package.name, "test", entry.name, package.env(entry, target), shipped,
                                         target=target, artifacts=[digest], digest=tree_digest(entry))
    monkeypatch.setattr(paths, "lockfile_path", lambda: lock.path)
    monkeypatch.setattr(paths, "store_root", lambda: shipped)
    monkeypatch.setattr(paths, "writable_store_root", lambda: writable)
    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr(pm.user_facing, "applies", lambda: True)
    monkeypatch.setenv("ProgramFiles", str(programs))
    assert pm.user_facing.in_package()
    copied = writable / entry.name / binary.name

    if failure:
        with monkeypatch.context() as blocked:
            if failure == "disabled":
                blocked.setattr(pm.install, "lazy_installs_allowed", lambda: False)
            else:
                def read_only(*args, **kwargs):
                    raise PermissionError("read-only store")

                blocked.setattr(pm.install, "_install", read_only)
            assert _bundled_rg() is None
            assert pm.user_facing.copies([str(binary.parent)]) == []
            assert "Install ripgrep" in caplog.text
            assert not copied.exists()

    shell = Shell(SimpleNamespace(uses_host_filesystem=True))
    assert shell.resolve_command("rg") == copied.as_posix()
    copied.write_bytes(b"damaged")
    with monkeypatch.context() as blocked:
        blocked.setattr(pm.install, "lazy_installs_allowed", lambda: False)
        assert _bundled_rg() is None
        assert copied.read_bytes() == b"damaged"
        # An existing terminal may still have the rejected copy on PATH.
        blocked.setattr(shell, "lookup_cwd", lambda: None)
        blocked.setattr(shell, "run", lambda *a, **kw: SimpleNamespace(exit_code=0, stdout=copied.as_posix()))
        assert shell.resolve_command("rg") is None
        blocked.setattr(shell, "run", lambda *a, **kw: SimpleNamespace(exit_code=0, stdout=binary.as_posix()))
        assert shell.resolve_command("rg") is None
        external = (tmp_path / "external" / binary.name).as_posix()
        blocked.setattr(shell, "run", lambda *a, **kw: SimpleNamespace(exit_code=0, stdout=external))
        assert shell.resolve_command("rg") == external
    assert shell.resolve_command("rg") == copied.as_posix()
    assert copied.read_bytes() == binary.read_bytes()
    assert pm.user_facing.copies([str(binary.parent)]) == [str(copied.parent)]
    assert pm.installed_package("ripgrep").binary == binary


def test_one_path_build_locates_the_store_once_and_the_next_build_looks_again(tmp_path, monkeypatch):
    """Every terminal command builds this PATH; each store lookup reads the install stamp and launcher from disk."""
    import pm.environments

    lookups = []

    def locate(project_root):
        lookups.append(project_root)
        return tmp_path / f"store-{len(lookups)}"

    monkeypatch.setattr(pm.environments, "store_root", locate)

    user_facing_path("/usr/bin")
    assert len(lookups) == 1
    user_facing_path("/usr/bin")
    assert len(lookups) == 2


def test_one_command_environment_reads_the_store_once_and_the_next_reads_it_again(tmp_path, monkeypatch):
    """The whole PATH of a command (managed runtimes, then the user's tools first) comes from one look."""
    import pm.environments
    import pm.install
    from terminal_backends import local

    reads = {"root": 0, "facts": 0, "lockfile": 0}

    def counted(name, read):
        def call(*args):
            reads[name] += 1
            return read(*args)
        return call

    monkeypatch.setattr(pm.environments, "store_root", counted("root", lambda _project: tmp_path / "store"))
    monkeypatch.setattr(pm.install, "_facts", counted("facts", pm.install._facts))
    monkeypatch.setattr(pm.install, "_lockfile", counted("lockfile", pm.install._lockfile))

    local._make_run_env({"PATH": "/usr/bin"})
    assert reads == {"root": 1, "facts": 1, "lockfile": 1}
    local._make_run_env({"PATH": "/usr/bin"})
    assert reads == {"root": 2, "facts": 2, "lockfile": 2}


def test_a_projects_commands_get_the_shells_order_with_every_hermes_dir_last(tmp_path, monkeypatch):
    """Unlike the terminal's order, Hermes's environments and launcher dir move behind too, also
    when this process inherited them in front (an agent started it)."""
    from pm import environments, paths
    from pm.user_facing import active_user_venv, project_command_path

    store, older = str(tmp_path / "store" / "node-2"), str(tmp_path / "store" / "node-1")
    monkeypatch.setattr(pm.install.paths, "store_root", lambda: tmp_path / "store")
    monkeypatch.setattr(pm.install, "_store_path_dirs", lambda: [store])
    monkeypatch.setattr(pm.user_facing, "_python_dirs", list)
    monkeypatch.setattr(environments, "installs_root", lambda: tmp_path / "installs")
    runtime = str(tmp_path / "installs" / "key" / "environments" / "1" / "venv" / "bin")
    launcher = str(paths.repo_root() / ".hermes" / "bin")
    venv, added = tmp_path / "project" / "bin", str(tmp_path / "from-env-file")
    venv.mkdir(parents=True)
    (venv / ("python.exe" if os.name == "nt" else "python")).touch()
    (venv.parent / "pyvenv.cfg").touch()
    user = [str(venv), str(tmp_path / "usr-bin")]

    monkeypatch.setattr(environments, "_inherited_path", os.pathsep.join([launcher, runtime, older, *user]))
    path = project_command_path(os.pathsep.join([store, launcher, runtime, older, added, *user]))
    assert path.split(os.pathsep) == [*user, added, store, launcher, runtime, older]
    assert active_user_venv(path) == str(venv.parent)
    assert active_user_venv(os.pathsep.join([runtime, str(venv)])) == str(venv.parent)  # no Python in the first

    (tmp_path / "installs" / "key" / "environments" / "1" / "venv" / "bin").mkdir(parents=True)
    for name in ("python", "python.exe"):
        (tmp_path / "installs" / "key" / "environments" / "1" / "venv" / "bin" / name).touch()
    (tmp_path / "installs" / "key" / "environments" / "1" / "venv" / "pyvenv.cfg").touch()
    assert active_user_venv(os.pathsep.join([runtime, str(venv)])) is None  # Hermes's own is never the user's
