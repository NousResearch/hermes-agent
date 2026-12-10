"""The floor builder consumes only the two native entries proved in the GPU userland."""
import pytest

from pm.lock import Facts
from pm.package import InstallError
from pm.registry import get_package
from pm.store import tree_digest
from scripts.bundles import native


def test_floor_builder_requires_both_verified_gpu_entries(tmp_path, monkeypatch):
    target = 'linux-x64'
    lock = native._lockfile()
    names = ['llamacpp-cpu', 'llamacpp-vulkan', 'llamacpp-cuda', 'llamacpp-hip']
    store = tmp_path / 'tools'
    for name in names:
        package = get_package(name)
        monkeypatch.setattr(package, 'native_abi_reason', lambda t, p=package: p.host_abi_reason(t, (2, 35)))
    for name in names[2:]:
        package = get_package(name)
        version = lock.version(name)
        assert version is not None
        entry = store / package.store_entry(version, target)
        entry.mkdir(parents=True)
        binary = package.binary(entry, target)
        assert binary is not None
        binary.write_bytes(b'inert pinned fixture')
        Facts(store / 'facts.json').record(name, version, entry.name, package.env(entry, target), store,
                                           target=target, artifacts=[a['sha256'] for a in lock.artifacts(name, target)],
                                           digest=tree_digest(entry))
    assert native._tools_for_builder(names, store, target) == names[:2]
    row = Facts(store / 'facts.json').get('llamacpp-hip')
    assert row is not None
    (store / row['entry'] / 'llama-server').write_bytes(b'changed after the GPU userland probe')
    with pytest.raises(InstallError, match='llamacpp-hip'):
        native._tools_for_builder(names, store, target)
    with pytest.raises(InstallError, match='facts missing'):
        native._tools_for_builder(names, tmp_path / 'empty', target)


def test_compatible_builder_keeps_native_verification_for_every_tool(tmp_path, monkeypatch):
    names = ['llamacpp-cpu', 'llamacpp-vulkan', 'llamacpp-cuda', 'llamacpp-hip']
    for name in names:
        monkeypatch.setattr(get_package(name), 'native_abi_reason', lambda target: None)
    assert native._tools_for_builder(names, tmp_path, 'linux-x64') == names


def test_floor_builder_derives_pre_staged_tools_from_package_minimum_glibc(tmp_path, monkeypatch):
    target = 'linux-x64'
    lock = native._lockfile()
    package = get_package('llamacpp-vulkan')
    monkeypatch.setattr(package, 'minimum_glibc', {target: (2, 38)})
    monkeypatch.setattr(package, 'native_abi_reason', lambda t: package.host_abi_reason(t, (2, 35)))
    version = lock.version('llamacpp-vulkan')
    assert version is not None
    store = tmp_path / 'tools'
    entry = store / package.store_entry(version, target)
    entry.mkdir(parents=True)
    binary = package.binary(entry, target)
    assert binary is not None
    binary.write_bytes(b'inert pinned fixture')
    Facts(store / 'facts.json').record(
        'llamacpp-vulkan', version, entry.name, package.env(entry, target), store,
        target=target, artifacts=[a['sha256'] for a in lock.artifacts('llamacpp-vulkan', target)],
        digest=tree_digest(entry),
    )
    assert native._tools_for_builder(['llamacpp-cpu', 'llamacpp-vulkan'], store, target) == ['llamacpp-cpu']
    from scripts.bundles.stage_x64_gpu import _x64_gpu_tools

    bundled_pkg = get_package('ripgrep')
    monkeypatch.setattr(bundled_pkg, 'minimum_glibc', {target: (2, 38)})
    assert 'ripgrep' in _x64_gpu_tools()


def test_stage_x64_gpu_skips_gpu_prepare_when_no_bundled_tool_needs_newer_glibc(tmp_path, monkeypatch):
    """When optional llama.cpp engines are left to on-demand install, no bundled linux-x64
    tool exceeds Ubuntu 22.04's glibc floor; stage_x64_gpu still provisions the bootstrap Python."""
    from types import SimpleNamespace
    from scripts.bundles import stage_x64_gpu

    assert stage_x64_gpu._x64_gpu_tools() == []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stage_x64_gpu.platform, 'freedesktop_os_release', lambda: {'ID': 'ubuntu', 'VERSION_ID': '24.04'})
    monkeypatch.setattr(stage_x64_gpu.pm, 'current_target', lambda: 'linux-x64')

    prepared = []
    bootstrap_bin = tmp_path / '.build/x64-bootstrap/python-3.14/bin/python3'

    def fake_prepare(names, *, out, target):
        prepared.append((list(names), out, target))

    monkeypatch.setattr(stage_x64_gpu.pm, 'prepare_tools', fake_prepare)
    monkeypatch.setattr(
        stage_x64_gpu,
        'verified_tools',
        lambda names, source_store, target: SimpleNamespace(entries={'python': SimpleNamespace(binary=bootstrap_bin)}),
    )
    env_writes = []
    monkeypatch.setattr(stage_x64_gpu, 'file_commands', lambda name, values: env_writes.append((name, dict(values))))

    stage_x64_gpu.main()

    assert prepared == [(['python'], tmp_path / '.build/x64-bootstrap', 'linux-x64')]
    assert not (tmp_path / 'apps/desktop/build/agent-payload/tools').exists()
    assert env_writes == [('GITHUB_ENV', {'X64_BOOTSTRAP_PYTHON': bootstrap_bin})]
