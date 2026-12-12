"""Receipt validation uses packaged output, not just a source stamp."""
import json
import struct

import pytest

from hermes_cli import desktop_update_verify as verify
from tests.hermes_cli.test_source_build import copy_freshness_scripts, stamp_product, use_host_node_as_pm_node


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    desktop = tmp_path / 'apps/desktop'
    resources = desktop / 'release/fixture/resources'
    dist = resources / 'app.asar.unpacked/dist'
    (dist / 'assets').mkdir(parents=True)
    (dist / 'index.html').write_text('<script type="module" src="./assets/index.js"></script>', encoding='utf-8')
    (dist / 'assets/index.js').write_text('export {};', encoding='utf-8')
    entry = b'import "electron";'
    (dist / 'electron-main.mjs').write_bytes(entry)
    package = json.dumps({'main': 'dist/electron-main.mjs'}).encode()
    header = json.dumps({'files': {'package.json': {'size': len(package), 'offset': '0'}, 'dist': {'files': {'electron-main.mjs': {'size': len(entry), 'unpacked': True}}}}}).encode()
    padded = header + b'\0' * (-len(header) % 4)
    archive = resources / 'app.asar'
    archive.write_bytes(struct.pack('<4I', 4, 8 + len(padded), 4 + len(padded), len(header)) + padded + package)
    (tmp_path / '.gitignore').write_text('apps/desktop/release/\n', encoding='utf-8')
    monkeypatch.setattr(verify, '_desktop_packaged_executable', lambda _: resources.parent / 'Hermes.exe')
    monkeypatch.setattr(verify, '_desktop_exe_integrity_error', lambda _: None)
    # Host-independent artifact contract; executable lookup itself is covered natively.
    from hermes_cli import main_desktop
    monkeypatch.setattr(main_desktop, '_desktop_packaged_executable', lambda _: resources.parent / 'Hermes.exe')
    monkeypatch.setattr(main_desktop, '_packaged_resources_dir', lambda _: resources)
    copy_freshness_scripts(tmp_path)
    stamp_product(tmp_path, "desktop", dist)
    use_host_node_as_pm_node(monkeypatch)
    return tmp_path, archive, dist


def test_readable_packaged_entry_passes(bundle):
    root, _, _ = bundle
    verify.verify_windows_desktop_update(root)


@pytest.mark.parametrize('damage', ['archive', 'truncated', 'entry', 'empty-index', 'unreadable-index', 'no-module'])
def test_current_stamp_does_not_hide_damaged_output(bundle, damage):
    root, archive, dist = bundle
    if damage == 'archive':
        archive.write_bytes(b'not an asar')
    elif damage == 'truncated':
        archive.write_bytes(archive.read_bytes()[:-4])
    elif damage == 'entry':
        (dist / 'electron-main.mjs').write_bytes(b'')
    else:
        (dist / 'index.html').write_bytes({'empty-index': b'', 'unreadable-index': b'\xff', 'no-module': b'<html></html>'}[damage])
    with pytest.raises((RuntimeError, OSError, ValueError)):
        verify.verify_windows_desktop_update(root)


def test_default_root_is_the_imported_checkout_not_cwd(tmp_path, monkeypatch):
    # The Windows hand-off is spawned from HERMES_HOME; the receipt must describe the checkout anyway.
    monkeypatch.chdir(tmp_path)
    seen = {}
    monkeypatch.setattr(verify, '_desktop_packaged_executable', lambda desktop: seen.setdefault('desktop', desktop) and None)
    with pytest.raises(RuntimeError, match='executable is missing'):
        verify.verify_windows_desktop_update()
    assert seen['desktop'] == verify.checkout_root() / 'apps' / 'desktop'
    assert (verify.checkout_root() / 'hermes_cli' / 'desktop_update_verify.py').is_file()
    assert verify.checkout_root() != tmp_path


def _app_only_under(root):
    """A packaged-app lookup that finds an app under *root* and nowhere else."""
    from pathlib import Path

    desktop = (root / 'apps' / 'desktop').resolve()

    def lookup(candidate):
        return desktop / 'release/fixture/Hermes.exe' if Path(candidate).resolve() == desktop else None

    return lookup


def test_caller_root_without_a_packaged_app_falls_back_to_the_checkout(bundle, tmp_path, monkeypatch):
    # A hand-off script read before the pull still passes HERMES_HOME, which never
    # holds a packaged app. The healthy checkout it just wrote must be verified instead.
    checkout, _, _ = bundle
    monkeypatch.setattr(verify, '_desktop_packaged_executable', _app_only_under(checkout))
    monkeypatch.setattr(verify, 'checkout_root', lambda: checkout)
    verify.verify_windows_desktop_update(tmp_path / 'hermes_home')


def test_caller_root_that_has_a_packaged_app_is_verified_as_given(bundle, tmp_path, monkeypatch):
    # Fail-closed: the fallback is for a root with nothing to read, never a way to
    # launder a damaged build past the receipt by switching to a healthy tree.
    checkout, _, _ = bundle
    supplied = tmp_path / 'supplied'
    resources = supplied / 'apps/desktop/release/fixture/resources'
    resources.mkdir(parents=True)
    (resources / 'app.asar').write_bytes(b'not an asar')
    monkeypatch.setattr(verify, '_desktop_packaged_executable', _app_only_under(supplied))
    monkeypatch.setattr(verify, 'checkout_root', lambda: checkout)
    with pytest.raises(RuntimeError, match='archive or main entry is invalid'):
        verify.verify_windows_desktop_update(supplied)


@pytest.mark.parametrize(
    ('install_root', 'relaunch_exe'),
    [
        (r'C:\Users\alice\.hermes\hermes-agent', None),
        (r'C:\Users\alice\.hermes\hermes-agent', ''),
        (r'C:\Users\alice\.hermes\hermes-agent', '   '),
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'C:\Users\alice\.hermes\hermes-agent\apps\desktop\release\win-unpacked\Hermes.exe',
        ),
        (
            r'C:\Users\alice\.hermes\hermes-agent\\',
            r'c:/users/ALICE/.hermes/hermes-agent/apps/desktop/release/win-arm64-unpacked/hermes.exe',
        ),
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'C:\Users\alice\.hermes\hermes-agent\apps\desktop\release\WIN-IA32-UNPACKED\.\sub\..\Hermes.exe',
        ),
        (
            r'\\server\share\hermes-agent',
            r'\\SERVER\Share\hermes-agent\apps\desktop\release\win-unpacked\Hermes.exe',
        ),
        (
            r'\\?\C:\Users\alice\.hermes\hermes-agent',
            r'C:\Users\alice\.hermes\hermes-agent\apps\desktop\release\win-unpacked\Hermes.exe',
        ),
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'\\?\C:\Users\alice\.hermes\hermes-agent\apps\desktop\release\win-arm64-unpacked\Hermes.exe',
        ),
        (
            r'\\server\share\hermes-agent',
            r'\\?\UNC\server\share\hermes-agent\apps\desktop\release\win-unpacked\Hermes.exe',
        ),
    ],
)
def test_windows_relaunch_skew_error_accepts_checkout_unpacked_and_empty_targets(install_root, relaunch_exe):
    assert verify.windows_relaunch_skew_error(install_root, relaunch_exe) is None


@pytest.mark.parametrize(
    ('install_root', 'relaunch_exe'),
    [
        # Legacy NSIS per-user and MSI per-machine Windows installs outside the checkout.
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'C:\Users\alice\AppData\Local\Programs\Hermes\Hermes.exe',
        ),
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'C:\Program Files\Hermes\Hermes.exe',
        ),
        # Prefix-collision directories must never match win*-unpacked.
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'C:\Users\alice\.hermes\hermes-agent\apps\desktop\release\win-unpacked-evil\Hermes.exe',
        ),
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'C:\Users\alice\.hermes\hermes-agent\apps\desktop\release\win-unpacked2\Hermes.exe',
        ),
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'C:\Users\alice\.hermes\hermes-agent\apps\desktop\release\win-unpacked.previous\Hermes.exe',
        ),
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'C:\Users\alice\.hermes\hermes-agent-old\apps\desktop\release\win-unpacked\Hermes.exe',
        ),
        # Path traversal escaping win-unpacked.
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'C:\Users\alice\.hermes\hermes-agent\apps\desktop\release\win-unpacked\..\win-unpacked-evil\Hermes.exe',
        ),
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'C:\Users\alice\.hermes\hermes-agent\apps\desktop\release\win-unpacked\..\..\..\..\Programs\Hermes\Hermes.exe',
        ),
        # Verbatim path carrying '..' is never trusted as normalized.
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'\\?\C:\Users\alice\.hermes\hermes-agent\apps\desktop\release\win-unpacked\..\win-unpacked\Hermes.exe',
        ),
        # Directory itself without a child executable is not a valid relaunch target.
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'C:\Users\alice\.hermes\hermes-agent\apps\desktop\release\win-unpacked',
        ),
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'C:\Users\alice\.hermes\hermes-agent\apps\desktop\release\win-unpacked\\',
        ),
        # Cross-drive / cross-UNC-share mismatch.
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'D:\Users\alice\.hermes\hermes-agent\apps\desktop\release\win-unpacked\Hermes.exe',
        ),
        (
            r'\\server\share\hermes-agent',
            r'\\server\other\hermes-agent\apps\desktop\release\win-unpacked\Hermes.exe',
        ),
        # Relative and drive-relative paths cannot prove checkout ownership.
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'apps\desktop\release\win-unpacked\Hermes.exe',
        ),
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'C:apps\desktop\release\win-unpacked\Hermes.exe',
        ),
        (
            r'C:\Users\alice\.hermes\hermes-agent',
            r'\apps\desktop\release\win-unpacked\Hermes.exe',
        ),
    ],
)
def test_windows_relaunch_skew_error_rejects_external_or_traversing_targets(install_root, relaunch_exe):
    rebuilt = rf'{install_root}\apps\desktop\release\win-unpacked\Hermes.exe'
    err = verify.windows_relaunch_skew_error(install_root, relaunch_exe, rebuilt_exe=rebuilt)
    assert err is not None
    assert relaunch_exe in err
    assert rebuilt in err
    assert 'not replaced' in err

    err_no_rebuilt = verify.windows_relaunch_skew_error(install_root, relaunch_exe)
    assert err_no_rebuilt is not None
    assert relaunch_exe in err_no_rebuilt
    assert 'Update or reinstall' in err_no_rebuilt


def test_verify_reports_relaunch_skew_against_healthy_checkout_and_accepts_unpacked(bundle):
    root, _, _ = bundle
    # Healthy checkout + target inside win-unpacked succeeds.
    verify.verify_windows_desktop_update(
        root,
        relaunch_exe=root / 'apps' / 'desktop' / 'release' / 'win-unpacked' / 'Hermes.exe',
    )
    # Healthy checkout + external NSIS install fails with skew pointing to the rebuilt exe.
    external = r'C:\Users\alice\AppData\Local\Programs\Hermes\Hermes.exe'
    with pytest.raises(RuntimeError, match='not replaced') as exc_info:
        verify.verify_windows_desktop_update(root, relaunch_exe=external)
    assert external in str(exc_info.value)
    assert 'Hermes.exe' in str(exc_info.value)


def test_verify_accepts_symlinked_checkout_spelling_when_both_paths_exist(bundle, tmp_path_factory):
    root, _, _ = bundle
    unpacked = root / 'apps' / 'desktop' / 'release' / 'win-unpacked'
    unpacked.mkdir(parents=True, exist_ok=True)
    exe = unpacked / 'Hermes.exe'
    exe.write_bytes(b'MZ')
    link = tmp_path_factory.mktemp('symlink-parent') / 'checkout-link'
    link.symlink_to(root, target_is_directory=True)
    verify.verify_windows_desktop_update(
        root,
        relaunch_exe=link / 'apps' / 'desktop' / 'release' / 'win-unpacked' / 'Hermes.exe',
    )


def test_verify_reports_skew_when_checkout_has_no_packaged_app_and_target_is_external(tmp_path, monkeypatch):
    checkout = tmp_path / 'checkout'
    checkout.mkdir()
    monkeypatch.setattr(verify, 'checkout_root', lambda: checkout)
    monkeypatch.setattr(verify, '_desktop_packaged_executable', lambda _desktop: None)
    external = r'C:\Users\alice\AppData\Local\Programs\Hermes\Hermes.exe'
    with pytest.raises(RuntimeError, match='not replaced') as exc_info:
        verify.verify_windows_desktop_update(relaunch_exe=external)
    assert external in str(exc_info.value)

    # An in-checkout target whose binary is actually missing still reports missing executable.
    in_checkout = checkout / 'apps' / 'desktop' / 'release' / 'win-unpacked' / 'Hermes.exe'
    with pytest.raises(RuntimeError, match='executable is missing'):
        verify.verify_windows_desktop_update(relaunch_exe=in_checkout)


def test_cli_main_supports_no_args_and_optional_relaunch_exe(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        verify,
        'verify_windows_desktop_update',
        lambda project_root=None, *, relaunch_exe=None: calls.append((project_root, relaunch_exe)),
    )
    assert verify.main([]) == 0
    assert verify.main(['--relaunch-exe', r'C:\Program Files\Hermes\Hermes.exe']) == 0
    assert verify.main(['--install-root', str(tmp_path), '--relaunch-exe', r'C:\app\Hermes.exe']) == 0
    assert calls == [
        (None, None),
        (None, r'C:\Program Files\Hermes\Hermes.exe'),
        (tmp_path, r'C:\app\Hermes.exe'),
    ]
