"""Native metadata and artifact publication use the same verified bytes."""
import copy
import datetime
import hashlib
import http.client
import io
import ipaddress
import json
import os
import shlex
import shutil
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import hermes_yaml
import pytest

from scripts.bundles.release_artifacts import materialize, record, stamp_matches
from tests.scripts.test_release_r2 import r2_server as r2_server  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import
from tests.scripts.test_stable_release import https_origin as https_origin  # noqa: PLC0414 -- same self-alias, for the https_origin fixture
from tests.scripts.test_release_darwin import _inputs
from scripts.bundles import release_artifacts as artifacts
from scripts.releases import lanes as lane_set

ROOT = Path(__file__).resolve().parents[2]
SMOKE_RESULTS = {name: {'result': 'success'} for name in (
    'smoke-darwin-arm64', 'smoke-win32-arm64', 'smoke-win32-x64')}
RELEASE_EPOCH = 1_787_965_323
WINDOWS_VERSION = '2026.5761.123.0'


def test_windows_metadata_is_read_from_package_and_stale_stamp_is_rejected(tmp_path):
    tag, commit = 'v1.2.3', 'a' * 40
    root = tmp_path / 'release'
    root.mkdir()
    package = root / 'Product-1.2.3-win-x64.msix'
    manifest = '<Package xmlns="http://schemas.microsoft.com/appx/manifest/foundation/windows10"><Identity Name="Product" Publisher="CN=Test" Version="1.2.3.0" ProcessorArchitecture="x64"/><Applications><Application Id="App"/></Applications></Package>'

    def write_package(sha, receiver=None):
        with zipfile.ZipFile(package, 'w') as archive:
            archive.writestr('AppxManifest.xml', manifest)
            archive.writestr('app/resources/install-stamp.json', json.dumps({
                'tag': tag, 'commit': sha, 'baseVersion': tag[1:],
                'receiverProtocol': receiver,
            }))

    write_package(commit)
    # The native executable's version comes from the sidecar when present;
    # without it a Windows host probes the unpacked executable instead.
    (root / 'version-info-x64.json').write_text(json.dumps({'productVersion': '1.2.3.0'}), encoding='utf-8')
    out = root / 'metadata-windows-x64.json'
    original = package.read_bytes()
    record('windows', 'x64', root, tag, commit, out)
    metadata = json.loads(out.read_text(encoding='utf-8-sig'))
    assert metadata['identity'] == 'Product'
    assert metadata['version'] == '1.2.3.0'
    assert metadata['publisher'] == 'CN=Test'
    assert metadata['applicationId'] == 'App'
    assert metadata['executableVersion'] == '1.2.3.0'
    assert package.read_bytes() == original
    assert 'receiverProtocol' not in metadata
    write_package(commit, receiver=1)
    record('windows', 'x64', root, tag, commit, out)
    assert json.loads(out.read_text())['receiverProtocol'] == 1
    write_package('b' * 40)
    with pytest.raises(ValueError, match='provenance'):
        record('windows', 'x64', root, tag, commit, tmp_path / 'bad.json')
    with pytest.raises(ValueError, match='provenance'):
        stamp_matches({}, tag, commit)


def test_windows_executable_version_is_read_from_msix_not_clobbered_unpacked_dir(tmp_path):
    """Canary win32 jobs build --variant bundled then --variant store into the same release dir;
    the Store build overwrites win-unpacked/ with the Store quad, so record() must probe the
    executable extracted from the bundled MSIX itself."""
    tag, commit = 'canary.20261120T173138Z-v0.23.3', 'a' * 40
    root = tmp_path / 'release'
    root.mkdir()
    package = root / 'HermesBundled-0.23.3+canary.20261120T173138Z-win-x64.msix'
    manifest = (
        '<Package xmlns="http://schemas.microsoft.com/appx/manifest/foundation/windows10">'
        '<Identity Name="NousResearch.HermesBundledCanary" Publisher="CN=Test" '
        'Version="26.1120.17.3138" ProcessorArchitecture="x64"/>'
        '<Applications><Application Id="HermesBundledCanary" '
        'Executable="app\\Hermes Agent Canary.exe"/></Applications></Package>'
    )
    stamp = {
        'tag': tag, 'commit': commit, 'baseVersion': '0.23.3+canary.20261120T173138Z',
        'receiverProtocol': 1,
    }
    with zipfile.ZipFile(package, 'w') as archive:
        archive.writestr('AppxManifest.xml', manifest)
        archive.writestr('app/resources/install-stamp.json', json.dumps(stamp))
        archive.writestr('app/Hermes Agent Canary.exe', b'bundled-canary-exe-bytes')

    # Simulate the subsequent --variant store build overwriting win-unpacked/.
    unpacked = root / 'win-unpacked'
    unpacked.mkdir()
    (unpacked / 'Hermes Agent Canary.exe').write_bytes(b'store-overwrite-exe-bytes')

    probed_paths = []

    def probe(executable: Path) -> str:
        probed_paths.append(executable)
        assert not executable.is_relative_to(root), f'must not read mutable {executable}'
        assert executable.name == 'Hermes Agent Canary.exe'
        data = executable.read_bytes()
        return '26.1120.17.3138' if data == b'bundled-canary-exe-bytes' else '2026.7769.1898.0'

    out = root / 'metadata-windows-x64.json'
    record('windows', 'x64', root, tag, commit, out, executable_version_probe=probe)
    metadata = json.loads(out.read_text(encoding='utf-8-sig'))
    assert metadata['version'] == '26.1120.17.3138'
    assert metadata['executableVersion'] == '26.1120.17.3138'
    assert len(probed_paths) == 1
    assert not probed_paths[0].exists()  # temporary extracted executable is cleaned up

    # Missing declared executable in the MSIX must fail closed rather than reading win-unpacked/.
    with zipfile.ZipFile(package, 'w') as archive:
        archive.writestr('AppxManifest.xml', manifest)
        archive.writestr('app/resources/install-stamp.json', json.dumps(stamp))
    with pytest.raises(ValueError, match='Expected exactly one'):
        record('windows', 'x64', root, tag, commit, out, executable_version_probe=probe)


def test_windows_executable_is_found_under_its_percent_encoded_msix_part_name(tmp_path):
    """MakeAppx stores part names percent-encoded: the published rc.3-v0.22.0 x64 MSIX
    declares Executable="app\\Hermes Agent.exe" and holds it as app/Hermes%20Agent.exe."""
    tag, commit = 'v0.23.3', 'a' * 40
    root = tmp_path / 'release'
    root.mkdir()
    package = root / 'HermesBundled-0.23.3-win-x64.msix'
    manifest = (
        '<Package xmlns="http://schemas.microsoft.com/appx/manifest/foundation/windows10">'
        '<Identity Name="NousResearch.HermesBundled" Publisher="CN=Test" '
        'Version="2026.7769.1898.0" ProcessorArchitecture="x64"/>'
        '<Applications><Application Id="HermesBundled" '
        'Executable="app\\Hermes Agent.exe"/></Applications></Package>'
    )
    with zipfile.ZipFile(package, 'w') as archive:
        archive.writestr('AppxManifest.xml', manifest)
        archive.writestr('app/resources/install-stamp.json', json.dumps({
            'tag': tag, 'commit': commit, 'baseVersion': tag[1:],
        }))
        archive.writestr('app/Hermes%20Agent.exe', b'stable-exe-bytes')
    probed = []

    def probe(executable: Path) -> str:
        probed.append(executable.read_bytes())
        return '2026.7769.1898.0'

    out = root / 'metadata-windows-x64.json'
    record('windows', 'x64', root, tag, commit, out, executable_version_probe=probe)
    assert json.loads(out.read_text(encoding='utf-8-sig'))['executableVersion'] == '2026.7769.1898.0'
    assert probed == [b'stable-exe-bytes']


@pytest.fixture
def staged_candidate(tmp_path, r2_server, https_origin):
    from scripts.bundles.release_artifacts import assemble
    from scripts.releases import handoff

    tag, commit, base = 'v1.2.3', 'a' * 40, https_origin.base
    attempt = 'rc.2-v1.2.3'
    https_origin.store = r2_server.store
    legs, mac_bytes = _inputs('1.2.3')
    built = tmp_path / 'built'
    built.mkdir()
    for platform, arches in [('windows', ('x64', 'arm64')), ('macos', ('arm64',)), ('termux', ('aarch64',))]:
        for arch in arches:
            row = {
                # Exactly the keys record() writes: a row is metadata, not a stamp (no baseVersion).
                'platform': platform, 'arch': arch, 'tag': tag, 'commit': commit,
                'identity': 'Product',
            }
            if platform == 'windows':
                row.update(version=WINDOWS_VERSION, executableVersion=WINDOWS_VERSION,
                           publisher='CN=Test', applicationId='App')
                package = f'HermesBundled-1.2.3-win-{arch}.msix'
                handoff_name = f'win32-{arch}'
            elif platform == 'macos':
                package = f'HermesBundled-1.2.3-mac-{arch}.zip'
                row.update(version='1.2.3', teamId='ABCDEFGHIJ', filename=package)
                handoff_name = f'darwin-{arch}'
            else:
                package = 'deb/product.deb'
                row.update(version='1.2.3-1', filename=package)
                handoff_name = 'termux'
            file = built / package
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(mac_bytes.get(f'releases/tag/{tag}/{package}', b'package transport fixture'))
            metadata = built / f'metadata-{platform}-{arch}.json'
            metadata.write_text(json.dumps(row), encoding='utf-8')
            includes = [package, metadata.name]
            if platform == 'macos':
                dmg = package.removesuffix('.zip') + '.dmg'
                (built / dmg).write_bytes(b'macOS dmg transport fixture')
                includes.append(dmg)
                feed = f'{arch}-stable-mac.yml'
                (built / feed).write_text(legs[feed], encoding='utf-8')
                includes.append(feed)
            if platform == 'termux':
                for name in ('pool/package.deb', 'dists/hermes-stable/InRelease', 'dists/hermes-stable/Release'):
                    path = built / 'apt' / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(f'index transport fixture: {name}'.encode())
                includes.append('apt/**/*')
            handoff.stage(attempt, commit, handoff_name, built, includes)
    bundle = built / 'Product-win.msixbundle'
    with zipfile.ZipFile(bundle, 'w') as archive:
        archive.writestr('AppxMetadata/AppxBundleManifest.xml', f'<Bundle><Identity Name="Product" Publisher="CN=Test" Version="{WINDOWS_VERSION}"/><Packages><Package Type="application" Architecture="arm64"/><Package Type="application" Architecture="x64"/></Packages></Bundle>')
    (built / 'Store-Product-win.msixbundle').write_bytes(b'Store bundle transport fixture')
    handoff.stage(attempt, commit, 'windows-universal', built, ['*.msixbundle'])
    fetched = tmp_path / 'fetched'
    names = ['win32-x64', 'win32-arm64', 'darwin-arm64', 'termux', 'windows-universal']
    handoff.fetch(attempt, commit, names, fetched, ['metadata-*.json', '*.msixbundle'])
    r2_server.requests.clear()
    manifest = assemble(fetched, tag, commit, base, tmp_path / 'release-candidates.json',
                        smoke_results=SMOKE_RESULTS, release_epoch=RELEASE_EPOCH, archive=attempt,
                        lanes=lane_set.NAMES)
    assert manifest['archive'] == attempt and manifest['tag'] == tag
    assert {row['platform'] + '/' + row['arch'] for row in manifest['packages']} == {
        'windows/x64', 'windows/arm64', 'macos/arm64', 'termux/aarch64'}
    assert all(not file['path'].startswith(('handoff-', 'metadata-')) for file in manifest['files'])
    assert all(file['url'].startswith(f'{base}/releases/tag/{attempt}/') for file in manifest['files'])
    puts = [path for method, path, _ in r2_server.requests if method == 'PUT']
    assert puts == [f'/hermes-releases/releases/tag/{attempt}/release-candidates.json']
    assert all(key.startswith(f'releases/tag/{attempt}/') for key in r2_server.store)
    assert not any(key.startswith(f'releases/tag/{tag}/') for key in r2_server.store)
    return manifest, fetched, base


def test_bootstrap_reuses_published_candidate_and_rejects_substitution(staged_candidate, r2_server, monkeypatch):
    from scripts.releases import channel_releases
    candidate, _, base = staged_candidate
    request = {'releaseTag': candidate['tag'], 'commit': candidate['commit'], 'publicBase': base,
               'identity': {'token': 'a' * 16, 'appNamePascal': 'App'}}
    packages = []
    for row in candidate['packages']:
        if row['platform'] == 'termux':
            continue
        packages.append({**row, 'platform': 'darwin' if row['platform'] == 'macos' else 'win32',
                         'artifact': {'key': row['artifact']['url'].removeprefix(base + '/'),
                                      'sha256': row['artifact']['sha256']}})
    manifest = {'request': request, 'packages': packages}
    monkeypatch.setattr(channel_releases, 'product_identity', lambda tag: request['identity'])
    published = {'draft': False, 'prerelease': False, 'published_at': 'fixture-published'}
    monkeypatch.setattr(channel_releases.stable, 'output', lambda args: candidate['commit']
                        if '/commits/' in args[2] else json.dumps(published))
    r2_server.store['releases/stable/release-candidates.json'] = r2_server.store[f"releases/tag/{candidate['archive']}/release-candidates.json"]
    assert channel_releases.verify_bootstrap(request, manifest, base, 'fixture/repo')
    substituted = copy.deepcopy(manifest)
    substituted['packages'][0]['artifact']['sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='accepted'):
        channel_releases.verify_bootstrap(request, substituted, base, 'fixture/repo')
    published['draft'] = True
    with pytest.raises(ValueError, match='published'):
        channel_releases.verify_bootstrap(request, manifest, base, 'fixture/repo')


def test_assemble_rejects_missing_and_changed_receipts(tmp_path, staged_candidate):
    from scripts.bundles.release_artifacts import assemble

    manifest, fetched, base = staged_candidate
    tag, commit = manifest['tag'], manifest['commit']
    receipt = fetched / 'handoff-darwin-arm64.json'
    original = receipt.read_bytes()
    receipt.unlink()
    with pytest.raises(ValueError, match='handoff'):
        assemble(fetched, tag, commit, base, tmp_path / 'missing.json',
                 smoke_results=SMOKE_RESULTS, release_epoch=RELEASE_EPOCH, archive=manifest['archive'],
                 lanes=lane_set.NAMES)
    receipt.write_bytes(original)
    (fetched / 'metadata-windows-x64.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='digest'):
        assemble(fetched, tag, commit, base, tmp_path / 'changed.json',
                 smoke_results=SMOKE_RESULTS, release_epoch=RELEASE_EPOCH, archive=manifest['archive'],
                 lanes=lane_set.NAMES)


def test_publish_rejects_a_universal_bundle_whose_identity_differs_from_its_packages(
        tmp_path, r2_server, staged_candidate):
    """Candidate staging binds the bundle by digest only; publish opens it before anything goes live."""
    manifest, _, base = staged_candidate
    key = f"releases/tag/{manifest['archive']}/Product-win.msixbundle"
    forged = tmp_path / 'forged.msixbundle'
    with zipfile.ZipFile(forged, 'w') as archive:
        archive.writestr('AppxMetadata/AppxBundleManifest.xml', f'<Bundle><Identity Name="Other" Publisher="CN=Test" Version="{WINDOWS_VERSION}"/><Packages><Package Type="application" Architecture="arm64"/><Package Type="application" Architecture="x64"/></Packages></Bundle>')
    body = forged.read_bytes()
    r2_server.store[key] = (body, *r2_server.store[key][1:])
    tampered = copy.deepcopy(manifest)
    digest = hashlib.sha256(body).hexdigest()
    for item in tampered['files']:
        if item['path'] == 'Product-win.msixbundle':
            item['sha256'], item['size'] = digest, len(body)
    for row in tampered['packages']:
        if row['platform'] == 'windows':
            row['artifact']['sha256'] = digest
    r2_server.requests.clear()
    with pytest.raises(ValueError, match='Universal bundle identity'):
        artifacts.publish(tampered, tmp_path / 'publish', base)
    assert not [path for method, path, _ in r2_server.requests if method == 'PUT']


def test_candidate_publication_and_store_selection(tmp_path, monkeypatch, r2_server, staged_candidate):
    manifest, _, base = staged_candidate
    tag, commit = manifest['tag'], manifest['commit']
    raw = r2_server.store[f"releases/tag/{manifest['archive']}/release-candidates.json"][0]
    args = ['--tag', tag, '--archive', manifest['archive'], '--commit', commit, '--public-base', base]
    monkeypatch.setenv('CANDIDATE_MANIFEST_SHA256', hashlib.sha256(raw).hexdigest())
    artifacts.main(['materialize', *args, '--root', str(tmp_path / 'store'), '--store-only'])
    assert [p.name for p in (tmp_path / 'store').iterdir()] == ['Store-Product-win.msixbundle']
    assert (tmp_path / 'store/Store-Product-win.msixbundle').read_bytes() == b'Store bundle transport fixture'
    monkeypatch.setenv('CANDIDATE_MANIFEST_SHA256', 'f' * 64)
    with pytest.raises(ValueError, match='digest mismatch'):
        artifacts.main(['materialize', *args, '--root', str(tmp_path / 'wrong')])
    assert not (tmp_path / 'wrong').exists()
    missing = copy.deepcopy(manifest)
    missing['files'] = [f for f in missing['files'] if not f['path'].startswith('Store-')]
    with pytest.raises(ValueError, match='one Store candidate'):
        materialize(missing, tmp_path / 'missing-store', public_base=base, store_only=True)
    changed = copy.deepcopy(manifest)
    next(f for f in changed['files'] if f['path'].endswith('.zip'))['sha256'] = 'b' * 64
    with pytest.raises(ValueError, match='receipts differ'):
        materialize(changed, tmp_path / 'bad', public_base=base)

    r2_server.requests.clear()
    artifacts.publish(manifest, tmp_path / 'publish', base)
    assert [path for method, path, _ in r2_server.requests if method == 'PUT'] == [
        '/hermes-releases/releases/termux/stable/pool/package.deb']
    r2_server.requests.clear()
    artifacts.promote(manifest, tmp_path / 'promote', base)
    puts = [path for method, path, _ in r2_server.requests if method == 'PUT']
    assert puts == ['/hermes-releases/' + name for name in (
        'releases/darwin/stable/stable-mac.yml', 'releases/darwin/stable/HermesBundled-mac-arm64.dmg',
        'releases/win32/stable/stable.appinstaller',
        'releases/termux/stable/dists/hermes-stable/Release', 'releases/termux/stable/dists/hermes-stable/InRelease',
        'releases/stable/index.html')]
    # Promotion materializes only feed legs and indexes; packages stay receipt-bound on R2.
    for item in manifest['files']:
        local = tmp_path / 'promote' / item['path']
        if item['path'].endswith(artifacts.PACKAGE_SUFFIXES):
            assert not local.exists(), item['path']
        else:
            assert local.read_bytes() == r2_server.store[f"releases/tag/{manifest['archive']}/{item['path']}"][0]
    descriptor = ET.fromstring(r2_server.store['releases/win32/stable/stable.appinstaller'][0])
    assert descriptor.attrib == {
        'Uri': base + '/releases/win32/stable/stable.appinstaller',
        'Version': WINDOWS_VERSION,
    }
    assert descriptor.find('{*}MainBundle').attrib == {
        'Name': 'Product', 'Publisher': 'CN=Test', 'Version': WINDOWS_VERSION,
        'Uri': base + f"/releases/tag/{manifest['archive']}/Product-win.msixbundle"}
    pointer = 'releases/win32/stable/stable.appinstaller'
    original = r2_server.store[pointer]
    r2_server.corrupt_put = pointer
    r2_server.requests.clear()
    with pytest.raises(ValueError, match='Channel read-back differs'):
        artifacts.promote(manifest, tmp_path / 'bad-readback', base)
    assert [path for method, path, _ in r2_server.requests if method == 'PUT'] == ['/hermes-releases/' + pointer]
    r2_server.corrupt_put = None
    r2_server.store[pointer] = original
    before = dict(r2_server.store)
    # Packages are receipt-bound and never re-downloaded here; a corrupt file that
    # promotion does materialize (a feed leg) is still refused before any write.
    r2_server.store[f"releases/tag/{manifest['archive']}/arm64-stable-mac.yml"] = (b'corrupt', '"e"')
    r2_server.requests.clear()
    with pytest.raises(ValueError, match='digest mismatch'):
        artifacts.promote(manifest, tmp_path / 'broken', base)
    assert not any(method == 'PUT' for method, _, _ in r2_server.requests)
    assert all(value == r2_server.store[key] for key, value in before.items() if not key.startswith('releases/tag/'))


def test_promote_writes_the_stable_mac_feed_from_the_attempt_archive(tmp_path, monkeypatch, r2_server, https_origin, staged_candidate):
    import urllib.request

    manifest, _, base = staged_candidate
    # urlopen caches one global opener; use the fixture's per-test context so
    # this test is order-independent against the per-test self-signed CA.
    monkeypatch.setattr(urllib.request, 'urlopen', https_origin.opener)
    artifacts.promote(manifest, tmp_path / 'promote', base)
    feed = hermes_yaml.safe_load(r2_server.store['releases/darwin/stable/stable-mac.yml'][0].decode())
    # The feed version is the plain package version, never the attempt ref.
    assert feed['version'] == '1.2.3'
    assert feed['version'] != manifest['archive']
    urls = [entry['url'] for entry in feed['files']]
    assert urls and all(url.startswith(f"/releases/tag/{manifest['archive']}/") for url in urls)
    assert f"/releases/tag/{manifest['archive']}/HermesBundled-1.2.3-mac-arm64.zip" in urls
    assert not any('-mac-x64' in url for url in urls)

    # A release that did not opt into Termux promotes the Mac feed and leaves
    # the APT channel untouched.
    default = copy.deepcopy(manifest)
    default['packages'] = [row for row in default['packages'] if row['platform'] != 'termux']
    default['files'] = [f for f in default['files'] if not f['path'].startswith(('apt/', 'deb/'))]
    del r2_server.store['releases/darwin/stable/stable-mac.yml']
    r2_server.requests.clear()
    artifacts.promote(default, tmp_path / 'promote-default', base)
    puts = [path for method, path, _ in r2_server.requests if method == 'PUT']
    assert puts == ['/hermes-releases/releases/darwin/stable/stable-mac.yml',
                    '/hermes-releases/releases/win32/stable/stable.appinstaller']
    feed = hermes_yaml.safe_load(r2_server.store['releases/darwin/stable/stable-mac.yml'][0].decode())
    assert [entry['url'].rsplit('/', 1)[1] for entry in feed['files']] == ['HermesBundled-1.2.3-mac-arm64.zip']


def test_embedded_descriptor_is_the_stable_feed_promotion_publishes(tmp_path, monkeypatch, r2_server, https_origin,
                                                                    staged_candidate):
    """A sideload MSIX embeds (uap13:AutoUpdate) the descriptor its stable promotion publishes."""
    import urllib.request

    manifest, _, base = staged_candidate
    monkeypatch.setattr(urllib.request, 'urlopen', https_origin.opener)
    artifacts.promote(manifest, tmp_path / 'promote', base)
    windows = next(row for row in manifest['packages'] if row['platform'] == 'windows')
    bundle = next(item['path'] for item in manifest['files'] if item['url'] == windows['artifact']['url'])
    embedded = tmp_path / 'Update.appinstaller'
    artifacts.write_embedded_appinstaller(embedded, tag=manifest['tag'], archive=manifest['archive'], bundle=bundle,
                                          identity=windows['identity'], publisher=windows['publisher'],
                                          version=windows['version'], public_base=base + '/')
    assert embedded.read_bytes() == r2_server.store['releases/win32/stable/stable.appinstaller'][0]


def test_promote_refuses_when_the_macos_feed_is_missing(tmp_path, monkeypatch, r2_server, https_origin, staged_candidate):
    import urllib.request

    manifest, _, base = staged_candidate
    monkeypatch.setattr(urllib.request, 'urlopen', https_origin.opener)
    broken = copy.deepcopy(manifest)
    broken['files'] = [f for f in broken['files'] if f['path'] != 'arm64-stable-mac.yml']
    r2_server.requests.clear()
    with pytest.raises(ValueError, match='one ARM64 macOS feed'):
        artifacts.promote(broken, tmp_path / 'broken-arch', base)
    # The refusal happens before any channel pointer moves.
    assert not [path for method, path, _ in r2_server.requests
                if method == 'PUT' and '/releases/win32/stable/' in path]



def _controller_promote(monkeypatch, https_origin, manifest, base, root, *, pinned=None):
    """Promote the way publish_release does: admit the candidate through accepted_stable against
    a separately pinned digest (the release receipt's), then promote_stable_feeds. Never the CLI."""
    import urllib.request

    from scripts.releases import channel_releases, r2
    from scripts.releases.channels import ChannelPublisher, R2ChannelStore

    monkeypatch.setattr(urllib.request, 'urlopen', https_origin.opener)
    key = f"releases/tag/{manifest['archive']}/release-candidates.json"
    pinned = pinned or hashlib.sha256(https_origin.store[key][0]).hexdigest()
    publisher = ChannelPublisher(R2ChannelStore(*r2.credentials()), 'fixture/release', base,
                                 authorize=lambda _action, _record: None)
    env = {'CANDIDATE_MANIFEST_SHA256': pinned, 'CANDIDATE_MANIFEST_URL': f'{base}/{key}'}
    candidate = channel_releases.accepted_stable(publisher, env, manifest['archive'], manifest['commit'],
                                                 manifest['releaseEpoch'], lanes=lane_set.DEFAULT)
    channel_releases.promote_stable_feeds(candidate, root, base)


@pytest.mark.parametrize('tag_key', ['tag', 'archive'])
def test_standalone_promote_refuses_a_stable_candidate_the_controller_promotes(
        tmp_path, monkeypatch, r2_server, https_origin, staged_candidate, tag_key):
    """Stable promotion runs only through the serialized controller: the CLI refuses both the
    payload tag and the attempt ref before it reads anything, and the controller still promotes."""
    import urllib.request

    manifest, _, base = staged_candidate
    monkeypatch.setattr(urllib.request, 'urlopen', https_origin.opener)
    reads = []
    r2_server.requests.clear()
    with monkeypatch.context() as patch, pytest.raises(SystemExit) as refused:
        patch.setattr(artifacts, 'read_admitted_candidate', lambda *args, **kwargs: reads.append(args) or manifest)
        artifacts.main(['promote', '--root', str(tmp_path / 'cli'), '--tag', manifest[tag_key],
                        '--archive', manifest['archive'], '--commit', manifest['commit'], '--public-base', base])
    assert refused.value.code == 2
    assert not reads
    assert not [path for method, path, _ in r2_server.requests if method == 'PUT']

    _controller_promote(monkeypatch, https_origin, manifest, base, tmp_path / 'controller')
    for key in ('releases/win32/stable/stable.appinstaller', 'releases/darwin/stable/stable-mac.yml',
                'releases/darwin/stable/HermesBundled-mac-arm64.dmg', 'releases/stable/index.html'):
        assert key in r2_server.store, key


def test_standalone_promote_still_promotes_a_canary_candidate(tmp_path, monkeypatch):
    tag, archive, commit = 'canary.20261120T064609Z-v1.2.3', 'canary.20261120T064609Z-v1.2.3', 'a' * 40
    candidate = {'tag': tag, 'archive': archive}
    promoted = []
    monkeypatch.setattr(artifacts, 'read_admitted_candidate', lambda *args, **kwargs: candidate)
    monkeypatch.setattr(artifacts, 'promote', lambda manifest, root, base: promoted.append(manifest['tag']))
    artifacts.main(['promote', '--root', str(tmp_path), '--tag', tag, '--archive', archive,
                    '--commit', commit, '--public-base', 'https://example.invalid'])
    assert promoted == [tag]

@pytest.fixture
def candidate_workflow_step(tmp_path, r2_server, staged_candidate):
    """Run real workflow shell/CLIs; replace only service endpoints and tool setup."""
    manifest, fetched, base = staged_candidate
    jobs = hermes_yaml.safe_load((ROOT / '.github/workflows/desktop-bundled-release.yml').read_text(encoding='utf-8-sig'))['jobs']
    stable_jobs = hermes_yaml.safe_load(
        (ROOT / '.github/workflows/stable-release.yml').read_text(encoding='utf-8-sig'))['jobs']
    render = next(step for step in stable_jobs['complete']['steps']
                  if step.get('name', '').startswith('Render the admitted'))
    # The controller promotes in process (channel_releases.promote_stable_feeds); only the renderer
    # step runs through the workflow shell.
    jobs['controller-promote'] = {'env': jobs['stable-publish']['env'], 'steps': [render]}
    shutil.copytree(fetched, tmp_path / 'candidates')
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    driver = bin_dir / 'python-driver.py'
    driver.write_text(
        'import runpy,sys\n'
        f'sys.path.insert(0, {str(ROOT)!r})\n'
        'from scripts.releases import r2\n'
        f'r2.s3_endpoint=lambda _: "http://127.0.0.1:{r2_server.server_port}"\n'
        'args=sys.argv[1:]\n'
        'if args[:2] == ["-m", "scripts.ci.python_packages"]:\n'
        '    import ruamel.yaml  # already provided by the test environment\n'
        '    args=args[args.index("--")+1:]\n'
        'sys.argv=args[1:] if args[0] == "-m" else args\n'
        'if args[0] == "-m":\n'
        '    runpy.run_module(args[1],run_name="__main__")\n'
        'else:\n'
        f'    runpy.run_path(str({str(ROOT)!r}+"/"+args[0]),run_name="__main__")\n',
        encoding='utf-8')
    body_file = tmp_path / 'release-body'
    body_file.write_text('<!-- HERMES_BUILDS_TABLE -->', encoding='utf-8')
    gh = bin_dir / 'gh'
    gh.write_text(
        f'#!{sys.executable}\nimport json,sys\nfrom pathlib import Path\n'
        f'body=Path({str(body_file)!r})\n'
        'if sys.argv[1:3] == ["release", "view"]:\n'
        '    print(json.dumps({"body":body.read_text(encoding="utf-8-sig")}))\n'
        'else:\n'
        '    assert sys.argv[1:3] == ["release", "edit"], sys.argv\n'
        '    body.write_text(sys.stdin.read(), encoding="utf-8")\n', encoding='utf-8')
    gh.chmod(0o755)
    for name in ('python', 'python3'):
        command = bin_dir / name
        command.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(driver))} "$@"\n', encoding='utf-8')
        command.chmod(0o755)
    digest = artifacts.sha256_file(tmp_path / 'release-candidates.json')

    def run(job_name, step, needs, *, pinned=digest, ambient_needs=None):
        expressions = {
            '${{ inputs.tag }}': manifest['tag'], '${{ inputs.claim-tag }}': manifest['archive'],
            '${{ inputs.manifest-sha256 }}': pinned,
            '${{ needs.validate.outputs.sha }}': manifest['commit'], '${{ github.token }}': 'inert',
            '${{ needs.validate.outputs.release-epoch }}': str(manifest['releaseEpoch']),
            '${{ needs.admit.outputs.tag }}': manifest['tag'],
            '${{ needs.admit.outputs.claim-tag }}': manifest['archive'],
            '${{ needs.admit.outputs.commit }}': manifest['commit'],
            "${{ fromJSON(needs.admit.outputs.lanes)['desktop-channel'] }}": 'true',
            '${{ needs.validate.outputs.archive-tag }}': manifest['archive'],
            '${{ needs.candidates.outputs.manifest-sha256 }}': pinned,
            '${{ needs.candidate-manifest.outputs.manifest-sha256 }}': pinned,
            '${{ vars.CLOUDFLARE_R2_PUBLIC_URL }}': base, '${{ toJSON(needs) }}': json.dumps(needs),
        }
        for key in ('CLOUDFLARE_R2_ACCOUNT_ID', 'CLOUDFLARE_R2_ACCESS_KEY_ID', 'CLOUDFLARE_R2_SECRET_ACCESS_KEY', 'CLOUDFLARE_R2_BUCKET'):
            expressions['${{ ' + ('vars.' if key.endswith('_BUCKET') else 'secrets.') + key + ' }}'] = os.environ[key]
        env = {**os.environ, 'GITHUB_SHA': manifest['commit'], 'GITHUB_REPOSITORY': 'fixture/release',
               'RELEASE_CLAIM_TAG': manifest['archive'],
               'PATH': str(bin_dir) + os.pathsep + os.environ['PATH'], 'GITHUB_OUTPUT': str(tmp_path / 'outputs')}
        env.pop('RELEASE_NEEDS', None)
        if ambient_needs is not None:
            env['RELEASE_NEEDS'] = json.dumps(ambient_needs)
        for key, value in {**jobs[job_name].get('env', {}), **step.get('env', {})}.items():
            env[key] = expressions.get(value, value)
            assert '${{' not in env[key], (key, value)
        return subprocess.run(['bash', '-e', '-o', 'pipefail', '-c', step['run']], cwd=tmp_path,
                              env=env, capture_output=True, text=True, encoding='utf-8', timeout=60, check=False)

    return jobs, run, body_file


@pytest.mark.parametrize('ambient_needs', [None, {job: {'result': 'skipped'} for job in SMOKE_RESULTS}])
@pytest.mark.platforms('posix')
def test_candidate_smoke_survives_real_promotion_and_renderer(tmp_path, monkeypatch, r2_server, staged_candidate,
                                                           candidate_workflow_step, ambient_needs, https_origin):
    manifest, _, base = staged_candidate
    jobs, run, body_file = candidate_workflow_step
    stored = json.loads(r2_server.store[f"releases/tag/{manifest['archive']}/release-candidates.json"][0])
    assert stored['smoke_results'] == SMOKE_RESULTS
    # An unrelated orphan object must not acquire the candidate's Passed label.
    orphan = f"releases/tag/{manifest['archive']}/HermesBundled-1.2.3-linux-x64.AppImage"
    r2_server.store[orphan] = (b'orphan transport fixture', '"e"')
    _controller_promote(monkeypatch, https_origin, manifest, base, tmp_path / 'verified')
    for step in jobs['controller-promote']['steps']:
        if 'run' in step:
            result = run('controller-promote', step, {'validate': {'result': 'success'}},
                         ambient_needs=ambient_needs)
            assert result.returncode == 0, result.stdout + result.stderr
    assert 'releases/win32/stable/stable.appinstaller' in r2_server.store
    page = r2_server.store['releases/stable/index.html'][0].decode()
    for output in (page, body_file.read_text(encoding='utf-8-sig')):
        assert output.count('Passed') == len(SMOKE_RESULTS)
        assert 'Not run' not in output and 'Build incomplete' not in output
        assert orphan not in output
        assert base + f"/releases/tag/{manifest['archive']}/HermesBundled-1.2.3-win-x64.msix" in output
    with https_origin.opener(base + '/releases/stable/index.html', timeout=5) as response:
        assert response.read().decode() == page


@pytest.mark.platforms('posix')
def test_candidate_smoke_admission_fails_before_publication(tmp_path, monkeypatch, r2_server, https_origin,
                                                            staged_candidate, candidate_workflow_step):
    manifest, _, base = staged_candidate
    jobs, run, body_file = candidate_workflow_step
    key = f"releases/tag/{manifest['archive']}/release-candidates.json"
    raw = r2_server.store[key][0]
    # The controller reads the archive through its pinned-digest channel reader, so a tampered
    # manifest fails there as a SHA256 mismatch; the renderer's own read calls it a digest mismatch.
    for fault, message, controller_message in [
            ('legacy', 'Candidate manifest', 'Candidate manifest'),
            ('missing', 'Candidate smoke results', 'Candidate smoke results'),
            ('failed', 'smoke-win32-x64=failure', 'smoke-win32-x64=failure'),
            ('identity', 'release identity', 'release identity'),
            ('tampered', 'digest mismatch', 'SHA256 mismatch')]:
        invalid = copy.deepcopy(manifest)
        if fault == 'legacy':
            invalid['schema'] = 1
            invalid.pop('smoke_results', None)
        elif fault == 'missing':
            invalid.pop('smoke_results', None)
        elif fault == 'failed':
            invalid['smoke_results'] = {**SMOKE_RESULTS, 'smoke-win32-x64': {'result': 'failure'}}
        else:
            invalid['commit'] = 'b' * 40
        data = json.dumps(invalid).encode()
        r2_server.store[key] = (data, '"fault"')
        digest = hashlib.sha256(raw if fault == 'tampered' else data).hexdigest()
        before = dict(r2_server.store), body_file.read_bytes()
        # Exercise the controller's admission and the renderer step independently.
        r2_server.requests.clear()
        with pytest.raises(ValueError, match=controller_message):
            _controller_promote(monkeypatch, https_origin, manifest, base, tmp_path / f'promote-{fault}',
                                pinned=digest)
        assert not any(method == 'PUT' for method, _, _ in r2_server.requests)
        assert (dict(r2_server.store), body_file.read_bytes()) == before
        for step in jobs['controller-promote']['steps']:
            if 'run' not in step:
                continue
            r2_server.requests.clear()
            result = run('controller-promote', step, {}, pinned=digest)
            assert result.returncode != 0, (fault, step, result.stdout, result.stderr)
            assert message in result.stderr, result.stdout + result.stderr
            assert not any(method == 'PUT' for method, _, _ in r2_server.requests)
            assert (dict(r2_server.store), body_file.read_bytes()) == before
    r2_server.store[key] = (raw, '"original"')


def _single_file_manifest(
    public_base: str,
    payload: bytes,
    *,
    filename: str = 'HermesBundled-1.2.3-win-x64.msixbundle',
    include_size: bool = True,
) -> dict:
    tag, archive, commit = 'v1.2.3', 'rc.2-v1.2.3', 'a' * 40
    item: dict = {
        'path': filename,
        'sha256': hashlib.sha256(payload).hexdigest(),
        'url': f'{public_base.rstrip("/")}/releases/tag/{archive}/{filename}',
    }
    if include_size:
        item['size'] = len(payload)
    return {
        'schema': 2,
        'tag': tag,
        'archive': archive,
        'commit': commit,
        'releaseEpoch': RELEASE_EPOCH,
        'packages': [],
        'files': [item],
        'smoke_results': {name: {'result': 'skipped'} for name in SMOKE_RESULTS},
    }


class _FakeResponse:
    def __init__(self, url: str, chunks: list[bytes | Exception], headers: dict[str, str] | None = None):
        self._url = url
        self._chunks = list(chunks)
        self.headers = dict(headers) if headers is not None else {}
        self.reads = 0
        self.closed = False

    def geturl(self) -> str:
        return self._url

    def read(self, size: int = -1) -> bytes:
        self.reads += 1
        if size == -1:
            collected = bytearray()
            while self._chunks:
                item = self._chunks.pop(0)
                if isinstance(item, Exception):
                    raise item
                collected.extend(item)
            return bytes(collected)
        if not self._chunks:
            return b''
        item = self._chunks.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self) -> None:
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def _run_truncating_tls_server(tmp_path: Path, payload: bytes, truncate_attempts: int):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'localhost')])
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC))
        .not_valid_after(datetime.datetime(2099, 1, 1, tzinfo=datetime.UTC))
        .add_extension(
            x509.SubjectAlternativeName([
                x509.DNSName('localhost'),
                x509.IPAddress(ipaddress.ip_address('127.0.0.1')),
            ]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    cert_file, key_file = tmp_path / 'tls-cert.pem', tmp_path / 'tls-key.pem'
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            if len(requests) <= truncate_attempts:
                self.wfile.write(payload[: len(payload) // 2])
                self.wfile.flush()
                self.close_connection = True
                return
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(cert_file, key_file)
    server.socket = server_ctx.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, cert_file, requests


def test_materialize_retries_real_tls_premature_eof_and_verifies_payload(tmp_path, monkeypatch):
    payload = b'release-bundle-payload-' * 256
    server, thread, cert_file, requests = _run_truncating_tls_server(tmp_path, payload, truncate_attempts=2)
    try:
        base = f'https://127.0.0.1:{server.server_port}'
        manifest = _single_file_manifest(base, payload)
        sleeps: list[float] = []
        monkeypatch.setenv('SSL_CERT_FILE', str(cert_file))
        monkeypatch.setattr(urllib.request, '_opener', None)
        monkeypatch.setattr(time, 'sleep', sleeps.append)

        out = tmp_path / 'out'
        materialize(manifest, out, public_base=base)

        target = out / manifest['files'][0]['path']
        assert target.read_bytes() == payload
        assert [p.name for p in out.iterdir()] == [target.name]
        assert len(requests) == 3
        assert sleeps == [1.0, 2.0]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_materialize_retries_chunked_truncated_stream_without_content_length(tmp_path, monkeypatch):
    base = 'https://assets.example'
    payload = b'chunked-bundle-bytes-' * 64
    manifest = _single_file_manifest(base, payload)
    url = manifest['files'][0]['url']
    calls: list[float | None] = []
    sleeps: list[float] = []

    def fake_urlopen(req, timeout=None):
        calls.append(timeout)
        if len(calls) < 3:
            return _FakeResponse(url, [payload[: len(payload) // 2]], headers={})
        return _FakeResponse(url, [payload[:300], payload[300:]], headers={})

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    out = tmp_path / 'out'
    materialize(manifest, out, public_base=base)

    target = out / manifest['files'][0]['path']
    assert target.read_bytes() == payload
    assert [p.name for p in out.iterdir()] == [target.name]
    assert len(calls) == 3
    assert all(timeout is not None and timeout <= 60 for timeout in calls)
    assert sleeps == [1.0, 2.0]


@pytest.mark.parametrize('failure_kind', ['timeout', 'incomplete_read', 'url_error', 'http_524'])
def test_materialize_retries_transient_transport_errors(tmp_path, monkeypatch, failure_kind):
    base = 'https://assets.example'
    payload = b'transient-retry-payload-' * 32
    manifest = _single_file_manifest(base, payload)
    url = manifest['files'][0]['url']
    calls: list[float | None] = []
    sleeps: list[float] = []
    closed_errors: list[urllib.error.HTTPError] = []

    def fake_urlopen(req, timeout=None):
        calls.append(timeout)
        if len(calls) < 3:
            if failure_kind == 'timeout':
                return _FakeResponse(url, [payload[:64], TimeoutError('read timed out')],
                                     headers={'Content-Length': str(len(payload))})
            if failure_kind == 'incomplete_read':
                return _FakeResponse(url, [payload[:64], http.client.IncompleteRead(payload[:64], len(payload) - 64)],
                                     headers={'Content-Length': str(len(payload))})
            if failure_kind == 'url_error':
                raise urllib.error.URLError('connection reset')
            err = urllib.error.HTTPError(url, 524, 'A Timeout Occurred', hdrs=None, fp=io.BytesIO(b'edge timeout'))
            closed_errors.append(err)
            raise err
        return _FakeResponse(url, [payload], headers={'Content-Length': str(len(payload))})

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    out = tmp_path / 'out'
    materialize(manifest, out, public_base=base)

    target = out / manifest['files'][0]['path']
    assert target.read_bytes() == payload
    assert [p.name for p in out.iterdir()] == [target.name]
    assert len(calls) == 3
    assert all(timeout is not None and timeout <= 60 for timeout in calls)
    assert sleeps == [1.0, 2.0]
    assert all(err.fp is None or err.fp.closed for err in closed_errors)


def test_materialize_fails_loudly_on_persistent_digest_mismatch_without_corrupt_file(tmp_path, monkeypatch):
    base = 'https://assets.example'
    expected = b'expected-release-bytes' * 16
    wrong = b'tampered-release-bytes' * 16
    assert len(wrong) == len(expected)
    manifest = _single_file_manifest(base, expected)
    url = manifest['files'][0]['url']
    calls = []
    sleeps: list[float] = []

    def fake_urlopen(req, timeout=None):
        calls.append(timeout)
        return _FakeResponse(url, [wrong], headers={'Content-Length': str(len(wrong))})

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='Artifact digest mismatch') as exc_info:
        materialize(manifest, out, public_base=base)

    message = str(exc_info.value)
    assert f'{len(wrong)}/{len(expected)} bytes' in message
    assert hashlib.sha256(wrong).hexdigest() in message
    assert hashlib.sha256(expected).hexdigest() in message
    assert len(calls) == 2
    assert sleeps == [1.0]
    assert not (out / manifest['files'][0]['path']).exists()
    assert list(out.iterdir()) == []


def test_materialize_aborts_oversized_stream_and_cleans_up(tmp_path, monkeypatch):
    base = 'https://assets.example'
    expected = b'small-payload'
    manifest = _single_file_manifest(base, expected)
    url = manifest['files'][0]['url']
    responses: list[_FakeResponse] = []
    sleeps: list[float] = []

    def chunked_oversize(req, timeout=None):
        resp = _FakeResponse(url, [b'a' * 10, b'b' * 10, b'c' * 10, b'd' * 10], headers={})
        responses.append(resp)
        return resp

    monkeypatch.setattr(urllib.request, 'urlopen', chunked_oversize)
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    out = tmp_path / 'chunked-over'
    with pytest.raises(ValueError, match='Artifact digest mismatch') as exc_info:
        materialize(manifest, out, public_base=base)
    assert str(len(expected)) in str(exc_info.value)
    assert all(resp.reads == 2 for resp in responses)
    assert list(out.iterdir()) == []

    header_responses: list[_FakeResponse] = []
    sleeps.clear()

    def header_oversize(req, timeout=None):
        resp = _FakeResponse(url, [b'x' * 100], headers={'Content-Length': '100'})
        header_responses.append(resp)
        return resp

    monkeypatch.setattr(urllib.request, 'urlopen', header_oversize)
    out2 = tmp_path / 'header-over'
    with pytest.raises(ValueError, match='Artifact digest mismatch'):
        materialize(manifest, out2, public_base=base)
    assert len(header_responses) == 2
    assert all(resp.reads == 0 for resp in header_responses)
    assert list(out2.iterdir()) == []


def test_materialize_fails_fast_on_non_https_404_tls_and_disk_error(tmp_path, monkeypatch):
    base = 'https://assets.example'
    payload = b'fail-fast-payload'
    manifest = _single_file_manifest(base, payload)
    url = manifest['files'][0]['url']
    sleeps: list[float] = []
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    calls = 0

    def redirect_http(req, timeout=None):
        nonlocal calls
        calls += 1
        return _FakeResponse('http://downgraded.example/file', [payload], headers={'Content-Length': str(len(payload))})

    monkeypatch.setattr(urllib.request, 'urlopen', redirect_http)
    out_http = tmp_path / 'http-redirect'
    with pytest.raises(ValueError, match='redirected outside HTTPS'):
        materialize(manifest, out_http, public_base=base)
    assert calls == 1 and sleeps == []
    assert not (out_http / manifest['files'][0]['path']).exists()
    assert list(out_http.iterdir()) == []

    calls = 0

    def not_found(req, timeout=None):
        nonlocal calls
        calls += 1
        raise urllib.error.HTTPError(url, 404, 'Not Found', hdrs=None, fp=io.BytesIO())

    monkeypatch.setattr(urllib.request, 'urlopen', not_found)
    with pytest.raises(urllib.error.HTTPError) as http_err:
        materialize(manifest, tmp_path / 'not-found', public_base=base)
    assert http_err.value.code == 404 and calls == 1 and sleeps == []

    calls = 0

    def bad_tls(req, timeout=None):
        nonlocal calls
        calls += 1
        raise urllib.error.URLError(ssl.SSLCertVerificationError('certificate verify failed'))

    monkeypatch.setattr(urllib.request, 'urlopen', bad_tls)
    with pytest.raises(urllib.error.URLError):
        materialize(manifest, tmp_path / 'bad-tls', public_base=base)
    assert calls == 1 and sleeps == []

    calls = 0

    def good_response(req, timeout=None):
        nonlocal calls
        calls += 1
        return _FakeResponse(url, [payload], headers={'Content-Length': str(len(payload))})

    monkeypatch.setattr(urllib.request, 'urlopen', good_response)
    out_disk = tmp_path / 'disk-error'
    (out_disk / manifest['files'][0]['path']).mkdir(parents=True)
    with pytest.raises(OSError):
        materialize(manifest, out_disk, public_base=base)
    assert calls == 1 and sleeps == []
    assert [p.name for p in out_disk.iterdir()] == [manifest['files'][0]['path']]


def test_materialize_tracks_transport_and_complete_mismatch_budgets_together(tmp_path, monkeypatch):
    base = 'https://assets.example'
    expected = b'mixed-budget-payload-bytes'
    wrong = b'WRONG-budget-payload-bytes'
    manifest = _single_file_manifest(base, expected)
    url = manifest['files'][0]['url']
    sleeps: list[float] = []
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    sequence = [
        _FakeResponse(url, [expected[:8], TimeoutError('stalled')], headers={'Content-Length': str(len(expected))}),
        _FakeResponse(url, [wrong], headers={'Content-Length': str(len(wrong))}),
        _FakeResponse(url, [expected[:10]], headers={'Content-Length': str(len(expected))}),
        _FakeResponse(url, [expected], headers={'Content-Length': str(len(expected))}),
    ]
    calls = 0

    def mixed_recover(req, timeout=None):
        nonlocal calls
        resp = sequence[calls]
        calls += 1
        return resp

    monkeypatch.setattr(urllib.request, 'urlopen', mixed_recover)
    out_ok = tmp_path / 'mixed-ok'
    materialize(manifest, out_ok, public_base=base)
    assert (out_ok / manifest['files'][0]['path']).read_bytes() == expected
    assert calls == 4 and sleeps == [1.0, 2.0, 4.0]

    sleeps.clear()
    calls = 0
    sequence_fail = [
        _FakeResponse(url, [expected[:8], TimeoutError('stalled')], headers={'Content-Length': str(len(expected))}),
        _FakeResponse(url, [wrong], headers={'Content-Length': str(len(wrong))}),
        _FakeResponse(url, [wrong], headers={'Content-Length': str(len(wrong))}),
        _FakeResponse(url, [expected], headers={'Content-Length': str(len(expected))}),
    ]

    def mixed_fail(req, timeout=None):
        nonlocal calls
        resp = sequence_fail[calls]
        calls += 1
        return resp

    monkeypatch.setattr(urllib.request, 'urlopen', mixed_fail)
    out_fail = tmp_path / 'mixed-fail'
    with pytest.raises(ValueError, match='Artifact digest mismatch'):
        materialize(manifest, out_fail, public_base=base)
    assert calls == 3 and sleeps == [1.0, 2.0]
    assert list(out_fail.iterdir()) == []


def test_public_readback_helpers_retry_transient_errors_and_fail_fast_on_mismatch(tmp_path, monkeypatch):
    from scripts.releases import r2

    base = 'https://assets.example'
    key = 'releases/win32/stable/stable.appinstaller'
    url = f'{base}/{key}'
    sleeps: list[float] = []
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    head_calls = 0

    def flaky_head(req, timeout=None):
        nonlocal head_calls
        head_calls += 1
        if head_calls == 1:
            raise TimeoutError('head timeout')
        if head_calls == 2:
            raise urllib.error.HTTPError(url, 503, 'Unavailable', hdrs=None, fp=io.BytesIO())
        return _FakeResponse(url, [], headers={'Content-Length': '128'})

    monkeypatch.setattr(urllib.request, 'urlopen', flaky_head)
    artifacts._verify_public_head_size(base, key, 128)
    assert head_calls == 3 and sleeps == [1.0, 2.0]

    sleeps.clear()
    head_calls = 0

    def stale_head(req, timeout=None):
        nonlocal head_calls
        head_calls += 1
        return _FakeResponse(url, [], headers={'Content-Length': '64'})

    monkeypatch.setattr(urllib.request, 'urlopen', stale_head)
    with pytest.raises(ValueError, match=f'Channel read-back differs: {key}'):
        artifacts._verify_public_head_size(base, key, 128)
    assert head_calls == 1 and sleeps == []

    sleeps.clear()
    bytes_calls = 0
    expected_page = b'<html>release</html>'

    def flaky_bytes(req, timeout=None):
        nonlocal bytes_calls
        bytes_calls += 1
        if bytes_calls == 1:
            return _FakeResponse(url, [http.client.IncompleteRead(b'<html>', 14)],
                                 headers={'Content-Length': str(len(expected_page))})
        if bytes_calls == 2:
            raise urllib.error.HTTPError(url, 502, 'Bad Gateway', hdrs=None, fp=io.BytesIO())
        return _FakeResponse(url, [expected_page], headers={'Content-Length': str(len(expected_page))})

    monkeypatch.setattr(urllib.request, 'urlopen', flaky_bytes)
    artifacts._verify_public_bytes(base, key, expected_page)
    assert bytes_calls == 3 and sleeps == [1.0, 2.0]

    sleeps.clear()
    bytes_calls = 0

    def wrong_bytes(req, timeout=None):
        nonlocal bytes_calls
        bytes_calls += 1
        return _FakeResponse(url, [b'<html>stale!!</html>'], headers={'Content-Length': '20'})

    monkeypatch.setattr(urllib.request, 'urlopen', wrong_bytes)
    with pytest.raises(ValueError, match=f'Channel read-back differs: {key}'):
        artifacts._verify_public_bytes(base, key, expected_page)
    assert bytes_calls == 1 and sleeps == []

    sleeps.clear()
    pointer_file = tmp_path / 'stable.appinstaller'
    pointer_body = b'<AppInstaller Version="1.2.3.0"/>'
    pointer_file.write_bytes(pointer_body)
    uploads: list[str] = []
    monkeypatch.setattr(r2, 'put', lambda **kw: uploads.append(kw['key']))
    pointer_calls = 0

    def flaky_pointer(req, timeout=None):
        nonlocal pointer_calls
        pointer_calls += 1
        if pointer_calls == 1:
            return _FakeResponse(url, [pointer_body[:10], TimeoutError('stalled')],
                                 headers={'Content-Length': str(len(pointer_body))})
        if pointer_calls == 2:
            return _FakeResponse(url, [pointer_body[:10]], headers={'Content-Length': str(len(pointer_body))})
        return _FakeResponse(url, [pointer_body], headers={'Content-Length': str(len(pointer_body))})

    monkeypatch.setattr(urllib.request, 'urlopen', flaky_pointer)
    publish_pointer = artifacts._pointer_publisher('v1.2.3', base)
    publish_pointer(key, pointer_file)
    assert uploads == [key]
    assert pointer_calls == 3 and sleeps == [1.0, 2.0]

    sleeps.clear()
    pointer_calls = 0

    def mismatch_pointer(req, timeout=None):
        nonlocal pointer_calls
        pointer_calls += 1
        bad = b'X' * len(pointer_body)
        return _FakeResponse(url, [bad], headers={'Content-Length': str(len(bad))})

    monkeypatch.setattr(urllib.request, 'urlopen', mismatch_pointer)
    with pytest.raises(ValueError, match=f'Channel read-back differs: {key}'):
        publish_pointer(key, pointer_file, upload=False)
    assert pointer_calls == 1 and sleeps == []

    sleeps.clear()
    pointer_calls = 0

    def redirected_pointer(req, timeout=None):
        nonlocal pointer_calls
        pointer_calls += 1
        return _FakeResponse('http://downgraded.example/' + key, [pointer_body],
                             headers={'Content-Length': str(len(pointer_body))})

    monkeypatch.setattr(urllib.request, 'urlopen', redirected_pointer)
    with pytest.raises(ValueError, match='redirected outside HTTPS'):
        publish_pointer(key, pointer_file, upload=False)
    assert pointer_calls == 1 and sleeps == []

    sleeps.clear()
    head_calls = 0

    def always_timeout_head(req, timeout=None):
        nonlocal head_calls
        head_calls += 1
        raise TimeoutError('head stalled')

    monkeypatch.setattr(urllib.request, 'urlopen', always_timeout_head)
    with pytest.raises(TimeoutError, match='head stalled'):
        artifacts._verify_public_head_size(base, key, 128)
    assert head_calls == 4 and sleeps == [1.0, 2.0, 4.0]

    sleeps.clear()
    head_calls = 0

    def not_found_readback(req, timeout=None):
        nonlocal head_calls
        head_calls += 1
        raise urllib.error.HTTPError(url, 404, 'Not Found', hdrs=None, fp=io.BytesIO())

    monkeypatch.setattr(urllib.request, 'urlopen', not_found_readback)
    with pytest.raises(urllib.error.HTTPError):
        artifacts._verify_public_bytes(base, key, expected_page)
    assert head_calls == 1 and sleeps == []


def test_materialize_exhaustion_and_sizeless_receipt_handling(tmp_path, monkeypatch):
    base = 'https://assets.example'
    payload = b'exhaustion-check-payload-' * 16
    manifest = _single_file_manifest(base, payload)
    url = manifest['files'][0]['url']
    sleeps: list[float] = []
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    timeout_calls = 0

    def always_timeout(req, timeout=None):
        nonlocal timeout_calls
        timeout_calls += 1
        return _FakeResponse(url, [payload[:32], TimeoutError('socket stalled')],
                             headers={'Content-Length': str(len(payload))})

    monkeypatch.setattr(urllib.request, 'urlopen', always_timeout)
    out_timeout = tmp_path / 'timeout-exhausted'
    with pytest.raises(TimeoutError, match='socket stalled'):
        materialize(manifest, out_timeout, public_base=base)
    assert timeout_calls == 4 and sleeps == [1.0, 2.0, 4.0]
    assert list(out_timeout.iterdir()) == []

    sleeps.clear()
    trunc_calls = 0
    short = payload[:100]

    def always_truncated(req, timeout=None):
        nonlocal trunc_calls
        trunc_calls += 1
        return _FakeResponse(url, [short], headers={'Content-Length': str(len(payload))})

    monkeypatch.setattr(urllib.request, 'urlopen', always_truncated)
    out_trunc = tmp_path / 'trunc-exhausted'
    with pytest.raises(ValueError, match='Artifact digest mismatch') as exc_info:
        materialize(manifest, out_trunc, public_base=base)
    msg = str(exc_info.value)
    assert f'truncated: got {len(short)}/{len(payload)} bytes, Content-Length {len(payload)}' in msg
    assert hashlib.sha256(short).hexdigest() in msg
    assert hashlib.sha256(payload).hexdigest() in msg
    assert trunc_calls == 4 and sleeps == [1.0, 2.0, 4.0]
    assert list(out_trunc.iterdir()) == []

    sleeps.clear()
    sizeless = _single_file_manifest(base, payload, include_size=False)
    sizeless_calls = 0

    def sizeless_trunc_then_ok(req, timeout=None):
        nonlocal sizeless_calls
        sizeless_calls += 1
        if sizeless_calls == 1:
            return _FakeResponse(url, [short], headers={'Content-Length': str(len(payload))})
        return _FakeResponse(url, [payload], headers={'Content-Length': str(len(payload))})

    monkeypatch.setattr(urllib.request, 'urlopen', sizeless_trunc_then_ok)
    out_sizeless = tmp_path / 'sizeless-ok'
    materialize(sizeless, out_sizeless, public_base=base)
    assert (out_sizeless / sizeless['files'][0]['path']).read_bytes() == payload
    assert sizeless_calls == 2 and sleeps == [1.0]
