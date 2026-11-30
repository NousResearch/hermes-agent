"""Providerless hosts stay stock: presence probes never contend and failed observation is not authority.

Pins the class, not the instance: a probe is a shared try that only a real exclusive holder
refuses, so concurrent probes never see one another; an unreadable, redirected or malformed
coordination tree is served stock unless a provider is positively known (in-process entries
or an observed holder), where ownership_state_unavailable keeps deciding. Stock writes refuse
only on lease-shaped uncertainty: an entry core could never have created as a lease is not a
holder, on the read and the write path alike.
"""
import asyncio
import json
import os
import stat
import threading
import time
import uuid
from pathlib import Path

import pytest

from hermes_constants import get_hermes_home
from tests.hermes_cli._skill_catalog_stock_capture import capture

# test_skill_catalog_http_remote supplies `remote`, a real spawned lease owner.
pytest_plugins = ['tests.hermes_cli.test_skill_catalog_http', 'tests.hermes_cli.test_skill_catalog_http_remote']

CAP = 256 * 1024
FIX = Path(__file__).parents[1] / 'fixtures/skill_catalog'
POSTS = (('install', {'identifier': 'fixture/absent'}), ('uninstall', {'name': 'local'}), ('update', {}),
         ('review', {}), ('confirm', {}))
STOCK_STATUSES = [200, 200, 200, 405, 405]


def _oversized_body(payload):
    raw = json.dumps(payload).encode()
    return raw + b' ' * (CAP + 1 - len(raw))


@pytest.fixture
def stock(client, monkeypatch):
    from hermes_cli import profiles
    from hermes_cli.web_routers import skills
    home = get_hermes_home()
    monkeypatch.setattr(profiles, '_get_default_hermes_home', lambda: home)
    spawned = []
    monkeypatch.setattr(skills, '_resolve_hub_skill', lambda *args: (None, None, None))
    monkeypatch.setattr(skills, 'spawn_profile_action',
                        lambda *a, **kw: spawned.append((a, kw)) or dict(ok=True, pid=123, name='stock-action'))

    def oversized():
        rows = []
        for route, payload in POSTS:
            response = client.post('/api/skills/hub/' + route, content=_oversized_body(payload),
                                   headers={'content-type': 'application/json'})
            rows.append((route, response.status_code, response.content, dict(response.headers)))
        return rows

    def frozen():
        expected = json.loads((FIX / 'stock_profiles.json').read_text())['states']['never-used']
        actual = capture(home, 'never-used')
        assert actual == expected, [(a, b) for a, b in zip(actual, expected) if a != b]
        for case in json.loads((FIX / 'stock_extensions.json').read_text())['requests']:
            response = client.request(case['method'], case['path'],
                                      **({'content': 'not json'} if case['method'] == 'POST' else {}))
            assert (response.status_code, response.content, dict(response.headers)) == (
                case['status'], case['body'].encode(), case['headers'])
        return len(actual) + 3

    return home, oversized, frozen, spawned


def _stale_registration(home):
    """Residue of a provider that exited: its lease file is never unlinked, nothing holds it."""
    directory = home / 'cache/skill-catalog/live-v1'
    (directory / 'registrations').mkdir(parents=True, exist_ok=True)
    stale = directory / 'registrations' / uuid.uuid4().hex
    stale.touch()
    (directory / 'presence.lock').touch()
    (directory / 'claims.json').write_text('not json')
    return stale


def _stale_profiles(home, count):
    for index in range(count):
        profile = home / f'profiles/p{index}'
        _stale_registration(profile)
        (profile / 'config.yaml').write_text('{}')


def _tree(root):
    rows = {}
    for base, dirs, files in os.walk(root):
        for name in dirs + files:
            path = Path(base) / name
            info = path.lstat()
            rows[str(path.relative_to(root))] = (info.st_mode, info.st_size if not path.is_dir() else 0,
                                                 info.st_mtime_ns, info.st_ino)
    return rows


def _collisions(rounds, workers):
    """Natural-timing concurrent oversized providerless installs; count every answer."""
    import httpx
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN
    body = _oversized_body({'identifier': 'fixture/absent'})

    async def run():
        statuses = {}
        headers = {_SESSION_HEADER_NAME: _SESSION_TOKEN, 'content-type': 'application/json'}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test',
                                     headers=headers) as http:
            for _ in range(rounds):
                responses = await asyncio.gather(*(http.post('/api/skills/hub/install', content=body)
                                                   for _ in range(workers)))
                for response in responses:
                    statuses[response.status_code] = statuses.get(response.status_code, 0) + 1
        return statuses
    return asyncio.run(run())


# --- S1: probes never contend -------------------------------------------------------------


def test_lease_probes_never_observe_each_other(tmp_path):
    from hermes_cli.skill_catalog.locks import lease_held
    stale = _stale_registration(tmp_path)
    held = []

    def probe():
        held.append(sum(lease_held(stale, root=tmp_path) for _ in range(2000)))

    threads = [threading.Thread(target=probe) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sum(held) == 0


def test_presence_probes_never_observe_each_other(tmp_path):
    from hermes_cli.skill_catalog.projection import Projection
    for _ in range(3):
        _stale_registration(tmp_path)
    store = Projection(tmp_path)
    observed = []

    def probe():
        observed.append(sum(store._held() for _ in range(500)))

    threads = [threading.Thread(target=probe) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sum(observed) == 0
    assert not (tmp_path / 'cache/skill-catalog/live-v1/mutation.lock').exists()


def test_transactions_never_masquerade_as_holders(tmp_path, monkeypatch):
    """Pruning under the mutation gate inspects stale leases without ever appearing to hold one."""
    from hermes_cli.skill_catalog import projection
    from hermes_cli.skill_catalog.projection import Projection
    for _ in range(3):
        _stale_registration(tmp_path)
    store = Projection(tmp_path)
    paused, observed, release = threading.Event(), [], threading.Event()
    drop = projection._drop

    def pausing_drop(doc, registration_id):
        # The gate holder sits between inspecting a stale lease and dropping its row.
        paused.set()
        assert release.wait(10)
        return drop(doc, registration_id)

    monkeypatch.setattr(projection, '_drop', pausing_drop)
    writer = threading.Thread(target=lambda: observed.append(store.read()['registrations']))
    writer.start()
    try:
        assert paused.wait(10)
        assert [Projection(tmp_path)._held() for _ in range(50)] == [False] * 50
    finally:
        release.set()
        writer.join(10)
    assert observed == [{}]


def _transacting(home, ready, stop, out):
    """Another providerless Hermes process running gate transactions on the same home."""
    from hermes_cli.skill_catalog.projection import Projection
    store = Projection(home)
    ready.set()
    count = 0
    try:
        while not stop.is_set():
            store.read()
            count += 1
    except Exception as exc:  # health: allow BLE001 -- reported to the cell, which asserts on it
        out.put((count, repr(exc)))
        return
    out.put((count, None))


def test_foreign_process_transactions_never_masquerade_as_holders(tmp_path):
    """Natural timing: pruning in another process overlaps local probes with no pause anywhere."""
    import multiprocessing
    from hermes_cli.skill_catalog.projection import Projection
    for _ in range(3):
        _stale_registration(tmp_path)
    context = multiprocessing.get_context('spawn')
    ready, stop, out = context.Event(), context.Event(), context.Queue()
    process = context.Process(target=_transacting, args=(tmp_path, ready, stop, out))
    process.start()
    store = Projection(tmp_path)
    probes = holders = 0
    try:
        assert ready.wait(30)
        end = time.monotonic() + 2
        while time.monotonic() < end and process.is_alive():
            holders += store._held()
            probes += 1
    finally:
        stop.set()
        transactions, error = out.get(timeout=30)
        process.join(10)
    assert error is None, error  # a transaction that saw a probe as a holder refused
    assert probes > 200 and transactions > 20, (probes, transactions)
    assert holders == 0, (holders, probes, transactions)


def test_real_holder_refuses_every_concurrent_probe(tmp_path):
    """Holders are exclusive: a live registration is seen by all probes, and by none after it exits."""
    from hermes_cli.skill_catalog.projection import Projection
    from tests.hermes_cli.test_skill_catalog_projection import remote_owner
    _stale_registration(tmp_path)
    store = Projection(tmp_path)
    with remote_owner(tmp_path) as (process, registration_id):
        observed = []

        def probe():
            observed.append(sum(store._held() for _ in range(200)))

        threads = [threading.Thread(target=probe) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert observed == [200] * 4
        assert registration_id in store.read()['registrations']
        process.kill()
        process.join(10)
    assert not store._held()
    assert store.read()['registrations'] == {}


@pytest.mark.parametrize('profiles_with_residue', [0, 8])
def test_concurrent_providerless_oversized_requests_stay_stock(stock, profiles_with_residue):
    from hermes_cli.skill_catalog.registry import snapshot
    home, _oversized, frozen, _spawned = stock
    assert frozen() == 16
    _stale_registration(home)
    _stale_profiles(home, profiles_with_residue)
    assert snapshot(scope=str(home)) == ()
    before = _tree(home / 'profiles') if profiles_with_residue else {}
    statuses = _collisions(rounds=25, workers=16)
    assert statuses == {200: 25 * 16}, statuses
    if profiles_with_residue:
        assert _tree(home / 'profiles') == before


def test_dashboard_fan_out_beside_oversized_stays_stock(stock):
    import httpx
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN
    home, _oversized, frozen, _spawned = stock
    assert frozen() == 16
    _stale_profiles(home, 4)
    gets = ('official', 'sources', 'updates', 'search?q=fixture', 'preview?identifier=fixture/absent')
    body = _oversized_body({'identifier': 'fixture/absent'})

    async def run():
        deviations, large = {}, {}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test',
                                     headers={_SESSION_HEADER_NAME: _SESSION_TOKEN}) as http:
            baseline = {}
            for path in gets:
                response = await http.get('/api/skills/hub/' + path)
                baseline[path] = (response.status_code, response.content)
            for _ in range(50):
                calls = [http.get('/api/skills/hub/' + path) for path in gets]
                calls.append(http.post('/api/skills/hub/install', content=body,
                                       headers={'content-type': 'application/json'}))
                responses = await asyncio.gather(*calls)
                for path, response in zip(gets, responses):
                    if (response.status_code, response.content) != baseline[path]:
                        deviations[(path, response.status_code)] = deviations.get((path, response.status_code), 0) + 1
                large[responses[-1].status_code] = large.get(responses[-1].status_code, 0) + 1
        return deviations, large

    deviations, large = asyncio.run(run())
    assert deviations == {}
    assert large == {200: 50}, large


@pytest.mark.parametrize('remote', ['other'], indirect=True)
def test_real_foreign_holder_still_refuses_oversized_beside_residue(stock, remote):
    """The kshitij B1 control: a live holder in another profile refuses all five oversized routes."""
    home, oversized, frozen, spawned = stock
    _source, process = remote
    _stale_profiles(home, 4)
    held = oversized()
    assert process.is_alive()
    assert [row[1] for row in held] == [413] * 5, held
    assert all(json.loads(row[2])['error']['code'] == 'request_too_large' for row in held)
    assert spawned == []
    assert frozen() == 16
    process.terminate()
    process.join(5)
    assert not process.is_alive()
    assert [row[1] for row in oversized()] == STOCK_STATUSES


@pytest.mark.parametrize('remote', ['other'], indirect=True)
def test_real_foreign_holder_beside_junk_entries_still_refuses(stock, remote):
    """Positive authority wins over an observation failure, in either directory order."""
    home, oversized, _frozen, spawned = stock
    _source, process = remote
    registrations = home / 'profiles/other/cache/skill-catalog/live-v1/registrations'
    (registrations / '.sorts-first').touch()
    (registrations / 'zz sorts last').mkdir()
    held = oversized()
    assert process.is_alive()
    assert [row[1] for row in held] == [413] * 5, held
    assert spawned == []
    process.terminate()
    process.join(5)
    assert not process.is_alive()
    assert [row[1] for row in oversized()] == STOCK_STATUSES


# --- Failure policy: observation failure is not authority ----------------------------------


def _cache_file(cache, tmp_path):
    cache.write_text('')


def _cache_symlink(cache, tmp_path):
    target = tmp_path / 'volume'
    target.mkdir()
    cache.symlink_to(target, target_is_directory=True)


def _registrations_symlink(cache, tmp_path):
    directory = cache / 'skill-catalog/live-v1'
    directory.mkdir(parents=True)
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    (elsewhere / uuid.uuid4().hex).touch()
    (directory / 'registrations').symlink_to(elsewhere, target_is_directory=True)


def _registration_junk(cache, tmp_path):
    directory = cache / 'skill-catalog/live-v1/registrations'
    directory.mkdir(parents=True)
    (directory / 'not a token').touch()
    (directory / 'nested').mkdir()


# Every way a coordination tree stops being observable without any provider existing.
UNOBSERVABLE = {'cache-file': _cache_file, 'cache-symlink': _cache_symlink,
                'registrations-symlink': _registrations_symlink, 'registration-junk': _registration_junk}


@pytest.mark.parametrize('shape', sorted(UNOBSERVABLE))
@pytest.mark.parametrize('where', ['current-home', 'unrelated-profile'])
def test_unobservable_coordination_is_served_stock(stock, tmp_path, shape, where):
    home, oversized, frozen, _spawned = stock
    base = home if where == 'current-home' else home / 'profiles/elsewhere'
    base.mkdir(parents=True, exist_ok=True)
    if where != 'current-home':
        (base / 'config.yaml').write_text('{}')
    UNOBSERVABLE[shape](base / 'cache', tmp_path)
    before = _tree(base / 'cache') if shape != 'cache-file' else None
    assert [row[1] for row in oversized()] == STOCK_STATUSES
    assert frozen() == 16
    assert [row[1] for row in oversized()] == STOCK_STATUSES
    if before is not None:
        assert _tree(base / 'cache') == before


def test_unreadable_lease_open_is_served_stock(stock, monkeypatch):
    from hermes_cli.skill_catalog import locks
    home, oversized, frozen, _spawned = stock
    _stale_registration(home)
    _stale_profiles(home, 2)

    def unreadable(*args, **kwargs):
        raise PermissionError('injected unreadable lease')

    monkeypatch.setattr(locks, '_open_file', unreadable)
    assert [row[1] for row in oversized()] == STOCK_STATUSES
    assert frozen() == 16


def test_unreadable_profiles_root_is_served_stock(stock, monkeypatch):
    from hermes_cli import profiles
    home, oversized, frozen, _spawned = stock

    class Unreadable(type(home)):
        def iterdir(self):
            raise PermissionError('injected unreadable profiles root')

    monkeypatch.setattr(profiles, '_get_profiles_root', lambda: Unreadable(home / 'profiles'))
    assert [row[1] for row in oversized()] == STOCK_STATUSES
    assert frozen() == 16


def test_known_provider_keeps_unavailable_refusal(client, catalog, monkeypatch):
    """Authority errors are not suppressed where a provider is known in-process."""
    from hermes_cli.skill_catalog.projection import Projection
    from hermes_cli.skill_catalog.validation import CatalogError

    def broken(self, *, deadline=None):
        raise CatalogError('ownership_state_unavailable', 'Catalog coordination is unavailable.')

    monkeypatch.setattr(Projection, 'read', broken)
    response = client.get('/api/skills/hub/official')
    assert response.status_code == 503, response.text
    assert response.json()['error']['code'] == 'ownership_state_unavailable'


@pytest.mark.parametrize('remote', ['other'], indirect=True)
def test_observed_foreign_holder_keeps_unavailable_refusal(stock, remote, monkeypatch):
    """A positively observed holder is a known provider: its unreadable state still refuses."""
    from hermes_cli.skill_catalog import bootstrap
    from hermes_cli.skill_catalog.validation import CatalogError
    home, _oversized, _frozen, _spawned = stock
    _source, process = remote
    other = home / 'profiles/other'
    claims = other / 'cache/skill-catalog/live-v1/claims.json'
    assert claims.is_file()
    original = claims.read_bytes()
    claims.write_text('not json')
    try:
        with pytest.raises(CatalogError) as caught:
            bootstrap.lookup('other')
        assert caught.value.code == 'ownership_state_unavailable'
    finally:
        claims.write_bytes(original)
    assert process.is_alive()


def test_lookup_without_known_provider_falls_back_to_discovery(stock, monkeypatch):
    """Unreadable state in a consented, providerless home joins ordinary bootstrap instead of 503."""
    from hermes_cli.skill_catalog import bootstrap
    home, _oversized, _frozen, _spawned = stock
    (home / 'cache').write_text('')
    runs = []

    def run(profile, task, _home):
        runs.append(profile)
        task.done.set()

    monkeypatch.setattr(bootstrap, '_run', run)
    assert bootstrap.lookup('default') is None
    assert runs == ['default']


def test_lookup_keeps_busy_gate_refusal(stock):
    """Only failed observation falls back; a held mutation gate is still a bounded busy refusal."""
    import time
    from hermes_cli.skill_catalog import bootstrap
    from hermes_cli.skill_catalog.locks import FileLease
    from hermes_cli.skill_catalog.projection import Projection
    from hermes_cli.skill_catalog.validation import CatalogError
    home, _oversized, _frozen, _spawned = stock
    store = Projection(home)
    with FileLease(store.directory / 'mutation.lock', root=store.root):
        with pytest.raises(CatalogError) as caught:
            bootstrap.lookup('default', deadline=time.monotonic())
    assert caught.value.code == 'busy'


# --- D16: stock writes refuse only on lease-shaped uncertainty ------------------------------

LIVE = 'cache/skill-catalog/live-v1'
SKILL = '---\nname: {name}\ndescription: A stock local edit beside catalog residue.\n---\n\n# Probe\n\nBody.\n'


def _residue(home, count=3):
    """Leases of exited providers beside a retired presence file and a corrupt projection."""
    directory = home / LIVE
    (directory / 'registrations').mkdir(parents=True, exist_ok=True)
    leases = [directory / 'registrations' / uuid.uuid4().hex for _ in range(count)]
    for lease in leases:
        lease.touch()
    (directory / 'presence.lock').touch()
    (directory / 'claims.json').write_text('not json')
    return leases


def _junk(home, tmp_path):
    """Every entry under registrations/ core could never have created as a lease."""
    registrations = home / LIVE / 'registrations'
    registrations.mkdir(parents=True, exist_ok=True)
    (registrations / '.DS_Store').write_bytes(b'\0\0\0\1Bud1')
    (registrations / uuid.uuid4().hex).mkdir()
    os.mkfifo(registrations / uuid.uuid4().hex)
    os.mknod(registrations / uuid.uuid4().hex, stat.S_IFSOCK | 0o600)
    (registrations / uuid.uuid4().hex).symlink_to(tmp_path / 'held-elsewhere')
    for _ in range(2):
        (registrations / uuid.uuid4().hex).touch()  # stale regular leases nothing holds


def _none(home, tmp_path):
    pass


def _stale_only(home, tmp_path):
    _residue(home)


def _relocated_cache(home, tmp_path):
    volume = tmp_path / 'volume'
    volume.mkdir()
    (home / 'cache').symlink_to(volume, target_is_directory=True)
    _residue(home)


def _junk_ds_store(home, tmp_path):
    _residue(home)
    (home / LIVE / 'registrations/.DS_Store').write_bytes(b'\0\0\0\1Bud1')


def _junk_directory(home, tmp_path):
    _residue(home)
    (home / LIVE / 'registrations' / uuid.uuid4().hex).mkdir()


def _lease_fifo(home, tmp_path):
    _residue(home)
    os.mkfifo(home / LIVE / 'registrations' / uuid.uuid4().hex)


def _lease_socket(home, tmp_path):
    _residue(home)
    os.mknod(home / LIVE / 'registrations' / uuid.uuid4().hex, stat.S_IFSOCK | 0o600)


def _lease_symlink(home, tmp_path):
    leases = _residue(home)
    (home / LIVE / 'registrations' / uuid.uuid4().hex).symlink_to(leases[0])


def _registrations_file(home, tmp_path):
    (home / LIVE).mkdir(parents=True)
    (home / LIVE / 'registrations').write_text('')


def _registrations_redirect(home, tmp_path):
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    (elsewhere / uuid.uuid4().hex).touch()
    (home / LIVE).mkdir(parents=True)
    (home / LIVE / 'registrations').symlink_to(elsewhere, target_is_directory=True)


def _live_redirect(home, tmp_path):
    elsewhere = tmp_path / 'elsewhere'
    _residue(elsewhere)
    (home / 'cache/skill-catalog').mkdir(parents=True)
    (home / LIVE).symlink_to(elsewhere / LIVE, target_is_directory=True)


def _lease_unreadable(home, tmp_path):
    _residue(home)[0].chmod(0)


def _registrations_unreadable(home, tmp_path):
    _residue(home)
    (home / LIVE / 'registrations').chmod(0)


# shape -> (builder, stock write accepted). Only a token-named regular lease that cannot be
# probed, or an existing registrations directory that cannot be enumerated, is uncertain.
WRITE_SHAPES = {
    'none': (_none, True), 'stale-only': (_stale_only, True), 'cache-symlink': (_relocated_cache, True),
    'junk-ds-store': (_junk_ds_store, True), 'junk-directory': (_junk_directory, True),
    'lease-fifo': (_lease_fifo, True), 'lease-socket': (_lease_socket, True),
    'lease-symlink': (_lease_symlink, True), 'registrations-file': (_registrations_file, True),
    'registrations-symlink': (_registrations_redirect, True), 'live-symlink': (_live_redirect, True),
    'lease-unreadable': (_lease_unreadable, False),
    'registrations-unreadable': (_registrations_unreadable, False),
}

unprivileged = pytest.mark.skipif(os.geteuid() == 0, reason='mode 000 shapes need an unprivileged user')


def _restore(root):
    for base, dirs, files in os.walk(root):
        for name in dirs + files:
            path = Path(base) / name
            if not path.is_symlink() and not stat.S_IMODE(path.lstat().st_mode) & 0o700:
                path.chmod(0o700)
    for base, dirs, files in os.walk(root):  # a second pass reaches what the first could not list
        for name in dirs + files:
            path = Path(base) / name
            if not path.is_symlink() and not stat.S_IMODE(path.lstat().st_mode) & 0o700:
                path.chmod(0o700)


@pytest.mark.platforms('posix')
@unprivileged
@pytest.mark.parametrize('shape', sorted(WRITE_SHAPES))
def test_stock_write_routes_refuse_only_lease_shaped_uncertainty(stock, client, tmp_path, shape):
    """POST /api/skills and PUT /api/skills/content on a providerless home, one row per shape."""
    home, oversized, _frozen, _spawned = stock
    build, accepted = WRITE_SHAPES[shape]
    existing = 'existing-' + shape
    assert client.post('/api/skills', json=dict(name=existing, content=SKILL.format(name=existing))).status_code == 200
    build(home, tmp_path)
    try:
        name = 'probe-' + shape
        created = client.post('/api/skills', json=dict(name=name, content=SKILL.format(name=name)))
        edited = client.put('/api/skills/content', json=dict(name=existing, content=SKILL.format(name=existing)))
        expected = 200 if accepted else 400
        assert (created.status_code, edited.status_code) == (expected, expected), (created.text, edited.text)
        assert (home / 'skills' / name / 'SKILL.md').exists() is accepted
        if not accepted:
            assert 'ownership_state_unavailable' in created.text and 'ownership_state_unavailable' in edited.text
        # Reads stay stock under every shape, the refused-write rows included.
        assert [row[1] for row in oversized()] == STOCK_STATUSES
    finally:
        _restore(home)


@pytest.mark.platforms('posix')
@unprivileged
@pytest.mark.parametrize('shape', sorted(WRITE_SHAPES))
def test_skill_manage_create_refuses_only_lease_shaped_uncertainty(stock, tmp_path, shape):
    from tools.skill_manager_tool import skill_manage
    home, _oversized, _frozen, _spawned = stock
    build, accepted = WRITE_SHAPES[shape]
    build(home, tmp_path)
    try:
        name = 'probe-' + shape
        result = json.loads(skill_manage('create', name, content=SKILL.format(name=name)))
        assert result.get('success') is accepted, result
        assert (home / 'skills' / name / 'SKILL.md').exists() is accepted
        if not accepted:
            assert 'ownership_state_unavailable' in result['error']
    finally:
        _restore(home)


@pytest.mark.platforms('posix')
def test_real_holder_beside_junk_keeps_write_authority(stock, client, remote, tmp_path):
    """A live owner in this home decides beside every junk shape: its claim refuses, the rest admits."""
    from hermes_cli.skill_catalog.projection import Projection
    home, _oversized, _frozen, _spawned = stock
    _source, process = remote
    _junk(home, tmp_path)
    assert Projection(home)._held()
    claimed = client.put('/api/skills/content', json=dict(name='remote', content=SKILL.format(name='remote')))
    assert claimed.status_code != 200 and 'ownership_conflict' in claimed.text, claimed.text
    created = client.post('/api/skills', json=dict(name='beside', content=SKILL.format(name='beside')))
    assert created.status_code == 200, created.text
    assert process.is_alive()
