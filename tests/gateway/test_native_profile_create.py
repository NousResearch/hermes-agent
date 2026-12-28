"""A dedicated same-user grant creates profiles without widening profile HTTP grants."""
import asyncio
from pathlib import Path
import subprocess
import sys

import httpx
import pytest

from tests.fixtures.child_env import hermes_child_env
from tests.gateway.test_native_http_auth import daemon, headers, reject_ws, ticket
from tests.gateway.test_normal_runtime_boot import control
from tests.hermes_cli.test_gateway_tickets import _multiplexing_daemon

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.platforms('linux')
def test_native_profile_create_grant_is_route_bound_and_single_use(tmp_path):
    with daemon(tmp_path) as (home, descriptor), httpx.Client(
            base_url=descriptor['api_origin'], trust_env=False, timeout=20) as client:
        body = {'name': 'gui-created', 'clone_from': 'default', 'soul': 'A GUI-created persona'}
        assert client.post('/api/profiles', json=body,
            headers=headers(ticket(home, descriptor))).status_code == 403
        assert not (home / 'profiles' / 'gui-created').exists()
        assert client.get('/api/config?profile=other',
            headers=headers(ticket(home, descriptor))).status_code == 403
        grant = ticket(home, descriptor, 'native-profile-create')
        for method, path in [('GET', '/api/config'), ('GET', '/api/profiles'),
                             ('POST', '/api/profiles/active'), ('PATCH', '/api/profiles/other'),
                             ('DELETE', '/api/profiles/other')]:
            response = client.request(method, path, json=body, headers=headers(grant))
            assert response.status_code == 401, (method, path, response.text)
        asyncio.run(reject_ws(descriptor['api_origin'], grant))
        for origin in ('', 'https://evil.example'):
            response = client.post('/api/profiles', json=body, headers={**headers(grant), 'Origin': origin})
            assert response.status_code == 401
        created = client.post('/api/profiles', json=body, headers=headers(grant))
        assert created.status_code == 200, created.text
        assert created.json()['name'] == 'gui-created'
        assert (home / 'profiles' / 'gui-created' / 'config.yaml').is_file()
        assert (home / 'profiles' / 'gui-created' / 'SOUL.md').read_text() == body['soul']
        assert created.json()['soul_set'] is True
        listed = client.get('/api/profiles', headers=headers(ticket(home, descriptor)))
        assert 'gui-created' in {p['name'] for p in listed.json()['profiles']}
        assert client.post('/api/profiles', json={**body, 'name': 'replay'},
            headers=headers(grant)).status_code == 401
        assert not (home / 'profiles' / 'replay').exists()


@pytest.mark.platforms('linux')
def test_native_profile_create_grant_imports_an_exported_profile(tmp_path):
    """#175939: Desktop's "Import agent from file" was refused with ``profile_scope_mismatch``."""
    with _multiplexing_daemon(tmp_path, ('other',)) as (home, descriptor), httpx.Client(
            base_url=descriptor['api_origin'], trust_env=False, timeout=60) as client:
        source = home / 'profiles' / 'other'
        (source / 'SOUL.md').write_text('An exported persona')
        (source / 'auth.json').write_text('{"providers": {"nous": {"refresh_token": "grant-of-the-root"}}}')
        (source / '.env').write_text('OPENAI_API_KEY=sk-not-for-the-archive\n')
        archive = tmp_path / 'other.tar.gz'
        env = hermes_child_env(('PATH', 'LANG'))
        env.update(HOME=str(tmp_path / 'user'), HERMES_HOME=str(home), PYTHONPATH=str(ROOT))
        subprocess.run([sys.executable, '-c', 'import sys; from hermes_cli.profiles import export_profile; '
                        'export_profile("other", sys.argv[1])', str(archive)], env=env, cwd=ROOT, check=True,
                       stdin=subprocess.DEVNULL, timeout=120)
        body = {'archive': str(archive), 'name': 'brought-back'}
        # An ordinary grant still creates nothing.
        assert client.post('/api/profiles/import', json=body,
            headers=headers(ticket(home, descriptor))).status_code == 403
        imported = client.post('/api/profiles/import', json=body,
            headers=headers(ticket(home, descriptor, 'native-profile-create')))
        assert imported.status_code == 200, imported.text
        made = home / 'profiles' / 'brought-back'
        assert imported.json()['name'] == 'brought-back'
        assert (made / 'SOUL.md').read_text() == 'An exported persona'
        assert not (made / 'auth.json').exists() and not (made / '.env').exists()
        # Desktop opens the imported agent next, so the running gateway serves it by now.
        assert str(made.resolve()) in {p['home'] for p in control(home, 'identify')['served_profiles']}
        # An import never lands on a profile that is already there.
        (made / 'SOUL.md').write_text('Edited since')
        assert client.post('/api/profiles/import', json=body,
            headers=headers(ticket(home, descriptor, 'native-profile-create'))).status_code == 400
        assert (made / 'SOUL.md').read_text() == 'Edited since'
