"""Saved machines that sign their callers in: a password-protected install at a URL, and a Hermes Cloud machine.

The Cloud machine is the ordinary install with the environment the Portal gives one. :class:`Portal` stands in
for Nous Portal (machine list, machine passes, signing keys) and :class:`Edge` for the Cloud's front door: a
sleeping machine is off, and any connection to it starts it.
"""
import base64
from http.cookiejar import CookieJar
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs
import urllib.error
import urllib.request

from cryptography.hazmat.primitives.asymmetric import rsa
import jwt

from tests.gateway.fixtures.room_machines import Link

MACHINE_ID, ACCOUNT = 'cloud-machine-1', ('user-1', 'org-1')
PASSWORD = 'machine-password-0123'
SCOPES = 'inference:invoke cloud_agents:manage'


class Portal:
    def __init__(self):
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.sleeping, self.machine_url = False, ''
        portal = self

        class Handler(BaseHTTPRequestHandler):
            def answer(self):
                form = parse_qs(self.rfile.read(int(self.headers.get('Content-Length') or 0)).decode())
                body = portal.answer(self.path.split('?')[0], {k: v[0] for k, v in form.items()})
                data = json.dumps(body or {'error': 'not_found'}).encode()
                self.send_response(200 if body else 404)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            do_GET = do_POST = answer

            def log_message(self, *args):
                pass
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, path, form):
        if path == '/.well-known/jwks.json':
            public = self.key.public_key().public_numbers()
            n, e = (base64.urlsafe_b64encode(i.to_bytes((i.bit_length() + 7) // 8, 'big')).rstrip(b'=').decode()
                    for i in (public.n, public.e))
            return {'keys': [{'kty': 'RSA', 'kid': 'k1', 'use': 'sig', 'alg': 'RS256', 'n': n, 'e': e}]}
        if path == '/api/agents':
            return {'org': {'id': ACCOUNT[1], 'name': 'Team', 'isPersonal': True, 'role': 'OWNER'}, 'agents': [
                {'id': MACHINE_ID, 'name': 'cloudy', 'status': 'RUNNING', 'dashboardUrl': self.machine_url,
                 'dashboardGatewayState': 'active', 'isSleeping': self.sleeping, 'health': 'HEALTHY'}]}
        if path == '/api/oauth/token' and 'token-exchange' in form.get('grant_type', ''):
            return {'access_token': self.sign(
                aud=form['audience'], scope='agent_dashboard:access', agent_instance_id=MACHINE_ID,
                oauth_contract_version=1, act={'sub': 'hermes-cli'}), 'expires_in': 3600}
        if path == '/api/oauth/token':
            return {'access_token': self.sign(scope=SCOPES), 'refresh_token': 'next', 'expires_in': 3600, 'scope': SCOPES}
        return None

    def sign(self, **claims):
        now = int(time.time())
        return jwt.encode({'iss': self.url, 'sub': ACCOUNT[0], 'org_id': ACCOUNT[1], 'iat': now, 'exp': now + 3600} | claims,
                          self.key, algorithm='RS256', headers={'kid': 'k1'})

    def sign_in(self, home):
        """*home*'s own Nous login, as ``hermes login`` leaves it."""
        token, until = self.sign(scope=SCOPES), time.strftime('%Y-%m-%dT%H:%M:%S+00:00', time.gmtime(time.time() + 3500))
        path = home.home / 'auth.json'
        path.write_text(json.dumps({'version': 1, 'active_provider': 'custom', 'providers': {'nous': {
            'portal_base_url': self.url, 'client_id': 'hermes-cli', 'token_type': 'Bearer', 'access_token': token,
            'refresh_token': 'first', 'expires_at': until, 'obtained_at': until, 'agent_key': token,
            'agent_key_expires_at': until, 'scope': SCOPES}}}))
        path.chmod(0o600)
        home.env |= {'HERMES_PORTAL_BASE_URL': self.url, 'HERMES_SHARED_AUTH_DIR': str(home.user / 'shared')}

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class Edge(Link):
    """Refuses while its machine is off, and starts it for whoever connects."""

    def __init__(self, machine):
        self.machine, self.connections, self._starting = machine, 0, threading.Lock()
        self.asleep = False
        super().__init__(machine.web_port)

    def admit(self):
        self.connections += 1
        if self.asleep and self._starting.acquire(blocking=False):
            def start():
                self.machine.start()
                self.asleep = False
                self._starting.release()
            threading.Thread(target=start, daemon=True).start()
        return not self.asleep

    def sleep(self):
        self.asleep = True
        self.cut()
        self.machine.kill()
        self.restore()


def ask_for_password(machine):
    machine.web_args = ('--host', '0.0.0.0')
    machine.env |= {'HERMES_DASHBOARD_BASIC_AUTH_USERNAME': 'me', 'HERMES_DASHBOARD_BASIC_AUTH_PASSWORD': PASSWORD}


def run_in_the_cloud(machine, portal):
    machine.web_args = ('--host', '0.0.0.0')
    machine.env |= {'HERMES_HOSTING': 'nous_cloud', 'HERMES_DASHBOARD_OAUTH_CLIENT_ID': f'agent:{MACHINE_ID}',
                    'HERMES_DASHBOARD_PORTAL_URL': portal.url}


def save_signed_in(home, *, password_url, cloud_url):
    rows = [{'id': 'local', 'label': 'This device', 'kind': 'local'},
            {'id': 'laptop', 'label': 'laptop', 'kind': 'remote', 'url': password_url, 'authMode': 'oauth'},
            {'id': 'cloud', 'label': 'cloudy', 'kind': 'cloud', 'url': cloud_url, 'authMode': 'oauth', 'name': 'cloudy',
             'cloudAccountId': ':'.join(ACCOUNT), 'cloudMachineId': MACHINE_ID}]
    path = home.home / 'gateway-connections.json'
    path.write_text(json.dumps({'version': 2, 'revision': 1, 'primary': 'local', 'connections': rows}))
    path.chmod(0o600)


def sign_in_with_password(home, base):
    """Run the product's own sign-in as *home*, with this function as the browser that types the password."""
    done = subprocess.run([sys.executable, '-m', __name__, base], env=home.env, cwd=home.tree, capture_output=True,
                          text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stderr[-2000:]


def _browser(base):
    from hermes_cli import gateway_connections_oauth as oauth

    class Stay(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None
    browser = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()), Stay())
    started = oauth.start_sign_in('laptop', bound_host='127.0.0.1', bound_port=9)
    try:
        browser.open(started['authorizeUrl'], timeout=20)
    except urllib.error.HTTPError as exc:
        assert exc.code == 302, exc.code
    answer = browser.open(urllib.request.Request(
        base + '/auth/password-login', headers={'Content-Type': 'application/json', 'Origin': base},
        data=json.dumps({'provider': 'basic', 'username': 'me', 'password': PASSWORD}).encode()), timeout=20)
    oauth.complete_from_url(json.loads(answer.read())['next'], connection_id='laptop')


if __name__ == '__main__':
    _browser(sys.argv[1])
