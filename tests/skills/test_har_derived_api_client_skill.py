"""Tests for the har-derived-api-client optional skill.

Runs the real har_to_client.py logic against a synthetic HAR fixture and
asserts it derives the endpoint, collapses id path segments, filters static
assets, and surfaces the User-Agent replay hint. Stdlib + pytest, no network.
"""

import importlib.util
import json
import os
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

SKILL_DIR = (
    Path(__file__).resolve().parents[2]
    / "optional-skills"
    / "web-development"
    / "har-derived-api-client"
)
DERIVE = SKILL_DIR / "scripts" / "har_to_client.py"

def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# --- behavioral: derivation logic -----------------------------------------

def _make_har() -> dict:
    return {
        "log": {
            "entries": [
                {  # a JSON API call we want derived, with an id path segment
                    "_resourceType": "fetch",
                    "request": {
                        "method": "GET",
                        "url": "https://api.example.com/v1/items/12345/reviews?limit=5",
                        "queryString": [{"name": "limit", "value": "5"}],
                        "headers": [
                            {"name": "User-Agent", "value": "Mozilla/5.0 TestBrowser/1.0"},
                            {"name": "accept", "value": "application/json"},
                            {"name": "referer", "value": "https://example.com/"},
                        ],
                    },
                    "response": {
                        "status": 200,
                        "content": {
                            "mimeType": "application/json",
                            "text": '{"reviews":[{"id":1}]}',
                        },
                    },
                },
                {  # a static asset we must filter out by default
                    "_resourceType": "script",
                    "request": {
                        "method": "GET",
                        "url": "https://cdn.example.com/app.js",
                        "queryString": [],
                        "headers": [{"name": "User-Agent", "value": "Mozilla/5.0 TestBrowser/1.0"}],
                    },
                    "response": {"status": 200, "content": {"mimeType": "application/javascript"}},
                },
            ]
        }
    }

def test_derives_endpoint_and_filters_static(tmp_path, capsys):
    mod = _load_module(DERIVE, "har_to_client_undertest")
    har = tmp_path / "t.har"
    har.write_text(json.dumps(_make_har()), encoding="utf-8")

    argv = sys.argv
    try:
        sys.argv = ["har_to_client.py", str(har), "--host", "example.com"]
        rc = mod.main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out

    assert rc == 0
    # id path segment collapsed to {id}
    assert "GET https://api.example.com/v1/items/{id}/reviews" in out
    # query param surfaced
    assert "limit = 5" in out
    # static JS filtered out
    assert "app.js" not in out
    # boring header dropped, useful one absent from list but UA promoted to hints
    assert "referer" not in out
    # replay hint carries the browser UA
    assert "User-Agent (send this): Mozilla/5.0 TestBrowser/1.0" in out


# --- behavioral: credentials stay out of the summary ------------------------

_LONG = "tok-TEST-" + "Ab3" * 60  # longer than the 120 characters a header is cut at


def _entry(url: str, headers: dict, *, method="GET", post=None, response="{}", query=(), status=200) -> dict:
    return {
        "_resourceType": "fetch",
        "request": {
            "method": method, "url": url,
            "queryString": [{"name": n, "value": v} for n, v in query],
            "headers": [{"name": n, "value": v} for n, v in headers.items()],
            "postData": {"mimeType": post[0], "text": post[1]} if post else {},
        },
        "response": {"status": status, "content": {"mimeType": "application/json", "text": response}},
    }


def _summary(har: Path, entries: list, *args: str) -> str:
    har.write_text(json.dumps({"log": {"entries": entries}}), encoding="utf-8")
    done = subprocess.run([sys.executable, "-B", str(DERIVE), str(har), *args],
                          capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.fixture
def members_site():
    """A site whose login answers with a token in the body and a session cookie; /v1/me wants both."""

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status, body, **headers):
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name.replace("_", "-"), value)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self._reply(200, {"user": "alice", "access_token": _LONG}, Set_Cookie="sid=cookie-TEST-81; Path=/")

        def do_GET(self):
            signed_in = (self.headers["Authorization"], self.headers["Cookie"]) == (f"Bearer {_LONG}", "sid=cookie-TEST-81")
            self._reply(*((200, {"plan": "gold"}) if signed_in else (401, {"error": "sign in"})))

        def log_message(self, *args): pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


# What SKILL.md tells the model to write: no credential in it, only the path and the endpoint.
_CLIENT = """
import json, sys, urllib.request
path, endpoint = sys.argv[1:]
headers = json.load(open(path, encoding="utf-8"))[endpoint]
print(urllib.request.urlopen(urllib.request.Request(endpoint.split(" ")[1], headers=headers), timeout=15).read().decode())
"""


def test_client_signs_in_from_the_login_file_also_without_the_recording(tmp_path, members_site):
    """A login whose token comes from an earlier response body: the summary shows none of the
    values, and a client that loads the login file is signed in, also once the HAR is deleted."""
    login_body = json.dumps({"user": "alice", "password": "pw-TEST-1"})
    with urllib.request.urlopen(urllib.request.Request(f"{members_site}/login", login_body.encode()), timeout=15) as reply:
        cookie, issued = reply.headers["Set-Cookie"].partition(";")[0], reply.read().decode()
    signed_in = {"Authorization": f"Bearer {json.loads(issued)['access_token']}", "Cookie": cookie}
    har = tmp_path / "out.har"
    out = _summary(har, [
        _entry(f"{members_site}/login", {}, method="POST", post=("application/json", login_body), response=issued),
        _entry(f"{members_site}/v1/me", signed_in, response='{"plan": "gold"}'),
    ])

    for value in (_LONG[:20], "cookie-TEST-81", "pw-TEST-1"):
        assert value not in out
    assert '"user": "alice"' in out
    login_file = tmp_path / "out.login.json"
    assert str(login_file) in out
    assert "authorization, cookie" in out
    endpoint = f"GET {members_site}/v1/me"
    assert f"=== {endpoint}  " in out
    for _ in range(2):  # the second round runs without the recording
        done = subprocess.run([sys.executable, "-c", _CLIENT, str(login_file), endpoint],
                              capture_output=True, text=True, timeout=60, check=False)
        assert json.loads(done.stdout or "{}") == {"plan": "gold"}, done.stderr
        har.unlink(missing_ok=True)


@pytest.mark.parametrize("secret", ["s3cr", "tok-TEST-1", _LONG], ids=["short", "usual", "long"])
@pytest.mark.parametrize("max_body", ["12", "600"])
@pytest.mark.parametrize("case", [
    {"headers": {"X-Api-Key": "%s"}},
    {"headers": {"X-CSRF-Token": "%s"}},
    {"query": [("access_token", "%s")]},
    {"query": [("key", "%s")]},
    {"query": [("next", "/me?access_token=%s&page=2")]},
    {"post": ("application/json", '{"user": {"password": "%s", "newPassword": "%s"}}')},
    {"post": ("text/plain", '{"token": {"value": "%s"}}')},
    {"post": ("application/x-www-form-urlencoded", "user%%5Bpassword%%5D=%s&password_confirmation=%s")},
    {"post": ("application/json", '{"query": "mutation { login(password: \\"%s\\") }"}')},
    {"post": ("application/json", '{"variables": "{\\"tokens\\": [\\"a\\", \\"%s\\"]}"}')},
    {"post": ("multipart/form-data; boundary=b", '--b\r\nname="password"\r\n\r\n%s\r\n--b--')},
    {"response": '{"data": [{"client_secret": "%s"}], "sessionId": "%s"}'},
    {"response": '"%s"'},
    {"response": '{"password": "%s", "password": null}'},
    {"response": '{"app_key": "%s", "otp_code": "%s", "code_verifier": "%s"}'},
    {"response": '{"applicationKey": "%s", "client_key": "%s", "one_time_code": "%s", "private_key_pem": "%s"}'},
    {"post": ("application/x-www-form-urlencoded", "verification_code=%s&2fa_code=%s&mfa=%s&hmac=%s")},
    {"headers": {"X-GitHub-OTP": "%s"}},
    {"query": [("tokens[0]", "%s")]},
    {"response": '{"key": "%s", "code": ["%s"], "data": {"code": {"pin": "%s"}}}'},
    {"post": ("application/json", '{"code": "%s", "walletPin": "%s", "tokens": {"input": "%s"}}')},
    {"response": '{"code": "%s", "code": null}'},
    {"post": ("application/json", '{"query": "{ verify(code: \\"%s\\", pin: \\"%s\\", otp: \\"%s\\") }"}')},
    {"response": '{"next": "/verify?otp=%s&2fa_code=%s&one_time_code=%s&user[code]=%s&page=2"}'},
    {"response": '{"next": "/verify?user%%5Bpassword%%5D=%s&tokens[0]=%s&newpin=%s"}'},
    {"post": ("application/json", '{"query": "{ login(password: \\"a sid=1 %s\\") }"}')},
    {"post": ("application/json", '{"query": "{ verify(code: \\"a)%s\\") }"}')},
    {"response": '{"log": "sent Authorization: Bearer %s"}'},
    {"headers": {"X-Sig": "%s", "X-Pin": "%s", "X-Pass": "%s", "X-Verification-Code": "%s", "X-2FA-Code": "%s"}},
    {"response": '<input name="csrf" value="%s">'},
], ids=lambda case: next(iter(case)))
def test_summary_never_shows_a_credential_value(tmp_path, case, max_body, secret):
    """Whatever carries it and however long it is, a credential value is not printed, not even the
    start of one that --max-body cuts."""
    def fill(part):
        if isinstance(part, str):
            return part.replace("%s", secret).replace("%%", "%")
        if isinstance(part, dict):
            return {k: fill(v) for k, v in part.items()}
        return [tuple(map(fill, p)) for p in part] if isinstance(part, list) else tuple(map(fill, part))

    kwargs = {"headers": {}, **{k: fill(v) for k, v in case.items()}}
    out = _summary(tmp_path / "out.har", [_entry("https://api.example.com/v1/x", **kwargs)], "--max-body", max_body)

    assert secret[:4] not in out.replace(str(tmp_path), "")


def test_a_login_header_value_is_hidden_wherever_it_shows_up_again(tmp_path):
    """The value is recognised under a neutral name, in a path and in another header; ordinary
    values stay readable, and every hidden header is in the login file."""
    token, jwt = "tok-TEST-0123", "eyJhbGciOiJ0ZXN0In0.eyJzdWIiOiJ0ZXN0In0.c2ln"
    out = _summary(tmp_path / "out.har", [
        _entry("https://api.example.com/v1/start", {}, response=json.dumps(
            {"access": token, "refresh": jwt, "sess": "s:cookie-TEST-81", "token_count": 7, "cut": "\ud83d"})),
        _entry(f"https://api.example.com/v1/u/{token}/token:list", {"Authorization": f"Bearer {token}", "X-Echo": token,
               "Accept": "application/json", "Cookie": "lang=en-US", "cookie": "sid=s%3Acookie-TEST-81"}, response='{"lang": "en-US"}'),
        _entry(f"https://api.example.com/v1/u/{token}/token:list", {}),  # a later call without the login
    ])

    for value in (token, jwt, "cookie-TEST-81"):
        assert value not in out
    assert "GET https://api.example.com/v1/u/[hidden]/token:list" in out
    for kept in ('"token_count": 7', '"lang": "en-US"', "accept: application/json"):
        assert kept in out
    saved = json.loads((tmp_path / "out.login.json").read_text(encoding="utf-8"))
    assert saved == {"GET https://api.example.com/v1/u/[hidden]/token:list":
                     {"authorization": f"Bearer {token}", "x-echo": token, "cookie": "lang=en-US; sid=s%3Acookie-TEST-81"}}


def test_a_credential_field_value_is_hidden_wherever_it_shows_up_again(tmp_path):
    """Also when no login header carried it, when it is a number, and in an ordinary header, which is then saved."""
    issued, sent = "tok-TEST-abc123456", "qtok-TEST-987654321"
    out = _summary(tmp_path / "out.har", [
        _entry(f"https://api.example.com/v1/s/{issued}", {"X-Ref": issued}, response=json.dumps({"ref": issued, "id": 123456789012})),
        _entry("https://api.example.com/v1/login", {"X-Session-Id": "123456789012"}, response=json.dumps({"access_token": issued})),
        _entry("https://api.example.com/v1/check", {}, query=[("access_token", sent)], response=json.dumps({"echo": sent})),
    ])

    for value in (issued, sent, "123456789012"):
        assert value not in out
    saved = json.loads((tmp_path / "out.login.json").read_text(encoding="utf-8"))
    assert saved["GET https://api.example.com/v1/s/[hidden]"] == {"x-ref": issued}


_API = "https://api.example.com/v1"


def _echo(value: str, seen: str = "") -> dict:
    """A later request that repeats ``value`` in its path, an ordinary header and a neutral field."""
    return _entry(f"{_API}/s/{seen or value}/x", {"X-Ref": seen or value}, response=json.dumps({"ref": value, "n": "ok"}))


def _with(entry: dict, *, request=None, response=None) -> dict:
    entry["request"].update(request or {})
    entry["response"].update(response or {})
    return entry


_T = "Tok7777Secret-TEST"


@pytest.mark.parametrize("echo_first", [False, True])
@pytest.mark.parametrize("source, value", [
    (_entry(f"{_API}/check?access_token={_T}", {}), _T),  # as har_capture_cdp.py records it: no queryString
    (_entry(f"{_API}/cb#access_token={_T}", {}), _T),
    (_entry(f"{_API}/check?access_token=Ab3+7777Secret", {}), "Ab3+7777Secret"),
    (_with(_entry(f"{_API}/a", {}), response={"headers": [{"name": "Set-Cookie", "value": f"s1={_T}; Path=/; Expires=Wed, 30 Dec 2026 10:00:00 GMT"}]}), _T),
    (_with(_entry(f"{_API}/a", {}), response={"headers": [{"name": "set-cookie", "value": f"a=b; Expires=Wed, 30 Dec 2026 10:00:00 GMT, s1={_T}; Path=/"}]}), _T),
    (_with(_entry(f"{_API}/a", {}), response={"headers": [{"name": "set-cookie", "value": f"a=b; Path=/\ns1={_T}"}]}), _T),
    (_with(_entry(f"{_API}/a", {}), response={"headers": [{"name": "X-Subject-Token", "value": _T}]}), _T),
    (_with(_entry(f"{_API}/a", {}), response={"headers": [{"name": "Location", "value": f"/cb?access_token={_T}#top"}]}), _T),
    (_with(_entry(f"{_API}/a", {}), response={"cookies": [{"name": "s1", "value": _T}]}), _T),
    (_with(_entry(f"{_API}/a", {}), request={"postData": {"mimeType": "multipart/form-data", "params": [{"name": "password", "value": _T}]}}), _T),
    (_entry(f"{_API}/a", {"Cookie": f'lang=en-US; s1="{_T}"'}), _T),
    (_entry(f"{_API}/a", {"Cookie": "user_id=12345678.Sig-TEST-99"}), "12345678.Sig-TEST-99"),
    (_entry(f"{_API}/a", {"X-Auth-Info": f"access_token={_T}; uid=12345"}), _T),
    (_entry(f"{_API}/a", {"X-Auth-Info": f"v2 {_T} web"}), _T),
    (_entry(f"{_API}/a", {"X-Auth-Info": f"ticket={_T},uid=12345"}), _T),
    (_entry(f"{_API}/a", {"Cookie": f"back=%2Fcb%3Faccess_token%3D{_T}%26page%3D2"}), _T),
    (_entry(f"{_API}/a", {}, response=json.dumps({"next": f"/cb?access_token={_T}#done"})), _T),
    (_entry(f"{_API}/a", {}, response=json.dumps({"log": f"(use Bearer {_T})"})), _T),
    (_entry(f"{_API}/a", {}, response=json.dumps({"log": f"sent Bearer {_T}."})), _T),
    (_entry(f"{_API}/a", {}, response=json.dumps({"log": f"token: {_T}"})), _T),
    (_entry(f"{_API}/a", {}, response=json.dumps({"authorization": f"Bearer {_T}"})), _T),
    (_entry(f"{_API}/a", {}, response=json.dumps({"authorization": f"Token {_T}"})), _T),
    (_entry(f"{_API}/a", {}, post=("application/json", json.dumps({"query": '{ login(password: "pw\\"7777Secret") }'}))), 'pw"7777Secret'),
    (_entry(f"{_API}/a", {}, response=json.dumps({"credentials": {"key": _T}})), _T),
    (_entry(f"{_API}/a", {}, response=json.dumps({"token": {"value": _T}})), _T),
    (_entry(f"{_API}/a", {}, response=json.dumps({"session": {"id": _T}})), _T),
    (_entry(f"{_API}/a", {}, response=json.dumps({"credentials": {"url": "https://bob:pw7777Secret@git.example.com/r"}})), "https://bob:pw7777Secret@git.example.com/r"),
    (_entry(f"{_API}/a", {}, response=json.dumps({"session": json.dumps({"v": _T})})), _T),
    (_entry(f"{_API}/a", {}, response=json.dumps({"session": {"url": f"https://api.example.com/x?access_token={_T}"}})), _T),
    (_entry(f"{_API}/a", {}, response=json.dumps({"credentials": {"url": "https://example.com/t/Ab3dSecret9hIj0"}})), "https://example.com/t/Ab3dSecret9hIj0"),
    (_entry(f"https://bob:{_T}@api.example.com/v1/a", {}), _T),
    (_entry("https://bob:Ab3%2F7777Secret@api.example.com/v1/a", {}), "Ab3/7777Secret"),
    (_entry(f"https://{_T}@api.example.com/v1/a", {}), _T),
    (_entry(f"https://{_T}:@api.example.com/v1/a", {}), _T),
    (_entry(f"https://{_T}-long:x-oauth-basic@api.example.com/v1/a", {}), f"{_T}-long"),
    (_entry(f"{_API}/a", {}, response=json.dumps({"clone": f"https://bob:{_T}@git.example.com/r"})), _T),
    (_entry(f"{_API}/a;jsessionid={_T}/list", {}), _T),
    (_entry(f"{_API}/a/Bearer%20{_T}", {}), _T),
    (_entry(f"{_API}/a", {"X-Auth-Method": _T}), _T),
    (_entry(f"{_API}/a", {"X-Session-Version": _T}), _T),
    (_entry(f"{_API}/a", {"X-Auth-Realm": _T}), _T),
    (_entry(f"{_API}/a", {"User-Agent": f"App/1.0 token={_T}"}), _T),
    (_entry(f"https://bob:{_T}'x@api.example.com/v1/a", {}), f"{_T}'x"),
    (_entry(f"{_API}/a", {"Cookie": f"rememberUser={_T}"}), _T),
    (_entry(f"{_API}/a", {}, response=json.dumps({"credentials": {"url": "https://example.com/t/jNaSecretWbK"}})), "https://example.com/t/jNaSecretWbK"),
    (_entry(f"{_API}/a", {}, response=json.dumps({"session": {"url": "https://example.com/t/Ab3dSecret9hIj0"}})), "https://example.com/t/Ab3dSecret9hIj0"),
    (_entry(f"{_API}/a", {"Cookie": f"remember_user={_T}"}), _T),
    (_entry(f"{_API}/a", {}, response=json.dumps({"session": {"method": _T}})), _T),
    (_entry(f"{_API}/a", {"X-Tenant-Key": _T}), _T),
    (_with(_entry(f"{_API}/a", {}, response="{}"), response={"content": {"mimeType": f"application/json; token={_T}", "text": "{}"}}), _T),
])
def test_a_hidden_value_is_hidden_in_every_later_place(tmp_path, source, value, echo_first):
    """Wherever a recording first shows a credential, its bare value is recognised, in either order."""
    entries = [source, _echo(value, urllib.parse.quote(value, safe=""))]
    out = _summary(tmp_path / "out.har", entries[::-1] if echo_first else entries)

    assert "Secret" not in out and "Sig-TEST" not in out
    assert f"=== GET {_API}/s/[hidden]/x  " in out
    assert '{"ref": "[hidden]", "n": "ok"}' in out
    saved = json.loads((tmp_path / "out.login.json").read_text(encoding="utf-8"))
    assert saved[f"GET {_API}/s/[hidden]/x"] == {"x-ref": urllib.parse.quote(value, safe="")}


@pytest.mark.parametrize("seen", [
    "Ab3%2Bcd%2FEf9%3D%3Dxyz123", "Ab3%2bcd%2fEf9%3d%3dxyz123", "Ab3%2Bcd/Ef9%3D%3Dxyz123", "Ab3%252Bcd%252FEf9%253D%253Dxyz123"])
def test_a_percent_encoded_copy_is_hidden_and_saved(tmp_path, seen):
    login = {"access_token": "Ab3+cd/Ef9==xyz123", "session": "a%2C1%2C"}
    out = _summary(tmp_path / "out.har", [
        _entry(f"{_API}/login", {}, response=json.dumps(login)), _echo("Ab3+cd/Ef9==xyz123", seen),
        _entry(f"{_API}/list", {"X-Cols": "a%2C1%2C"})])

    assert "xyz123" not in out
    assert "x-cols: a%2C1%2C" in out  # four characters once decoded: too short to look for
    saved = json.loads((tmp_path / "out.login.json").read_text(encoding="utf-8"))
    assert saved == {f"GET {_API}/s/[hidden]/x": {"x-ref": seen}}


@pytest.mark.parametrize("echo_first", [False, True])
@pytest.mark.parametrize("source", [
    _entry(f"{_API}/me", {}, response=json.dumps({"session": {
        "user_id": "usr_1234567", "user": {"id": "usr_7654321", "email": "alice1@example.com"}, "projectId": "PROJECT-12345",
        "base": "https://api.example.com/v1", "updated_at": "2026-12-30T10:00:00Z", "expires_at": 1798660475}})),
    _entry(f"{_API}/a", {"Cookie": "user_id=usr_1234567; uid=usr_7654321; last_project=PROJECT-12345; theme=dark-2026"}),
    _with(_entry(f"{_API}/a", {}), response={"headers": [{"name": "Set-Cookie", "value": "user_id=usr_1234567; Path=/"}]}),
    _entry(f"{_API}/a", {"Cookie": "home=https%3A%2F%2Fapi.example.com%2Fv1; user_id=usr%5F1234567"}),
    _entry(f"{_API}/a?key=PROJECT-12345", {}, query=[("key", "PROJECT-12345"), ("code", "usr_1234567")]),
    _entry(f"{_API}/a", {}, post=("application/x-www-form-urlencoded", "code=PROJECT-12345&key=usr_1234567")),
    _entry(f"{_API}/a", {}, response=json.dumps({"next": "/x?key=PROJECT-12345&code=usr_1234567"})),
    _entry(f"{_API}/a", {"X-Assignment-Id": "PROJECT-12345", "X-Session-User-Id": "usr_1234567"}),
    _entry(f"{_API}/me", {}, response=json.dumps({"session": {
        "users": [{"id": "usr_1234567"}, {"_id": "usr_7654321"}], "project_ids": ["PROJECT-12345"], "next": "https://api.example.com/v1"}})),
    _entry(f"{_API}/me", {}, response=json.dumps({"session": {"repository": {"id": "PROJECT-12345"}, "companies": [{"uuid": "usr_1234567"}]}})),
    _entry(f"{_API}/a", {"Cookie": "user[id]=usr_1234567; project_key=PROJECT-12345"}),
    _entry(f"{_API}/a", {"X-Session-User-Id": "usr%5F1234567", "X-Partition-Key": "PROJECT-12345", "X-Cache-Key": "usr_7654321"}),
    _entry(f"{_API}/a", {}, response=json.dumps({"next": "/cb?auth=https://api.example.com/v1"})),
    _with(_entry(f"{_API}/a", {}), response={"headers": [{"name": "Location", "value": "/cb?auth=https%3A%2F%2Fapi.example.com%2Fv1"}]}),
    _entry("https://alice1%40example.com:@api.example.com/v1/a", {}),
])
def test_ordinary_ids_do_not_hide_the_endpoints(tmp_path, source, echo_first):
    """Hidden where they stand at most: each user's endpoint stays readable and nothing is saved for it."""
    body = json.dumps({"owner": "usr_1234567", "mail": "alice1@example.com", "at": "2026-12-30T10:00:00Z",
                       "t": 1798660475, "next": "https://api.example.com/v1/more"})
    later = [_entry(f"{_API}/users/usr_1234567/items", {"X-User": "usr_1234567", "X-Project": "PROJECT-12345"}, response=body),
             _entry(f"{_API}/users/usr_7654321/items", {}), _entry(f"{_API}/projects/PROJECT-12345", {})]
    out = _summary(tmp_path / "out.har", [*later, source] if echo_first else [source, *later])

    for path in ("users/usr_1234567/items", "users/usr_7654321/items", "projects/PROJECT-12345"):
        assert f"=== GET {_API}/{path}  (x1)" in out
    for line in ("x-user: usr_1234567", "x-project: PROJECT-12345", body):
        assert f"    {line}\n" in out
    login_file = tmp_path / "out.login.json"
    assert not login_file.exists() or list(json.loads(login_file.read_text(encoding="utf-8"))) == [f"GET {_API}/a"]


@pytest.mark.parametrize("value", [None, [{"name": "x"}, {"name": "X-CSRF-Token", "value": None}, {"name": "password", "value": 12345678}, {"value": "v"}]])
def test_a_recording_with_nulls_in_its_lists_is_summarised(tmp_path, value):
    entry = _with(_entry(f"{_API}/a", {}), request={"cookies": value, "postData": {"params": value}}, response={"cookies": value, "headers": value})

    assert f"=== GET {_API}/a  (x1)" in _summary(tmp_path / "out.har", [entry])


def test_long_values_sent_with_every_request_do_not_slow_the_summary(tmp_path):
    """4 KB cookies and tokens on 400 requests took 19 s when each was searched for a date every time."""
    cookie = "; ".join(f"__Secure-s.{n}={'Ab3dEf9h' * 490}" for n in range(2))
    done = _summary(tmp_path / "out.har", [_entry(f"{_API}/a", {"Cookie": cookie, "Authorization": "Bearer " + "Ab3dEf9h" * 490}, response=json.dumps({"session": {"data": "Ab3dEf9h" * 20000}}))] * 400)

    assert "(x400)" in done  # _summary gives up after a minute


def test_what_a_login_header_repeats_of_its_request_stays_readable(tmp_path):
    """Digest names the path in every header: hiding it everywhere would merge the endpoints."""
    paths = ["/v1/items/list", "/v1/network/interfaces", "/v1/items/7/log"]
    out = _summary(tmp_path / "out.har", [
        *(_entry(f"https://api.example.com{path}", {"Authorization": f'Digest username="alice-2024", realm="camera-2024-login", nonce="nonce-TEST-{n}",'
                 f' uri="{path}", qop=auth, nc=0000000{n + 1}, algorithm=SHA-256-sess, response="resp-TEST-{n}"'}) for n, path in enumerate(paths)),
        _entry(f"{_API}/teams/team-12345/PROJECT-12345", {"X-Auth-Groups": "team-12345,PROJECT-12345", "X-Auth-Info": '{"user_id": 12345678, "a": 1}'}),
        _entry(f"{_API}/info", {}, response=json.dumps({"alg": "SHA-256-sess", "at": "camera-2024-login", "n": 100000001, "id": 12345678, "x": "resp-TEST-1 nonce-TEST-2"}))])

    for path in ("/v1/items/list", "/v1/network/interfaces", "/v1/items/{id}/log", "/v1/teams/team-12345/PROJECT-12345"):
        assert f"=== GET https://api.example.com{path}  (x1)" in out
    assert '{"alg": "SHA-256-sess", "at": "camera-2024-login", "n": 100000001, "id": 12345678, "x": "[hidden] [hidden]"}' in out


def test_every_printed_part_of_a_request_is_redacted(tmp_path):
    """Heading, replay hint, login file key, User-Agent, media types and odd header names."""
    dotted = _entry("https://ab.key-7777.example.com/v1/x", {"X-Api-Key": "Ab.Key-7777"})
    assert "=== GET https://[hidden].example.com/v1/x  (x1)" in _summary(tmp_path / "dotted.har", [dotted])

    entry = _entry(f"https://bob:pw-TEST-7777@{_T.lower()}.example.com/v1/x", {
        "X-Api-Key": _T, "User-Agent": f"App/1.0 {_T}", ":x-auth-token": "hdr-TEST-7777"}, method="POST", post=(f"text/plain; token={_T}", "{}"))
    out = _summary(tmp_path / "out.har", [entry])

    for value in (_T.lower(), "test-7777", "bob"):
        assert value not in out.lower().replace(str(tmp_path).lower(), "")
    endpoint = "POST https://[hidden].example.com/v1/x"
    assert f"=== {endpoint}  (x1)" in out and f"[{endpoint!r}])" in out
    assert "User-Agent (send this): App/1.0 [hidden]" in out
    saved = json.loads((tmp_path / "out.login.json").read_text(encoding="utf-8"))
    assert saved == {endpoint: {"x-api-key": _T, "x-auth-token": "hdr-TEST-7777"}}


@pytest.mark.parametrize("echo_first", [False, True])
@pytest.mark.parametrize("session, seen", [
    ({"domain": "api.example.com", "origin": "eu1.example.com"}, ["https://api.example.com:8443/v1/a", "https://eu1.example.com/v1/a"]),
    ({"subdomain": "customer-123", "hosts": ["customer-456"]}, ["https://customer-123.example.com/a", "https://customer-456.example.com/a"]),
    ({"teams": [{"slug": f"sales-department-north-america-east-{n}"} for n in (1, 2)]},
     [f"{_API}/teams/sales-department-north-america-east-{n}" for n in (1, 2)]),
    ({"projects": [{"key": "DEV-12345"}, {"key": "DEV-12346"}]}, [f"{_API}/items/DEV-12345", f"{_API}/items/DEV-12346"]),
])
def test_what_a_session_names_does_not_merge_endpoints(tmp_path, session, seen, echo_first):
    source, later = _entry(f"{_API}/me", {}, response=json.dumps({"session": session})), [_entry(url, {"X-Api-Key": f"tok-TEST-{n}"}) for n, url in enumerate(seen)]
    _summary(tmp_path / "out.har", [*later, source] if echo_first else [source, *later])

    saved = json.loads((tmp_path / "out.login.json").read_text(encoding="utf-8"))
    assert saved == {f"GET {url}": {"x-api-key": f"tok-TEST-{n}"} for n, url in enumerate(seen)}


@pytest.mark.parametrize("field, base", [
    *((field, f"https://api.example.com{path}") for field in ("session", "credentials") for path in ("", "/api-v2024", "/resources")),
    ("session", "https://api.example.com/CustomerPortal"),
])
def test_a_base_url_below_a_login_field_stays_readable(tmp_path, field, base):
    body = json.dumps({"next": f"{base}/items"})
    out = _summary(tmp_path / "out.har", [
        _entry(f"{_API}/me", {}, response=json.dumps({field: {"url": base}})), _entry(f"{_API}/a", {}, response=body)])

    assert f"    {body}\n" in out


def test_header_names_in_an_aws_signature_stay_readable(tmp_path):
    out = _summary(tmp_path / "out.har", [_entry(f"{_API}/a", {
        "Authorization": "AWS4-HMAC-SHA256 Credential=AKIDTEST/20261230/us-east-1/s3/aws4_request, SignedHeaders=host;x-amz-content-sha256;x-amz-date, Signature=sig-TEST-7777"},
        response='{"needs": "x-amz-content-sha256", "got": "sig-TEST-7777"}')])

    assert '{"needs": "x-amz-content-sha256", "got": "[hidden]"}' in out


def test_two_users_keep_their_own_login_headers(tmp_path):
    _summary(tmp_path / "out.har", [
        _entry(f"{_API}/users/{user}/items", {"Cookie": f"user_id={user}; s1={token}"})
        for user, token in (("usr_1234567", "tok-TEST-1"), ("usr_7654321", "tok-TEST-2"))])

    saved = json.loads((tmp_path / "out.login.json").read_text(encoding="utf-8"))
    assert saved == {f"GET {_API}/users/usr_1234567/items": {"cookie": "user_id=usr_1234567; s1=tok-TEST-1"},
                     f"GET {_API}/users/usr_7654321/items": {"cookie": "user_id=usr_7654321; s1=tok-TEST-2"}}


def test_a_graphql_type_name_is_not_looked_for_elsewhere(tmp_path):
    out = _summary(tmp_path / "out.har", [
        _entry(f"{_API}/g", {}, method="POST", post=("application/json", json.dumps({"query": "mutation($credentials: ProviderCredentialsInput!) { a }"}))),
        _entry(f"{_API}/types", {}, response='{"name": "ProviderCredentialsInput"}')])

    assert '{"name": "ProviderCredentialsInput"}' in out


def test_every_one_of_many_issued_values_is_hidden(tmp_path):
    """Values that share a start, one of them the start of another, are all recognised in full."""
    values = [f"tok-TEST-{n}" for n in range(300)] + ["tok-TEST-29x-longer", "other-TEST-1"]
    out = _summary(tmp_path / "out.har", [
        _entry("https://api.example.com/v1/a", {}, response=json.dumps({"tokens": values})),
        _entry("https://api.example.com/v1/b", {}, response=json.dumps({"refs": values}))], "--max-body", "99999")

    assert json.dumps({"refs": ["[hidden]"] * len(values)}) in out


def test_key_and_code_in_a_url_are_hidden_whatever_they_hold(tmp_path):
    out = _summary(tmp_path / "out.har", [_entry("https://api.example.com/v1/x", {}, query=[("code", "wxyzab")],
                                                 response='{"next": "/cb?code=wxyzab&key=wxyzab&page=2"}')])

    assert "wxyzab" not in out
    assert "/cb?code=[hidden]&key=[hidden]&page=2" in out


@pytest.mark.parametrize("body", [
    '{"max_tokens": 256, "usage": {"total_tokens": 1290}, "spin": 3, "page_token": "abc", "nextPageToken": "CAUQ1"}',
    '{"code": 404, "error": {"code": -32601}, "key": "theme", "items": {"key": {"name": "n1"}}}',
    '{"next": "https://api.mycompany-example2.com/stats?token_count=300&max_tokens=256&pageToken=CAUQ1&page=2"}',
    '{"query": "{ stats(key: \\"theme\\", code: 404) { a(maxTokens: 256){ b } c(code:404)@skip(if: $x) } d(key:NOTIFICATIONS){enabled} }"}',
    '{"code": -1234567890123456789, "key": -0.25}',
    '{"by": "author-0042"}',
])
def test_ordinary_fields_and_headers_are_not_taken_for_logins(tmp_path, body):
    """What the client needs to call the endpoint stays readable, and nothing is saved as a login."""
    query = [("max_tokens", "256"), ("pageToken", "CAUQ1"), ("spin", "3")]
    out = _summary(tmp_path / "out.har", [_entry("https://api.mycompany-example2.com/v1/x", {
        ":authority": "api.mycompany-example2.com", "Idempotency-Key": "op-TEST-0001", "X-Author-Id": "author-0042",
    }, method="POST", query=query, post=("application/json", body), response=body)])

    assert out.count(f"    {body}\n") == 2
    for line in ("max_tokens = 256", "pageToken = CAUQ1", "spin = 3", "idempotency-key: op-TEST-0001", "x-author-id: author-0042"):
        assert line in out
    assert not (tmp_path / "out.login.json").exists()


@pytest.mark.parametrize("sent, kept", [
    ([("new", 200), ("expired", 302)], "new"),
    ([("new", 304), ("expired", 302)], "new"),
    ([("old", 304), ("new", 200)], "new"),
    ([("refused", 401), ("form", 302)], "form"),
    ([("form", 302), ("refused", 401)], "form"),
])
def test_a_redirect_replaces_only_a_refused_login(tmp_path, sent, kept):
    url = "https://api.example.com/v1/x"
    _summary(tmp_path / "out.har", [_entry(url, {"X-Auth-Token": token}, status=status) for token, status in sent])

    assert json.loads((tmp_path / "out.login.json").read_text(encoding="utf-8")) == {f"GET {url}": {"x-auth-token": kept}}


def test_a_refused_request_does_not_replace_an_accepted_login(tmp_path):
    url = "https://api.example.com/graphql"
    _summary(tmp_path / "out.har", [
        _entry(url, {"Authorization": "Bearer old", "Cookie": "sid=1"}),
        _entry(url, {"Authorization": "Bearer new"}),
        _entry(url, {"Authorization": "Bearer expired", "X-Api-Key": "k"}, status=401),
    ])

    assert json.loads((tmp_path / "out.login.json").read_text(encoding="utf-8")) == {
        f"GET {url}": {"authorization": "Bearer new", "cookie": "sid=1", "x-api-key": "k"}}


@pytest.mark.parametrize("body", ["42", "true", '{"n":1,  "price":123456789012345.6789}'])
def test_ordinary_bodies_print_as_recorded(tmp_path, body):
    form = "tags[]=R%26D&tags[]=C%2B%2B&city=New+York&empty=&filter=%7B%22n%22%3A1%7D"
    out = _summary(tmp_path / "out.har", [_entry("https://api.example.com/v1/x", {}, method="POST", response=body,
                                                 post=("application/x-www-form-urlencoded", form + "&password=tok-TEST-1"))])

    assert f"    {body}\n" in out
    assert f"    {form}&password=[hidden]\n" in out


def test_show_secrets_prints_the_values_and_writes_no_file(tmp_path):
    out = _summary(tmp_path / "out.har", [
        _entry("https://api.example.com/v1/x", {"Authorization": "Bearer tok-TEST-1"}, response="<b>raw</b>")], "--show-secrets")

    assert "authorization: Bearer tok-TEST-1" in out
    assert "<b>raw</b>" in out
    assert not (tmp_path / "out.login.json").exists()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("existing", ["none", "shared-file", "link"])
def test_login_file_is_private_and_never_written_through_a_link(tmp_path, existing):
    login_file, other = tmp_path / "out.login.json", tmp_path / "other.txt"
    other.write_text("other", encoding="utf-8")
    other.chmod(0o644)
    if existing == "link":
        login_file.symlink_to(other)
    elif existing == "shared-file":
        login_file.hardlink_to(other)

    _summary(tmp_path / "out.har", [_entry("https://api.example.com/v1/x", {"Cookie": "sid=cookie-TEST-81"})])

    assert not login_file.is_symlink()
    assert login_file.stat().st_mode & 0o777 == 0o600
    assert "cookie-TEST-81" in login_file.read_text(encoding="utf-8")
    assert other.read_text(encoding="utf-8") == "other"


def test_summary_is_still_printed_when_the_login_file_cannot_be_written(tmp_path):
    (tmp_path / "out.login.json").mkdir()

    out = _summary(tmp_path / "out.har", [_entry("https://api.example.com/v1/x", {"Cookie": "sid=cookie-TEST-81"})])

    assert "NOT saved for the client" in out
    assert "=== GET https://api.example.com/v1/x" in out
    assert "cookie-TEST-81" not in out
    assert not list(tmp_path.glob(".login-*"))


# --- behavioral: capture output is private ----------------------------------

# Stands in for Playwright. Like the real driver (seen with 1.65), it opens the requested path itself when
# the context closes: a new file is created under the process mask, an existing one keeps its mode.
_FAKE_PLAYWRIGHT = '''
class _Page:
    def goto(self, *args, **kwargs): pass
    def on(self, *args): pass
    def remove_listener(self, *args): pass

class _Context:
    def __init__(self, har_path): self.har_path, self.pages = har_path, []
    def new_page(self): return _Page()
    def close(self):
        with open(self.har_path, "w", encoding="utf-8") as f:
            f.write('{"log": {"entries": []}}')

class _Browser:
    contexts = []
    def new_context(self, record_har_path=None, **kwargs): return _Context(record_har_path)
    def close(self): pass

class _Chromium:
    def launch(self, **kwargs): return _Browser()
    def connect_over_cdp(self, url): return _Browser()

class _Playwright:
    chromium = _Chromium()
    def __enter__(self): return self
    def __exit__(self, *exc): return False

def sync_playwright(): return _Playwright()
'''


def _capture(tmp_path, script: str, har: Path) -> subprocess.CompletedProcess:
    """Run a capture script as a real child process, under an ordinary 022 umask."""
    fake = tmp_path / "fake" / "playwright"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("", encoding="utf-8")
    (fake / "sync_api.py").write_text(_FAKE_PLAYWRIGHT, encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-B", str(SKILL_DIR / "scripts" / script), "http://127.0.0.1:9/", str(har), "--wait", "0"],
        env={**os.environ, "PYTHONPATH": str(fake.parent)}, umask=0o022,
        capture_output=True, text=True, timeout=60, check=False)


_CAPTURERS = pytest.mark.parametrize("script", ["har_capture.py", "har_capture_cdp.py"])


@pytest.mark.platforms("posix")
@_CAPTURERS
@pytest.mark.parametrize("existing", [False, True], ids=["new-file", "replaces-a-shared-file"])
def test_capture_writes_a_har_only_its_owner_can_read(tmp_path, script, existing):
    """A HAR holds live cookies and tokens: both capturers leave it owner-only under an ordinary
    022 umask, also when the output path already holds a file other users could read."""
    har = tmp_path / "out.har"
    if existing:
        har.write_text("old", encoding="utf-8")
        har.chmod(0o644)

    done = _capture(tmp_path, script, har)

    assert done.returncode == 0, done.stderr
    assert json.loads(har.read_text(encoding="utf-8"))["log"]["entries"] == []
    assert har.stat().st_mode & 0o777 == 0o600


@pytest.mark.platforms("posix")
@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root writes through a read-only mode")
@_CAPTURERS
def test_capture_still_refuses_to_replace_a_read_only_file(tmp_path, script):
    """Tightening an existing file only removes other users' access: a HAR its owner made read-only
    is still refused, as before, and keeps its content."""
    har = tmp_path / "kept.har"
    har.write_text("kept", encoding="utf-8")
    har.chmod(0o444)

    done = _capture(tmp_path, script, har)

    assert done.returncode != 0
    assert har.read_text(encoding="utf-8") == "kept"
    assert har.stat().st_mode & 0o777 == 0o400
