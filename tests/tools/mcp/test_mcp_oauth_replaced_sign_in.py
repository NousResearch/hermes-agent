"""Another login, a logout or another process's refresh replaces the token file while a provider that holds the
previous sign-in looks for its server's metadata. The provider goes on with what is on disk and leaves it as it is.
Every test drives the real provider, the real staged sign-in and the real SDK flow over a mock transport."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from urllib.parse import parse_qs, urlsplit

import pytest

from tests.tools.mcp.fixtures import reset_mcp_state
from tests.tools.mcp.test_mcp_oauth_metadata_origin import _MetadataElsewhereServer
from tools.mcp.auth import HermesTokenStorage
from tools.mcp.auth.coordinator import get_manager, staged_sign_in
from tools.mcp.auth.flows import OAuthNonInteractiveError, _make_redirect_handler

pytest.importorskip("mcp.client.auth.oauth2")
from mcp.shared.auth import OAuthToken

AS1, AS2 = "https://as1.example.com", "https://as2.example.com"
OLD_REFRESH = f"rt-{AS1}"


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


class _ReplacedSignInServer(_MetadataElsewhereServer):
    """``_MetadataElsewhereServer`` that runs ``replace`` in a thread of its own while a discovery request to
    ``host`` is in flight: before that is answered, or after with the answer from before (``late_answer``).
    Sign-ins in that thread get tokens and a client of their own."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.replace, self.host, self.late_answer = None, "mcp.example.com", False
        self.replace_error: BaseException | None = None
        self.new_refresh_token: str | None = "rt-new"
        self.refreshes: list[tuple[str, str]] = []  # (origin, refresh token) of each refresh
        self.thread = threading.get_ident()

    def _transport(self):
        async def handle(request):
            if (self.replace and threading.get_ident() == self.thread and request.url.host == self.host
                    and "/.well-known/" in request.url.path):
                replace, self.replace = self.replace, None
                answer = self._handle(request)
                try:
                    await asyncio.to_thread(replace)
                except BaseException as exc:
                    self.replace_error = exc
                    raise
                return answer if self.late_answer else self._handle(request)
            return self._handle(request)

        return self.httpx2.MockTransport(handle)

    def connect(self, provider=None) -> None:
        """A provider treats an error in ``replace`` as a failed discovery; the test fails on it here."""
        try:
            super().connect(provider)
        finally:
            if self.replace_error:
                raise self.replace_error
            assert self.replace is None, "no discovery request reached the host"

    def _handle(self, request):
        path = request.url.path
        if path == "/mcp" and request.headers.get("authorization") in ("Bearer at-new", "Bearer at-peer"):
            return self.httpx2.Response(200, json={"ok": True})
        if threading.get_ident() != self.thread:
            if path.endswith("/register"):
                answer = super()._handle(request)
                return self.httpx2.Response(201, json={**answer.json(), "client_id": "new-client"})
            if path.endswith("/token"):
                refresh = {"refresh_token": self.new_refresh_token} if self.new_refresh_token else {}
                return self.httpx2.Response(200, json={
                    "access_token": "at-new", "token_type": "Bearer", "expires_in": 3600, **refresh})
        elif path.endswith("/token"):
            token = parse_qs(request.content.decode()).get("refresh_token")
            if token:
                parts = urlsplit(str(request.url))
                self.refreshes.append((f"{parts.scheme}://{parts.netloc}", token[0]))
        return super()._handle(request)

    @property
    def storage(self) -> HermesTokenStorage:
        return HermesTokenStorage(self.name)

    def signed_in(self, details: str, configured_client: bool) -> None:
        """An expired sign-in at ``AS1``. *details*: what its saved metadata, in need of a new discovery, records."""
        self.refresh_tokens, self.configured_client, self.current = True, configured_client, f"{AS1}/"
        self.connect()
        self.expire_tokens()
        if details == "none":
            self.forget_metadata()
        else:
            self.save_as_before_the_record(self.OTHER)
        if details == "server_not_recorded":
            self.forget_the_server()
            self.forget_the_issuer()
        self.token_posts, self.grants = [], []

    def new_login(self, server: str) -> dict[str, bytes]:
        """`hermes mcp login` at *server*; returns the files it leaves."""
        with staged_sign_in(self.name) as publish:
            self.current = f"{server}/"
            self.connect()
            publish()
        return self.storage.snapshot()


@pytest.fixture
def srv(hermes_home, monkeypatch) -> _ReplacedSignInServer:
    return _ReplacedSignInServer(hermes_home, monkeypatch)


CLIENTS = pytest.mark.parametrize("configured_client", [True, False], ids=["configured_client", "registered_client"])
DETAILS = pytest.mark.parametrize("details", ["server_recorded", "server_not_recorded", "none"])
MOMENTS = pytest.mark.parametrize(("host", "late_answer"), [
    pytest.param("mcp.example.com", False, id="before_the_resource_answers"),
    pytest.param("as1.example.com", True, id="while_the_old_server_answers")])


@CLIENTS
@DETAILS
@MOMENTS
@pytest.mark.parametrize("new_refresh_token", ["rt-new", None], ids=["refresh_token", "no_refresh_token"])
@pytest.mark.parametrize("server", [AS1, AS2], ids=["same_server", "another_server"])
def test_login_during_discovery_is_used_and_left_alone(
        srv, server, new_refresh_token, host, late_answer, details, configured_client) -> None:
    srv.signed_in(details, configured_client)
    srv.host, srv.late_answer, srv.new_refresh_token = host, late_answer, new_refresh_token
    left: list[dict[str, bytes]] = []
    srv.replace = lambda: left.append(srv.new_login(server))
    srv.connect(srv.provider())
    assert (srv.refreshes, srv.grants) == ([], [])
    assert srv.storage.snapshot() == left[0]


@CLIENTS
@pytest.mark.parametrize("details", ["server_recorded", "server_not_recorded"])
@pytest.mark.parametrize("evicted", [True, False], ids=["evicted_provider", "login_of_another_process"])
@pytest.mark.parametrize("new_refresh_token", ["rt-new", None], ids=["refresh_token", "no_refresh_token"])
@pytest.mark.parametrize("server", [AS1, AS2], ids=["same_server", "another_server"])
def test_login_before_discovery_is_used_and_left_alone(
        srv, monkeypatch, server, new_refresh_token, evicted, details, configured_client) -> None:
    """An evicted provider is told nothing about the token file; it still holds what it read at its start."""
    srv.signed_in(details, configured_client)
    srv.new_refresh_token, held = new_refresh_token, srv.managed_provider()
    asyncio.run(held._initialize())
    asyncio.run(get_manager().invalidate_if_disk_changed(srv.name))
    if not evicted:
        monkeypatch.setattr(get_manager(), "evict", lambda *_args, **_kwargs: None)
    left: list[dict[str, bytes]] = []
    login = threading.Thread(target=lambda: left.append(srv.new_login(server)))
    login.start()
    login.join()
    srv.connect(held)
    assert (srv.refreshes, srv.grants) == ([], [])
    assert srv.storage.snapshot() == left[0]


@CLIENTS
@DETAILS
@MOMENTS
def test_logout_during_discovery_stays_a_logout(srv, host, late_answer, details, configured_client) -> None:
    srv.signed_in(details, configured_client)
    srv.host, srv.late_answer, srv.replace = host, late_answer, srv.storage.remove
    with pytest.raises(OAuthNonInteractiveError):  # as for any server nobody is signed in to
        srv.connect(srv.provider(flow="device"))
    assert (srv.refreshes, srv.grants) == ([], [])
    assert not srv.storage._tokens_path().exists() and not srv.storage._meta_path().exists()


@CLIENTS
@DETAILS
@MOMENTS
@pytest.mark.parametrize("refresh_token", [OLD_REFRESH, "rt-rotated"], ids=["kept", "rotated"])
def test_refresh_of_another_process_during_discovery_is_adopted(
        srv, refresh_token, host, late_answer, details, configured_client) -> None:
    srv.signed_in(details, configured_client)
    srv.host, srv.late_answer = host, late_answer

    def refreshed_elsewhere() -> None:
        peer = srv.storage
        peer.bind_issuer(AS1)
        asyncio.run(peer.set_tokens(OAuthToken(access_token="at-peer", refresh_token=refresh_token, expires_in=3600)))

    srv.replace = refreshed_elsewhere
    srv.connect(srv.provider())
    assert (srv.refreshes, srv.grants) == ([], [])
    assert asyncio.run(srv.storage.get_tokens()).refresh_token == refresh_token


@pytest.mark.parametrize("file", ["srv.json", "srv.client.json", "srv.meta.json"], ids=["tokens", "client", "metadata"])
def test_no_file_of_the_new_login_is_written_for_the_old_one(srv, monkeypatch, file) -> None:
    from tools.mcp.auth import storage as storage_module
    srv.signed_in("server_not_recorded", False)
    held, write, written = srv.provider(flow="device"), storage_module._write_json, []

    def replace() -> None:
        srv.new_login(AS2)
        monkeypatch.setattr(storage_module, "_write_json", lambda path, data: (written.append((path.name, data)), write(path, data)))

    srv.replace = replace
    with contextlib.suppress(OAuthNonInteractiveError):
        srv.connect(held)
    assert [data for name, data in written if name == file] == []


def test_device_login_that_is_still_saving_is_waited_for(srv, monkeypatch) -> None:
    """It saves its client and metadata first and its tokens last. The login pauses between them until the provider
    either is refused the lock or reads the token file, so the recorded order does not depend on timing."""
    from hermes_cli.auth import _file_lock
    from tools.mcp.auth import storage as storage_module
    srv.signed_in("server_not_recorded", False)
    saving, provider_came, events, left = threading.Event(), threading.Event(), [], []
    read, write, lock = storage_module._read_json, storage_module._write_json, HermesTokenStorage._binding_lock

    def provider_meets_the_login() -> bool:
        return saving.is_set() and threading.get_ident() == srv.thread

    def write_json(path, data) -> None:
        write(path, data)
        if threading.get_ident() != srv.thread:
            events.append(f"login wrote {path.name}")
            if path.name == "srv.meta.json":
                saving.set()
                assert provider_came.wait(30)

    def read_json(path):
        if provider_meets_the_login() and path.name == "srv.json":
            events.append("provider read srv.json")
            provider_came.set()
        return read(path)

    @contextlib.contextmanager
    def binding_lock(storage):
        if provider_meets_the_login() and not provider_came.is_set():
            try:
                with _file_lock(storage._client_binding_lock_path(), threading.local(), 0, "held by the login"):
                    pass
            except TimeoutError:
                events.append("provider was refused the lock")
                provider_came.set()
        with lock(storage):
            yield

    def device_login() -> None:
        srv.current = f"{AS2}/"
        srv.device_login()
        left.append(srv.storage.snapshot())

    login = threading.Thread(target=device_login)

    def replace() -> None:
        login.start()
        assert saving.wait(30)

    monkeypatch.setattr(storage_module, "_write_json", write_json)
    monkeypatch.setattr(storage_module, "_read_json", read_json)
    monkeypatch.setattr(HermesTokenStorage, "_binding_lock", binding_lock)
    srv.host, srv.late_answer, srv.replace = "as1.example.com", True, replace
    srv.connect(srv.provider())
    login.join()
    first_read = events.index("provider read srv.json")
    assert {"provider was refused the lock", "login wrote srv.json"} <= set(events[:first_read]), events
    assert not [event for event in events[first_read:] if event.startswith("login")], events
    assert srv.refreshes == []
    assert srv.storage.snapshot() == left[0]


def test_login_during_a_failed_discovery_is_used(srv) -> None:
    srv.signed_in("server_recorded", False)

    def login_and_outage() -> None:
        srv.new_login(AS1)
        srv.outage = 503

    srv.replace = login_and_outage
    srv.connect(srv.provider())
    assert (srv.refreshes, srv.grants) == ([], [])


@pytest.mark.parametrize("change", ["stamp_issuer", "strip_refresh_token"])
def test_issuer_changes_apply_only_to_the_sign_in_they_were_decided_for(srv, change) -> None:
    storage = srv.storage
    asyncio.run(storage.set_tokens(OAuthToken(access_token="at-old", refresh_token="rt-old")))
    held = asyncio.run(storage.get_tokens())
    other = srv.storage
    asyncio.run(other.set_tokens(OAuthToken(access_token="at-old", refresh_token="rt-other")))
    before = storage.snapshot()
    storage.stamp_issuer(AS2, held) if change == "stamp_issuer" else storage.strip_refresh_token(held)
    assert (storage.loaded_issuer, storage.snapshot()) == (None, before)

    held = asyncio.run(storage.get_tokens())
    storage.stamp_issuer(AS2, held) if change == "stamp_issuer" else storage.strip_refresh_token(held)
    assert storage.snapshot() != before


def test_renewal_after_another_login_uses_the_client_of_that_login(srv) -> None:
    """A server refuses a refresh token that another client presents (#181223)."""
    srv.refresh_tokens, srv.configured_client, srv.current = True, False, f"{AS1}/"
    srv.connect()
    srv.expire_tokens()
    held = srv.managed_provider()
    asyncio.run(held._initialize())
    login = threading.Thread(target=srv.new_login, args=(AS1,))
    login.start()
    login.join()
    srv.connect(held)  # picks up the new login's tokens
    srv.save_access_token("at-old", -60)
    held.context.token_expiry_time = time.time() - 1
    srv.connect(held)
    assert srv.refreshes == [(AS1, "rt-new")]
    assert srv.token_posts[-1][1] == "new-client"


def test_refused_client_without_a_user_keeps_the_sign_in_and_registers_nothing(srv, monkeypatch) -> None:
    srv.signed_in("server_recorded", False)
    srv.connect(srv.provider())  # its metadata is current again
    srv.expire_tokens()
    stored, held, posts, answer = srv.storage.snapshot(), srv.provider(), [], srv._handle

    def refusing(request):
        if request.method == "POST":
            posts.append(urlsplit(str(request.url)).path)
            return srv.httpx2.Response(400, json={"error": "invalid_client"})
        return answer(request)

    held.context.redirect_handler = _make_redirect_handler(0)
    monkeypatch.setattr("tools.mcp.auth.flows._stdin_is_console", lambda: False)
    monkeypatch.setattr(srv, "_handle", refusing)
    for _retry in range(2):
        with pytest.raises(OAuthNonInteractiveError):
            srv.connect(held)
    assert posts == ["/token", "/token"]
    assert srv.storage.snapshot() == stored
    monkeypatch.setattr(srv, "_handle", answer)
    srv.connect(held)
