"""Hermes stops, or a write fails, while it saves what a metadata discovery found. Whatever is on disk then, the
next start refreshes a sign-in at the server that issued it, or signs in again; it uses it nowhere else."""

from __future__ import annotations

import os
import signal
import sys
import traceback
from itertools import count
from urllib.parse import urlsplit

import pytest

from tests.tools.mcp.fixtures import reset_mcp_state
from tests.tools.mcp.test_mcp_oauth_replaced_sign_in import AS1, AS2, OLD_REFRESH, _ReplacedSignInServer
from tools.mcp.auth import storage as storage_module

pytest.importorskip("mcp.client.auth.oauth2")


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


class _Stopped(BaseException):
    """Hermes ends here: nothing that handles an ordinary error runs."""


def _stop_here() -> None:
    raise _Stopped


def _connect_with_a_stop(srv, provider, monkeypatch, at: int, stop, *, fails: bool = False) -> bool:
    """Connect; *stop* runs after the *at*-th file saved before any sign-in or token request. With *fails* that save
    raises instead, and *stop* runs at the first such request. Whether there were that many saves."""
    write, handle, saves, asked = storage_module._write_json, srv._handle, count(1), []

    def write_json(path, data) -> None:
        due = not asked and next(saves) == at
        if due:
            reached.append(path.name)
            if fails:
                raise OSError(28, "No space left on device")
        write(path, data)
        if due:
            stop()

    def handling(request):
        if request.method == "POST" and request.url.path != urlsplit(srv.MCP_URL).path:
            asked.append(request.url)
            if fails and reached:
                stop()
        return handle(request)

    reached: list[str] = []
    with monkeypatch.context() as patched:
        patched.setattr(storage_module, "_write_json", write_json)
        patched.setattr(srv, "_handle", handling)
        try:
            srv.connect(provider)
        except _Stopped:
            assert reached
        except OSError:  # metadata that cannot be saved is still used
            assert fails and reached != ["srv.meta.json"]
        else:
            assert fails or not reached  # a stop ends the request
    return bool(reached)


def _older_sign_in(srv, *, configured_client: bool, saved: str, issuer_recorded: str, now: str) -> dict[str, bytes]:
    """An expired sign-in at ``AS1`` whose metadata must be discovered, on an MCP server that names *now*.
    *issuer_recorded*: which files name their server, ``both``, only the ``tokens`` (an older client) or ``none``."""
    srv.signed_in(saved, configured_client)
    tokens = srv.storage._tokens_path().read_bytes()
    if issuer_recorded != "both":
        srv.forget_the_issuer()
    if issuer_recorded == "tokens":
        srv.storage._tokens_path().write_bytes(tokens)
    srv.current, srv.metadata_issuer = now, now.rstrip("/")
    return srv.storage.snapshot()


def _assert_used_only_at_its_own_server(srv, now: str, *, client: bool = True) -> None:
    if now.rstrip("/") == AS1:
        assert (srv.refreshes, srv.grants) == ([(AS1, OLD_REFRESH)], ["refresh_token"])
    else:
        assert (srv.refreshes, set(srv.grants)) == ([], {"authorization_code"})
        assert not client or {post[:2] for post in srv.token_posts} == {(AS2, "dcr-as2.example.com")}


@pytest.fixture
def srv(hermes_home, monkeypatch) -> _ReplacedSignInServer:
    return _ReplacedSignInServer(hermes_home, monkeypatch)


@pytest.mark.parametrize(("fails", "same_provider"), [(False, False), (True, False), (True, True)],
                         ids=["stopped_after_a_save", "save_fails", "save_fails_and_hermes_goes_on"])
@pytest.mark.parametrize("configured_client", [True, False], ids=["configured_client", "registered_client"])
@pytest.mark.parametrize(("saved", "issuer_recorded"), [
    ("server_recorded", "both"), ("server_recorded", "tokens"), ("server_recorded", "none"),
    ("server_not_recorded", "none"), ("none", "both"), ("none", "tokens")])
@pytest.mark.parametrize("now", [f"{AS1}/", AS1, f"{AS2}/"], ids=["same_server", "other_spelling", "another_server"])
def test_every_stop_leaves_a_sign_in_the_next_start_can_judge(
        srv, monkeypatch, now, saved, issuer_recorded, configured_client, fails, same_provider) -> None:
    before = _older_sign_in(srv, configured_client=configured_client, saved=saved, issuer_recorded=issuer_recorded, now=now)
    for at in count(1):
        srv.storage.restore(before)
        srv.refreshes, srv.grants, srv.token_posts = [], [], []
        held = srv.provider()
        if not _connect_with_a_stop(srv, held, monkeypatch, at, _stop_here, fails=fails):
            break
        srv.connect(held if same_provider else srv.provider())
        # An older client file that could not be updated still does not say where its client belongs.
        _assert_used_only_at_its_own_server(srv, now, client=not same_provider)
    elsewhere = now.rstrip("/") != AS1
    client = elsewhere and not configured_client and issuer_recorded != "both"
    assert at - 1 == client + (elsewhere or issuer_recorded == "none") + 1  # the client, the tokens, the metadata


@pytest.mark.platforms("posix")  # os.fork
def test_killed_process_leaves_a_sign_in_the_next_start_can_judge(srv, monkeypatch) -> None:
    now = f"{AS2}/"
    before = _older_sign_in(srv, configured_client=False, saved="server_not_recorded", issuer_recorded="none", now=now)
    for at in count(1):
        srv.storage.restore(before)
        pid = os.fork()
        if pid == 0:  # killed at the save, 0 when there is no such save, 1 for anything else
            code = 1
            try:
                assert not _connect_with_a_stop(
                    srv, srv.provider(), monkeypatch, at, lambda: os.kill(os.getpid(), signal.SIGKILL))
                code = 0
            except BaseException:
                traceback.print_exc()
                sys.stderr.flush()
            finally:
                os._exit(code)
        code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        if code == 0:
            break
        assert code == -signal.SIGKILL, f"the process failed before save {at}; its traceback is in the captured stderr"
        srv.refreshes, srv.grants, srv.token_posts = [], [], []
        srv.connect(srv.provider())
        _assert_used_only_at_its_own_server(srv, now)
    assert at - 1 == 3  # the client, the tokens, the metadata
