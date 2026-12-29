"""Desktop sign-in for an external CLI provider (``web_routers/oauth_cli_login``): the gateway runs the CLI's
own login, relays its sign-in URLs and a pasted code, and an added account joins the profile's pool through the
provider's ``auth_handler`` with the directory it signed in to."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

import pytest

import hermes_cli.auth
import hermes_cli.auth_plugin_providers
import providers
from providers import register_provider
from providers.base import ProviderProfile
from tests.waiting import wait_until

# A stand-in for an agent CLI's `auth login`, shaped like Claude Code's: it hands $BROWSER a loopback URL,
# prints a manual one, then reads codes from a prompt with no newline. "bad" is refused and it keeps waiting;
# "good#code" signs the directory in and exits 0; "fail" exits 3 after a line of its own, "quiet" without one, and
# "linger" like "fail" but leaves a helper holding the output pipe until the gateway's end of stdin closes.
_CLI = r'''
import os, subprocess, sys
subprocess.run([os.environ["BROWSER"], "http://localhost:4567/callback?state=s3cret"])
print("If the browser didn't open, visit:\nhttps://login.example.invalid/authorize?state=s3cret")
while True:
    sys.stdout.write("Paste code here if prompted > "); sys.stdout.flush()
    line = sys.stdin.readline().strip()
    if line == "bad":
        print("That doesn't look like the full code."); continue
    if line == "quiet":
        sys.exit(3)
    if line == "linger":
        subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"])
    if line in ("fail", "linger"):
        print("Login failed: the server said no."); sys.exit(3)
    d = os.environ.get("CLI_CONFIG_DIR") or os.path.expanduser("~/.cli")
    os.makedirs(d, exist_ok=True); open(os.path.join(d, "signed-in"), "w").write(line); sys.exit(0)
'''


@pytest.fixture
def cli_app(monkeypatch, tmp_path, request):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hermes_cli.web_routers import oauth as oauth_router

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr(oauth_router, "_require_token", lambda _req: None)
    cli = tmp_path / "fake-cli"
    cli.write_text(f"#!{sys.executable}\n{_CLI}", encoding="utf-8")
    cli.chmod(0o755)
    name = f"test-cli-login-{request.node.name[:20].replace('_', '-')}"
    added: list[Any] = []

    def auth_handler(action, args):
        if action != "add":
            return False
        from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool
        added.append(args)
        load_pool(name).add_entry(PooledCredential(
            provider=name, id="row001", label=args.label or "row", auth_type=AUTH_TYPE_OAUTH, priority=0,
            source="manual:test", access_token=f"dir:{args.api_key}", base_url=f"process://{name}"))
        return True

    profile = ProviderProfile(
        name=name, display_name="Test CLI", auth_type="external_process", base_url=f"process://{name}",
        process_command=str(cli), login_args=("auth", "login"), login_dir_env_var="CLI_CONFIG_DIR")
    profile.auth_handler = auth_handler
    register_provider(profile)
    request.addfinalizer(lambda: (
        providers._REGISTRY.pop(name, None),
        hermes_cli.auth.PROVIDER_REGISTRY.pop(name, None),
        hermes_cli.auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(name),
    ))
    app = FastAPI()
    app.include_router(oauth_router.router)
    return TestClient(app), name, added


def _poll(client, name: str, sid: str) -> dict[str, Any]:
    return client.get(f"/api/providers/oauth/{name}/poll/{sid}").json()


def _wait(client, name, sid, pred) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def check() -> bool:
        seen.update(_poll(client, name, sid))
        return pred(seen)

    wait_until(check, timeout=20.0)
    return seen


@pytest.mark.platforms("posix")
def test_added_account_signs_in_through_the_cli_and_joins_the_pool(cli_app):
    client, name, added = cli_app
    card = next(p for p in client.get("/api/providers/oauth").json()["providers"] if p["id"] == name)
    assert card["cli_login"] == {"accounts": True}

    started = client.post(f"/api/providers/oauth/{name}/start", json={"account": "new"}).json()
    sid = started["session_id"]
    assert started["flow"] == "cli_login"
    urls = _wait(client, name, sid, lambda s: s.get("auth_url") and s.get("callback_url"))
    assert urls["auth_url"].startswith("https://login.example.invalid/authorize")
    assert urls["callback_url"].startswith("http://localhost:4567/callback")

    # A refused code keeps the CLI waiting, and the app reads what it said.
    client.post(f"/api/providers/oauth/{name}/submit", json={"session_id": sid, "code": "bad"})
    said = _wait(client, name, sid, lambda s: s.get("cli_message"))
    assert said["cli_message"] == "That doesn't look like the full code." and said["status"] == "pending"

    client.post(f"/api/providers/oauth/{name}/submit", json={"session_id": sid, "code": "good#code"})
    done = _wait(client, name, sid, lambda s: s["status"] != "pending")
    assert done["status"] == "approved", done

    from hermes_constants import get_hermes_home
    login_dir = Path(added[0].api_key)
    assert login_dir.parent == Path(get_hermes_home()) / "cli-logins" / name
    assert (login_dir / "signed-in").read_text() == "good#code"
    assert added[0].keep_profile_login is True
    accounts = client.get(f"/api/providers/oauth/{name}/accounts").json()["accounts"]
    assert [(a["id"], a["can_sign_in"]) for a in accounts] == [("row001", True)]

    assert client.delete(f"/api/providers/oauth/{name}/accounts/row001").json()["ok"] is True
    assert not login_dir.exists()


@pytest.mark.platforms("posix")
def test_cancel_while_waiting_for_profile_scope_discards_the_new_account(cli_app, monkeypatch):
    from hermes_cli.web_routers import oauth_cli_login
    from hermes_cli.web_server_oauth import _oauth_sessions, _oauth_sessions_lock
    from hermes_cli.web_server_profiles import _profile_scope

    client, name, added = cli_app
    sid = client.post(f"/api/providers/oauth/{name}/start", json={"account": "new"}).json()["session_id"]
    _wait(client, name, sid, lambda s: s.get("auth_url"))
    with _oauth_sessions_lock:
        session = _oauth_sessions[sid]
    waiting = threading.Event()

    def enter_scope(profile):
        waiting.set()
        return _profile_scope(profile)

    monkeypatch.setattr(oauth_cli_login, "_profile_scope", enter_scope)
    with _profile_scope(None):
        client.post(f"/api/providers/oauth/{name}/submit", json={"session_id": sid, "code": "good#code"})
        assert waiting.wait(timeout=20)
        assert client.delete(f"/api/providers/oauth/sessions/{sid}").json()["ok"] is True

    wait_until(lambda: session["status"] != "pending", timeout=20.0)
    assert not added
    assert not Path(session["_login_dir"]).exists()


@pytest.mark.platforms("posix")
def test_a_failed_sign_in_reports_the_cli_and_leaves_no_folder(cli_app):
    client, name, added = cli_app
    sid = client.post(f"/api/providers/oauth/{name}/start", json={"account": "new"}).json()["session_id"]
    _wait(client, name, sid, lambda s: s.get("auth_url"))
    client.post(f"/api/providers/oauth/{name}/submit", json={"session_id": sid, "code": "fail"})
    done = _wait(client, name, sid, lambda s: s["status"] != "pending")

    from hermes_constants import get_hermes_home
    assert done["status"] == "error"
    assert done["error_message"] == "Login failed: the server said no."
    assert not added
    assert list((Path(get_hermes_home()) / "cli-logins" / name).iterdir()) == []


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("code", "message"), [
    ("fail", "Login failed: the server said no."),
    ("quiet", "The sign-in did not finish (exit code 3)."),
])
def test_a_failed_sign_in_waits_for_output_still_being_read(cli_app, monkeypatch, code, message):
    from hermes_cli.web_routers import oauth_cli_login

    client, name, _ = cli_app
    awaited = threading.Event()
    read_output = oauth_cli_login._read_output
    spawn = oauth_cli_login.spawn_context_thread

    def spawn_reader(*args, **kwargs):
        reader = spawn(*args, **kwargs)
        join = reader.join

        def joined(timeout=None):
            awaited.set()
            join(timeout)

        monkeypatch.setattr(reader, "join", joined)
        return reader

    def late_reader(sess):
        # Read nothing until the waiter waits for this thread, or has written the outcome without it.
        wait_until(lambda: awaited.is_set() or sess["status"] != "pending", timeout=20.0)
        read_output(sess)

    monkeypatch.setattr(oauth_cli_login, "spawn_context_thread", spawn_reader)
    monkeypatch.setattr(oauth_cli_login, "_read_output", late_reader)
    sid = client.post(f"/api/providers/oauth/{name}/start", json={"account": "new"}).json()["session_id"]
    client.post(f"/api/providers/oauth/{name}/submit", json={"session_id": sid, "code": code})
    done = _wait(client, name, sid, lambda s: s["status"] != "pending")
    assert (done["status"], done["error_message"]) == ("error", message)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("cancel", [False, True])
def test_a_helper_holding_the_output_open_does_not_keep_the_sign_in_pending(cli_app, monkeypatch, cancel):
    from hermes_cli.web_routers import oauth_cli_login
    from hermes_cli.web_server_oauth import _oauth_sessions, _oauth_sessions_lock

    client, name, _ = cli_app
    exited = threading.Event()
    release = oauth_cli_login.release_process_group_once_empty

    def after_exit(*args, **kwargs):
        released = release(*args, **kwargs)
        exited.set()
        return released

    monkeypatch.setattr(oauth_cli_login, "release_process_group_once_empty", after_exit)
    sid = client.post(f"/api/providers/oauth/{name}/start", json={"account": "new"}).json()["session_id"]
    with _oauth_sessions_lock:
        session = _oauth_sessions[sid]
    try:
        _wait(client, name, sid, lambda s: s.get("auth_url") and s.get("callback_url"))
        client.post(f"/api/providers/oauth/{name}/submit", json={"session_id": sid, "code": "linger"})
        assert exited.wait(timeout=20)
        # The app opens a page it is still offered after a short grace; this sign-in is already over.
        ended = _poll(client, name, sid)
        assert (ended["auth_url"], ended["callback_url"]) == (None, None)
        if cancel:
            assert client.delete(f"/api/providers/oauth/sessions/{sid}").json()["ok"] is True
        wait_until(lambda: session["status"] != "pending", timeout=20.0)
    finally:
        session["_proc"].stdin.close()  # the helper reads EOF and exits
    outcome = (session["status"], session.get("error_message"))
    assert outcome == (("cancelled", None) if cancel else ("error", "Login failed: the server said no."))


@pytest.mark.platforms("posix")
def test_signing_a_signed_out_account_in_again_puts_it_back_in_rotation(
    cli_app: tuple[TestClient, str, list[object]], tmp_path: Path,
) -> None:
    from agent.credential_pool.logins import ExternalLogins

    client, name, _ = cli_app
    folder = tmp_path / "work-login"
    folder.mkdir()
    logins = ExternalLogins(name)
    work = logins.add(f"dir:{folder}", label="work", kind="test", login_dir=str(folder))
    logins.sign_out(work.id, "synthetic sign-out")
    accounts = client.get(f"/api/providers/oauth/{name}/accounts").json()["accounts"]
    assert [(a["label"], a["state"], a["can_sign_in"]) for a in accounts] == [("work", "signed_out", True)]

    sid = client.post(f"/api/providers/oauth/{name}/start", json={"account": work.id}).json()["session_id"]
    _wait(client, name, sid, lambda s: s.get("auth_url"))
    client.post(f"/api/providers/oauth/{name}/submit", json={"session_id": sid, "code": "good#code"})
    assert _wait(client, name, sid, lambda s: s["status"] != "pending")["status"] == "approved"

    accounts = client.get(f"/api/providers/oauth/{name}/accounts").json()["accounts"]
    assert [(a["label"], a["state"]) for a in accounts] == [("work", "active")]
    assert (folder / "signed-in").read_text() == "good#code"


@pytest.mark.platforms("posix")
def test_a_stale_pinned_command_signs_in_with_the_cli_core_launches(cli_app, monkeypatch, tmp_path):
    # A pin that points at a file that is gone falls back to the profile's own command, as core's launch does.
    client, name, _ = cli_app
    monkeypatch.setattr(providers.get_provider_profile(name), "process_command_env_vars", ("TEST_CLI_LOGIN_COMMAND",))
    monkeypatch.setenv("TEST_CLI_LOGIN_COMMAND", str(tmp_path / "moved-away" / "cli"))
    card = next(p for p in client.get("/api/providers/oauth").json()["providers"] if p["id"] == name)
    assert "cli_missing" not in card
    started = client.post(f"/api/providers/oauth/{name}/start", json={}).json()
    assert started["flow"] == "cli_login"
    client.delete(f"/api/providers/oauth/sessions/{started['session_id']}")


def test_a_cli_that_is_not_installed_stops_setup_with_the_install_sentence(cli_app, monkeypatch, tmp_path):
    # The card carries the sentence, so the app stops at the pick and saves nothing; the sign-in refuses the same way.
    client, name, _ = cli_app
    monkeypatch.setattr(providers.get_provider_profile(name), "process_command", str(tmp_path / "not-installed"))
    card = next(p for p in client.get("/api/providers/oauth").json()["providers"] if p["id"] == name)
    assert card["cli_missing"].startswith("Test CLI needs the `")
    refused = client.post(f"/api/providers/oauth/{name}/start", json={})
    assert refused.status_code == 400 and refused.json()["detail"] == card["cli_missing"]


def test_a_cli_provider_reached_over_tcp_from_its_env_var_is_not_missing_its_cli(cli_app, monkeypatch, tmp_path, request):
    # An acp+tcp:// endpoint needs no local binary, however the endpoint is configured (here: base_url_env_var).
    client, _, _ = cli_app
    name = "test-cli-login-tcp-env"
    register_provider(ProviderProfile(
        name=name, display_name="TCP CLI", auth_type="external_process", base_url=f"process://{name}",
        base_url_env_var="TEST_CLI_ACP_URL", process_command=str(tmp_path / "not-installed"), login_args=("auth", "login")))
    request.addfinalizer(lambda: (
        providers._REGISTRY.pop(name, None),
        hermes_cli.auth.PROVIDER_REGISTRY.pop(name, None),
        hermes_cli.auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(name)))
    monkeypatch.setenv("TEST_CLI_ACP_URL", "acp+tcp://127.0.0.1:7777")
    card = next(p for p in client.get("/api/providers/oauth").json()["providers"] if p["id"] == name)
    assert "cli_missing" not in card


def test_an_added_account_is_the_row_for_its_folder_when_the_profile_login_joins_first(cli_app, tmp_path):
    # keep_profile_login: the handler pools the profile's own login (row #1) before the new account. The new
    # account's folder must stay on its own row, so removing the profile login never deletes it.
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool
    from hermes_cli.web_routers import oauth_cli_login

    _client, name, _ = cli_app
    own, fresh = str(tmp_path / "own-login"), str(tmp_path / "fresh-login")

    def handler(action, args):
        pool = load_pool(name)
        for rid, path, priority in (("own001", own, 0), ("new001", args.api_key, 1)):
            pool.add_entry(PooledCredential(
                provider=name, id=rid, label=rid, auth_type=AUTH_TYPE_OAUTH, priority=priority, source="manual:test",
                access_token=f"dir:{path}", base_url=f"process://{name}", extra={"login_dir": path}))
        return True

    profile = providers.get_provider_profile(name)
    assert profile is not None
    profile.auth_handler = handler
    assert oauth_cli_login._add_account(name, fresh) == {"status": "approved", "entry_id": "new001"}
    dirs = {e.id: (e.extra or {}).get("login_dir") for e in load_pool(name).entries()}
    assert dirs == {"own001": own, "new001": fresh}


def test_a_sign_in_url_split_across_reads_is_published_whole(cli_app):
    from hermes_cli.web_routers import oauth_cli_login

    read_fd, write_fd = os.pipe()

    class _Proc:
        stdout = os.fdopen(read_fd, "rb", buffering=0)

    sess = {"_proc": _Proc(), "_output": "", "_reply": None, "auth_url": None}
    reader = threading.Thread(target=oauth_cli_login._read_output, args=(sess,), daemon=True)
    reader.start()
    try:
        os.write(write_fd, b"visit:\nhttps://login.example.invalid/author")
        wait_until(lambda: isinstance(sess["_output"], str) and sess["_output"].endswith("author"), timeout=10.0)
        published_early = sess["auth_url"]
        os.write(write_fd, b"ize?state=s3cret\nPaste code here > ")
    finally:
        os.close(write_fd)
    reader.join(10)
    assert published_early is None
    assert sess["auth_url"] == "https://login.example.invalid/authorize?state=s3cret"


def test_simultaneous_account_starts_each_get_their_own_folder(cli_app):
    from hermes_cli.web_routers import oauth_cli_login

    _client, name, _ = cli_app
    prof = providers.get_provider_profile(name)
    count = 16
    barrier = threading.Barrier(count)
    made: list[str] = []
    errors: list[BaseException] = []

    def start():
        barrier.wait()
        try:
            folder, created = oauth_cli_login._target(prof, name, oauth_cli_login.NEW)
            assert created and folder is not None
            made.append(folder)
        except OSError as exc:
            errors.append(exc)

    threads = [threading.Thread(target=start) for _ in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert errors == [] and len(set(made)) == count


def test_a_removed_seeded_account_stays_removed(cli_app):
    # A row the provider seeds itself (an env token, an ambient login) comes back on the next pool load unless
    # its removal suppresses the source, as `hermes auth remove` does.
    from agent.credential_pool import load_pool

    client, name, _ = cli_app
    prof = providers.get_provider_profile(name)

    class _Seeding(ProviderProfile):
        def seed_pool_credentials(self, *, suppressed_sources, explicitly_configured):
            if "env:TEST_CLI_TOKEN" in suppressed_sources:
                return []
            return [{"source": "env:TEST_CLI_TOKEN", "access_token": "tok", "label": "from env"}]

        def remove_credential_source(self, source):
            return ((source,), ()) if source == "env:TEST_CLI_TOKEN" else None

    prof.__class__ = _Seeding
    seeded = [e.id for e in load_pool(name).entries()]
    assert len(seeded) == 1
    assert client.delete(f"/api/providers/oauth/{name}/accounts/{seeded[0]}").json()["ok"] is True
    assert load_pool(name).entries() == []
    assert client.get(f"/api/providers/oauth/{name}/accounts").json()["accounts"] == []
