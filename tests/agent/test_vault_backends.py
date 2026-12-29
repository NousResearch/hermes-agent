"""Invariants for external password-manager vault backends (1Password / Bitwarden).

Two contracts that must never regress:
1. A locked manager never prompts where nobody can answer (cron/headless) and never leaks a
   value: browser_vault_list reports it under ``locked``, browser_vault_fill refuses.
2. The unlock path hands the master password to the manager CLI through its documented
   non-interactive channel (bw: ``--passwordenv`` on the CHILD env only — never argv, never our
   process env), keeps just the session token in memory scoped to the profile, and a fill then
   routes by handle prefix through the real subprocess path. Locking forgets the token.
"""

from __future__ import annotations

import json
import os
import stat
from unittest.mock import patch

import pytest

from agent.vault_backends import unlock as unlock_mod
from agent.vault_backends.bitwarden import BitwardenLoginBackend

# A stand-in `bw` that mimics the three commands the backend uses and the real CLI's password contract
# (bw 2026.x rejects a piped password: "Master password is required"; it reads --passwordenv <VAR>).
# It records argv + stdin + the named env var so the test can prove where the master password travelled.
# (No env passthrough: the backend's allowlisted child env is part of what is under test.)
_FAKE_BW = r'''#!/usr/bin/env python3
import json, os, sys
log = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bw.log"), "a")
argv = sys.argv[1:]
stdin = sys.stdin.read() if not sys.stdin.isatty() else ""
pw_env = argv[argv.index("--passwordenv") + 1] if "--passwordenv" in argv else None
log.write(json.dumps({"argv": argv, "stdin": stdin, "BW_SESSION": os.environ.get("BW_SESSION"),
                      "pw": os.environ.get(pw_env) if pw_env else None}) + "\n")
if argv[:2] == ["unlock", "--raw"]:
    if pw_env is None:
        sys.stderr.write("Master password is required. Try again in interactive mode or provide a password file or environment variable.\n"); sys.exit(1)
    if os.environ.get(pw_env) != "correct horse":
        sys.stderr.write("Invalid master password.\n"); sys.exit(1)
    print("SESSION-TOKEN-123"); sys.exit(0)
if os.environ.get("BW_SESSION") != "SESSION-TOKEN-123":
    sys.stderr.write("Vault is locked.\n"); sys.exit(1)
if argv[:2] == ["list", "items"]:
    print(json.dumps([{"id": "abc", "type": 1, "name": "Example", "creationDate": "2026-01-01T00:00:00Z",
                       "login": {"username": "jane@example.com", "uris": [{"uri": "https://example.com/login"}]}},
                      {"id": "note", "type": 2, "name": "Secure note"}])); sys.exit(0)
if argv[:2] == ["get", "password"]:
    print("plain sentence nobody would flag 7"); sys.exit(0)
sys.exit(2)
'''


pytestmark = pytest.mark.platforms("posix")  # fake bw is a shebang script; the backend under test is host-agnostic


@pytest.fixture
def fake_bw(tmp_path, monkeypatch):
    exe = tmp_path / "bw"
    exe.write_text(_FAKE_BW, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "bw.log"  # the backend runs bw with an allowlisted env, so the fake logs beside itself
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    unlock_mod.lock()
    yield exe, log
    unlock_mod.lock()


def _enabled(exe):
    """The tool late-imports ``enabled_backends`` from the package facade; ``backend_for_handle`` reads
    the sibling's own binding — patch both so the fake is the only backend anywhere."""
    backend = BitwardenLoginBackend({"enabled": True, "binary_path": str(exe)})
    return patch("agent.vault_backends.base.enabled_backends", return_value=[backend]), backend


def test_locked_manager_is_reported_not_prompted_when_headless(fake_bw, monkeypatch):
    exe, log = fake_bw
    from tools.browser_vault_tool import browser_vault_fill, browser_vault_list

    patcher, backend = _enabled(exe)
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")  # headless: nobody can answer a prompt
    unlock_mod.set_unlock_prompt_callback(lambda *_: "correct horse")  # even a wired prompt must not fire
    try:
        with patcher, patch("agent.vault_backends.enabled_backends", return_value=[backend]):
            listed = json.loads(browser_vault_list())
            assert listed["items"] == []
            assert listed["locked"] == [{"backend": "bitwarden", "display_name": "Bitwarden",
                                         "unlock": "unavailable_in_this_session"}]
            filled = json.loads(browser_vault_fill("bw:abc", task_id="t"))
            assert filled["success"] is False and filled["error_type"] == "unlock_unavailable"
    finally:
        unlock_mod.set_unlock_prompt_callback(None)
    assert not log.exists(), "bw must not be invoked at all while locked in a headless session"
    assert not unlock_mod.is_unlocked("bitwarden")


def test_unlock_uses_vendor_passwordenv_contract_then_fill_routes_by_prefix(fake_bw):
    exe, log = fake_bw
    from tools.browser_vault_tool import browser_vault_fill, browser_vault_list

    patcher, backend = _enabled(exe)
    prompts = []

    def prompt(name, display):
        prompts.append((name, display))
        return "correct horse"

    unlock_mod.set_unlock_prompt_callback(prompt)
    try:
        with patcher, patch("agent.vault_backends.enabled_backends", return_value=[backend]), \
             patch("tools.browser_vault_tool._current_page_origin", return_value="https://example.com"), \
             patch("tools.browser_vault_tool._eval_js", return_value={"success": True, "result": json.dumps([
                 {"tag": "input", "type": "password", "name": "password", "id": "pw", "autocomplete": "current-password",
                  "visible": True}])}), \
             patch("tools.browser_vault_tool._eval_js_secret", side_effect=lambda task_id, expr: {
                 "success": True, "result": json.dumps(
                     {"landed": 1, "reverted": 0, "missing": []} if "reverted" in expr else {"filled": 1})}) as secret_eval:
            out = json.loads(browser_vault_fill("bw:abc", task_id="t"))
            out.pop("next")
            assert out == {"success": True, "filled_fields": 1, "backend": "bitwarden", "kind": "login",
                           "origin": "https://example.com", "identifier_filled": False}
            assert prompts == [("bitwarden", "Bitwarden")]
            # Now unlocked: listing exposes metadata only, never the password.
            listed = json.loads(browser_vault_list())
            assert listed["items"][0]["handle"] == "bw:abc"
            assert listed["items"][0]["identifier"] == "jane@example.com"
            assert "plain sentence nobody would flag 7" not in json.dumps(listed)
            # The password reached the fill script (and its read-back), never a listing.
            assert "plain sentence nobody would flag 7" in secret_eval.call_args_list[0].args[1]
    finally:
        unlock_mod.set_unlock_prompt_callback(None)

    calls = [json.loads(line) for line in log.read_text(encoding="utf-8-sig").splitlines()]
    unlock_calls = [c for c in calls if c["argv"][:2] == ["unlock", "--raw"]]
    assert len(unlock_calls) == 1 and unlock_calls[0]["pw"] == "correct horse" and unlock_calls[0]["stdin"] == ""
    assert all("correct horse" not in " ".join(c["argv"]) for c in calls), "master password must never be argv"
    assert all(c["BW_SESSION"] == "SESSION-TOKEN-123" for c in calls if c["argv"][0] != "unlock")
    assert "HERMES_BW_MASTER" not in os.environ, "master password env var is child-only"

    # Tokens are profile-scoped: another HERMES_HOME sees the manager locked and cannot lock ours.
    other = str(exe.parent / "other-profile")
    with patch.dict(os.environ, {"HERMES_HOME": other}):
        assert not backend.is_unlocked()
        unlock_mod.lock("bitwarden")
    assert backend.is_unlocked()

    unlock_mod.lock("bitwarden")
    assert not backend.is_unlocked()
    assert os.environ.get("BW_SESSION") is None, "session token must never touch the process env"


def test_lock_during_unlock_wins_and_only_the_owning_session_release_drops_a_token(fake_bw, monkeypatch):
    """A Lock acknowledged while `bw unlock` is still running must not be undone when the child returns;
    a session teardown releases only the tokens that session unlocked."""
    exe, _log = fake_bw
    patcher, backend = _enabled(exe)
    with patcher:
        # Lock races the in-flight unlock: the generation moved, so the late token is discarded.
        gen = unlock_mod.begin_unlock("bitwarden")
        unlock_mod.lock("bitwarden")
        assert unlock_mod.store_session_token("bitwarden", "LATE-TOKEN", gen) is False
        assert not backend.is_unlocked()

        unlock_mod.set_current_session_id("sess-A")
        backend.unlock("correct horse")
        assert backend.is_unlocked()
        unlock_mod.release_session("sess-B")  # an unrelated sibling session ends
        assert backend.is_unlocked()
        unlock_mod.release_session("sess-A")
        assert not backend.is_unlocked()
        unlock_mod.set_current_session_id(None)


@pytest.mark.parametrize("sealed", [True, False])
def test_npm_installed_bw_uses_hermes_node_in_place(tmp_path, monkeypatch, sealed):
    """Only the writable Hermes node can successfully run the npm wrapper in this fixture."""
    store, writable, user, npm = (tmp_path / name for name in ("WindowsApps", "writable", "user", "npm"))
    for directory, name, script in (
        (store, "node", "#!/bin/sh\necho 'Access is denied.' >&2\nexit 1\n"),
        (writable, "node", "#!/bin/sh\nprintf SESSION-TOKEN-123\n"),
        (user, "node", "#!/bin/sh\nexit 2\n"),
        (npm, "bw", "#!/usr/bin/env node\n"),
    ):
        directory.mkdir()
        (directory / name).write_text(script, encoding="utf-8")
        (directory / name).chmod(0o755)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setattr("pm.install._store_path_dirs", lambda: [str(store)])
    monkeypatch.setattr("pm.user_facing.applies", lambda: sealed)
    monkeypatch.setattr("pm.user_facing._sealed_dirs", lambda name: [str(store)] if name == "node" else [])
    monkeypatch.setattr("pm.user_facing._copy_dirs", lambda name: [str(writable)])
    rest = [str(npm), str(user), "/usr/bin", "/bin"]
    monkeypatch.setenv("PATH", os.pathsep.join([str(store), *rest]))
    unlock_mod.lock()
    backend = BitwardenLoginBackend()
    try:
        assert backend._env(None)["PATH"].split(os.pathsep) == [str(writable if sealed else store), *rest]
        if sealed:
            backend.unlock("correct horse")
            assert backend.is_unlocked()
        else:
            with pytest.raises(RuntimeError, match="Access is denied"):
                backend.unlock("correct horse")
    finally:
        unlock_mod.lock()


def test_bitwarden_multi_uri_item_binds_every_saved_web_origin():
    """A Bitwarden login with several URIs binds all of them (deduped, first stays
    primary); non-web URIs and URIs marked match=Never (5) never widen the fill set."""
    backend = BitwardenLoginBackend({"enabled": True})
    items_json = json.dumps([{
        "id": "multi", "type": 1, "name": "Amazon", "creationDate": "2026-01-01T00:00:00Z",
        "login": {"username": "jane@example.com", "uris": [
            {"uri": "https://amazon.co.uk/signin"},
            {"uri": "https://www.amazon.co.uk"},
            {"uri": "https://eu.account.amazon.com"},
            {"uri": "androidapp://com.amazon.shopping"},
            {"uri": "not a url"},
            {"uri": "https://never.amazon.co.uk", "match": 5},
        ]},
    }])
    with patch.object(BitwardenLoginBackend, "is_unlocked", return_value=True), \
         patch.object(backend, "_run", return_value=items_json):
        metas = backend.list_items()
    assert len(metas) == 1
    assert metas[0].origin == "https://amazon.co.uk"
    assert list(metas[0].allowed_origins) == ["https://amazon.co.uk", "https://www.amazon.co.uk",
                                              "https://eu.account.amazon.com"]


def test_onepassword_multi_url_item_binds_every_saved_web_origin():
    """A 1Password login with several websites binds all of them; the app URI is kept
    out of the fill set and a single-URL item is unchanged."""
    from agent.vault_backends.onepassword import OnePasswordLoginBackend, _all_origins, _web_origins

    backend = OnePasswordLoginBackend({"enabled": True})
    items_json = json.dumps([{
        "id": "multi", "title": "Amazon", "created_at": "2026-01-01T00:00:00Z",
        "additional_information": "jane@example.com",
        "urls": [{"href": "https://amazon.co.uk"}, {"href": "https://www.amazon.co.uk"},
                 {"href": "https://eu.account.amazon.com"}, {"href": "androidapp://com.amazon.shopping"},
                 {"href": "::not parseable::"}],
    }, {
        "id": "single", "title": "Shop", "created_at": "2026-01-01T00:00:00Z",
        "urls": [{"href": "https://shop.example.com"}],
    }])
    with patch.object(OnePasswordLoginBackend, "is_unlocked", return_value=True), \
         patch.object(backend, "_run", return_value=items_json):
        metas = {m.id: m for m in backend.list_items()}
    assert metas["op:multi"].origin == "https://amazon.co.uk"
    assert list(metas["op:multi"].allowed_origins) == ["https://amazon.co.uk", "https://www.amazon.co.uk",
                                                       "https://eu.account.amazon.com"]
    assert metas["op:single"].origin == "https://shop.example.com"
    assert list(metas["op:single"].allowed_origins) == ["https://shop.example.com"]
    # helpers: dedupe keeps first occurrence; app-only items keep their single origin
    assert _all_origins(["https://a.com/x", "https://a.com/y"]) == ["https://a.com"]
    assert _web_origins(["androidapp://com.x"]) == ("androidapp://com.x",)


def test_onepassword_backend_env_forwards_config_directory(monkeypatch):
    """Vault reads use the same explicit 1Password CLI config location."""
    from agent.vault_backends.onepassword import OnePasswordLoginBackend

    monkeypatch.setenv("OP_CONFIG_DIR", "/tmp/op-config")
    backend = OnePasswordLoginBackend({"enabled": True})

    assert backend._env(None)["OP_CONFIG_DIR"] == "/tmp/op-config"


# A stand-in `op` holding the real CLI's service-account rule: `item get` without a vault query exits 1
# with op's own message (op 2.32 checks this client-side, before it even decodes the token).
_FAKE_OP = r'''#!/usr/bin/env python3
import json, os, sys
argv = sys.argv[1:]
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "op.log"), "a") as log:
    log.write(json.dumps(argv) + "\n")
if argv[:2] == ["item", "list"]:
    print(json.dumps([{"id": i, "title": i, "vault": {"id": "vault-" + i[-1]},
                       "urls": [{"href": "https://example.com/login"}]} for i in ("item-a", "item-b", "item-c")])); sys.exit(0)
if argv[:2] == ["item", "get"]:
    if os.environ.get("OP_SERVICE_ACCOUNT_TOKEN") and "--vault" not in argv:
        sys.stderr.write("a vault query must be provided when this command is called by a service account\n"); sys.exit(1)
    if "item-c" in argv:  # a revoked/garbled token: op's own wording mentions a session
        sys.stderr.write("error initializing client: Validation: (failed to session.DecodeSACredentials)\n"); sys.exit(1)
    print("123456" if "--otp" in argv else "dummy-password"); sys.exit(0)
sys.exit(2)
'''


@pytest.fixture
def fake_op_service_account(tmp_path):
    from agent.vault_backends.onepassword import OnePasswordLoginBackend

    exe = tmp_path / "op"
    exe.write_text(_FAKE_OP, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    token = lambda name, default="": "dummy-sa-token" if name == "OP_SERVICE_ACCOUNT_TOKEN" else default
    with patch("agent.secret_scope.get_secret", side_effect=token):
        # a fresh backend per tool call, exactly as backend_for_handle builds one: nothing listed yet
        yield (lambda: OnePasswordLoginBackend({"binary_path": str(exe)})), tmp_path / "op.log"


def test_onepassword_service_account_reads_name_the_items_own_vault(fake_op_service_account):
    """#108335: a service account can list logins but every fill/OTP read failed because
    `op item get` never named a vault. Each read now carries the vault its listing reported."""
    new_backend, log = fake_op_service_account
    fill = new_backend()  # a fill: get_meta proves handle + origin, then the read reuses that listing
    assert fill.get_meta("op:item-b") is not None
    assert fill.resolve_password("op:item-b") == "dummy-password"
    assert new_backend().resolve_otp("op:item-a") == "123456"  # a code read on a fresh backend lists once
    calls = [a[:2] if a[:2] == ["item", "list"] else a for a in map(json.loads, log.read_text(encoding="utf-8-sig").splitlines())]
    assert calls == [["item", "list"], ["item", "get", "item-b", "--vault", "vault-b", "--fields", "label=password", "--reveal"],
                     ["item", "list"], ["item", "get", "item-a", "--vault", "vault-a", "--otp"]]


def test_onepassword_service_account_refusals_name_the_real_cause(fake_op_service_account):
    """A handle no listing returned is refused before any secret read, and a token op rejects
    surfaces op's error rather than an unlock prompt a service account can never satisfy."""
    new_backend, log = fake_op_service_account
    with pytest.raises(RuntimeError, match="not found"):
        new_backend().resolve_password("op:--help")
    assert new_backend().resolve_otp("op:ghost") is None
    assert all(json.loads(a)[:2] != ["item", "get"] for a in log.read_text(encoding="utf-8-sig").splitlines())
    with pytest.raises(RuntimeError, match="DecodeSACredentials"):
        new_backend().resolve_password("op:item-c")


# A stand-in `dcli` holding the release CLI's contract: locked vaults read the master password from
# DASHLANE_MASTER_PASSWORD (never a prompt here), non-interactive devices from
# DASHLANE_SERVICE_DEVICE_KEYS, `password --output json` prints the matching credentials.
_FAKE_DCLI = r'''#!/usr/bin/env python3
import json, os, sys
argv = sys.argv[1:]
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dcli.log"), "a") as log:
    log.write(json.dumps({"argv": argv, "master": os.environ.get("DASHLANE_MASTER_PASSWORD"),
                          "service": os.environ.get("DASHLANE_SERVICE_DEVICE_KEYS")}) + "\n")
if argv[:1] == ["status"]:
    print("Logged in: Yes"); print("Login: jane@example.com"); print("Locked: Yes"); sys.exit(0)
if os.environ.get("DASHLANE_SERVICE_DEVICE_KEYS") != "dls_device_access_payload":
    if os.environ.get("DASHLANE_MASTER_PASSWORD") != "correct horse":
        sys.stderr.write("error: mismatching signatures\n"); sys.exit(1)
if argv[:1] == ["card"]:
    cards = [
        {"id": "{CARD-1}", "type": "PAYMENT_TYPE_MASTERCARD", "cardNumberLastDigits": "4242",
         "cardNumber": "5555555555554444", "ownerName": "Jane Example", "expireMonth": "09",
         "expireYear": "2030", "securityCode": "123", "creationDatetime": "1700000000"},
    ]
    for arg in argv:
        if arg.startswith("id="):
            want = arg.split("=", 1)[1]
            cards = [c for c in cards if want in c["id"]]
    print(json.dumps(cards)); sys.exit(0)
if argv[:1] == ["password"]:
    items = [
        {"id": "abc", "title": "Example", "url": "https://example.com/login", "login": "jane",
         "email": "jane@example.com", "password": "plain sentence nobody would flag 7",
         "otpSecret": "***", "modificationDatetime": "1700000000"},
        {"id": "bare", "title": "Bare host", "url": "amazon.fr/signin", "login": "jane", "password": "***"},
        {"id": "nourl", "title": "No website", "url": "", "password": "***"},
    ]
    for arg in argv:
        if arg.startswith("id="):
            want = arg.split("=", 1)[1]
            items = [item for item in items if want in item["id"]]
    if "--field" in argv and argv[argv.index("--field") + 1] == "otp":
        if items and items[0]["id"] == "abc":
            print("123456"); sys.exit(0)
        sys.stderr.write("No credential found with OTP.\n"); sys.exit(1)
    print(json.dumps(items)); sys.exit(0)
sys.exit(2)
'''


@pytest.fixture
def fake_dcli(tmp_path, monkeypatch):
    exe = tmp_path / "dcli"
    exe.write_text(_FAKE_DCLI, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "dcli.log"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.delenv("DASHLANE_SERVICE_DEVICE_KEYS", raising=False)
    monkeypatch.delenv("DASHLANE_MASTER_PASSWORD", raising=False)
    unlock_mod.lock()
    yield exe, log
    unlock_mod.lock()


def _dashlane_calls(log):
    return [json.loads(line) for line in log.read_text(encoding="utf-8-sig").splitlines()]


def test_dashlane_unlock_uses_child_env_then_fill_routes_by_prefix(fake_dcli):
    """Unlock proves the master password through DASHLANE_MASTER_PASSWORD on the child env only,
    then a fill routes the dl: handle through list + id filter; the password never appears in a
    listing, an argv or Hermes' own environment."""
    from agent.vault_backends.dashlane import DashlaneLoginBackend
    from tools.browser_vault_tool import browser_vault_fill, browser_vault_list

    exe, log = fake_dcli
    backend = DashlaneLoginBackend({"enabled": True, "binary_path": str(exe)})
    prompts = []
    unlock_mod.set_unlock_prompt_callback(lambda name, display: prompts.append((name, display)) or "correct horse")
    try:
        with patch("agent.vault_backends.base.enabled_backends", return_value=[backend]), \
             patch("agent.vault_backends.enabled_backends", return_value=[backend]), \
             patch("tools.browser_vault_tool._current_page_origin", return_value="https://example.com"), \
             patch("tools.browser_vault_tool._eval_js", return_value={"success": True, "result": json.dumps([
                 {"tag": "input", "type": "password", "name": "password", "id": "pw",
                  "autocomplete": "current-password", "visible": True}])}), \
             patch("tools.browser_vault_tool._eval_js_secret", side_effect=lambda task_id, expr: {
                 "success": True, "result": json.dumps(
                     {"landed": 1, "reverted": 0, "missing": []} if "reverted" in expr else {"filled": 1})}) as secret_eval:
            out = json.loads(browser_vault_fill("dl:abc", task_id="t"))
            out.pop("next")
            assert out == {"success": True, "filled_fields": 1, "backend": "dashlane", "kind": "login",
                           "origin": "https://example.com", "identifier_filled": False}
            assert prompts == [("dashlane", "Dashlane")]
            listed = json.loads(browser_vault_list())
            by_handle = {item["handle"]: item for item in listed["items"]}
            assert sorted(by_handle) == ["dl:abc", "dl:bare", "dl:card:{CARD-1}"]
            assert by_handle["dl:abc"]["identifier"] == "jane@example.com"
            assert by_handle["dl:abc"]["two_factor"] == "automatic"
            assert by_handle["dl:bare"]["origin"] == "https://amazon.fr"
            assert by_handle["dl:card:{CARD-1}"]["kind"] == "payment"
            assert by_handle["dl:card:{CARD-1}"]["available"] is False  # no bound origin yet
            assert "two_factor" not in by_handle["dl:card:{CARD-1}"]
            assert "plain sentence nobody would flag 7" not in json.dumps(listed)
            assert "plain sentence nobody would flag 7" in secret_eval.call_args_list[0].args[1]
    finally:
        unlock_mod.set_unlock_prompt_callback(None)

    calls = _dashlane_calls(log)
    assert calls[0]["argv"][:1] == ["status"]  # login proven before asking dcli for secrets
    unlock_calls = [c for c in calls if c["argv"][:3] == ["password", "--output", "json"]]
    assert unlock_calls and all(c["master"] == "correct horse" for c in unlock_calls)
    assert all("correct horse" not in " ".join(c["argv"]) for c in calls), "master password must never be argv"
    assert "DASHLANE_MASTER_PASSWORD" not in os.environ, "master password env var is child-only"
    assert "DASHLANE_SERVICE_DEVICE_KEYS" not in os.environ


def test_dashlane_unlock_rejects_wrong_master_password_without_unlocking(fake_dcli):
    from agent.vault_backends.dashlane import DashlaneLoginBackend

    exe, log = fake_dcli
    backend = DashlaneLoginBackend({"enabled": True, "binary_path": str(exe)})
    with pytest.raises(RuntimeError, match="Dashlane unlock failed: .*mismatching signatures"):
        backend.unlock("wrong horse")
    assert not backend.is_unlocked()
    assert all(c["master"] != "correct horse" for c in _dashlane_calls(log))


def test_dashlane_not_logged_in_is_reported_before_any_secret_read(fake_dcli, monkeypatch):
    from agent.vault_backends.dashlane import DashlaneLoginBackend

    exe, _log = fake_dcli
    backend = DashlaneLoginBackend({"enabled": True, "binary_path": str(exe)})
    monkeypatch.setattr(backend, "_logged_in", lambda: False)
    with pytest.raises(RuntimeError, match="not logged in"):
        backend.unlock("correct horse")
    assert not backend.is_unlocked()


def test_dashlane_resolves_password_and_otp_by_handle(fake_dcli):
    from agent.vault_backends.dashlane import DashlaneLoginBackend

    exe, _log = fake_dcli
    backend = DashlaneLoginBackend({"enabled": True, "binary_path": str(exe)})
    backend.unlock("correct horse")
    metas = {m.id: m for m in backend.list_items()}
    assert metas["dl:abc"].origin == "https://example.com"
    assert list(metas["dl:abc"].allowed_origins) == ["https://example.com"]
    assert metas["dl:abc"].has_otp is True
    assert metas["dl:bare"].has_otp is False
    assert backend.resolve_password("dl:abc") == "plain sentence nobody would flag 7"
    assert backend.resolve_otp("dl:abc") == "123456"
    assert backend.resolve_otp("dl:bare") is None  # no OTP seed stored
    with pytest.raises(RuntimeError, match="not found"):
        backend.resolve_password("dl:ghost")


def test_dashlane_service_device_keys_skip_unlock(fake_dcli):
    """A non-interactive device (dcli devices register) needs no prompt, like a 1Password service account."""
    from agent.vault_backends.dashlane import DashlaneLoginBackend

    exe, log = fake_dcli
    with patch("agent.secret_scope.get_secret",
               side_effect=lambda name, default="": "dls_device_access_payload"
               if name == "DASHLANE_SERVICE_DEVICE_KEYS" else default):
        backend = DashlaneLoginBackend({"enabled": True, "binary_path": str(exe)})
    assert backend.is_unlocked()
    assert [m.id for m in backend.list_items()] == ["dl:abc", "dl:bare", "dl:card:{CARD-1}"]
    calls = _dashlane_calls(log)
    assert calls and all(c["service"] == "dls_device_access_payload" for c in calls)
    assert all(c["master"] is None for c in calls)


def test_dashlane_origin_accepts_bare_host_and_skips_junk():
    from agent.vault_backends.dashlane import _origins, _web_origins

    assert _origins(["amazon.fr/signin"]) == ["https://amazon.fr"]
    assert _origins(["https://www.amazon.co.uk/path", "amazon.fr/signin"]) == [
        "https://www.amazon.co.uk", "https://amazon.fr"]
    assert _origins(["not a url"]) == []
    assert _origins([""]) == []
    assert _web_origins(["androidapp://com.amazon.shopping"]) == ("androidapp://com.amazon.shopping",)


def test_dashlane_json_payload_tolerates_leading_log_lines():
    from agent.vault_backends.dashlane import _json_payload

    assert _json_payload('[{"id": "a"}]') == [{"id": "a"}]
    assert _json_payload('warn: Unable to reach OS keychain\n[{"id": "a"}]') == [{"id": "a"}]
    assert _json_payload("") == []
    with pytest.raises(RuntimeError, match="invalid JSON"):
        _json_payload("not json")


def test_dashlane_lists_cards_as_payment_items_with_configured_origins(fake_dcli):
    from agent.vault_backends.dashlane import DashlaneLoginBackend

    exe, _log = fake_dcli
    backend = DashlaneLoginBackend({"enabled": True, "binary_path": str(exe)})
    backend.unlock("correct horse")
    card = next(m for m in backend.list_items() if m.kind == "payment")
    assert card.id == "dl:card:{CARD-1}" and card.label == "Mastercard ••••4242"
    assert card.origin is None and card.allowed_origins == ()

    bound = DashlaneLoginBackend({"enabled": True, "binary_path": str(exe),
                                  "card_origins": {"4242": "https://shop.test/cart",
                                                   "CARD-1": ["https://other.test", "not a url"]}})
    bound.unlock("correct horse")
    card = next(m for m in bound.list_items() if m.kind == "payment")
    # An explicit card id wins as the primary origin over a last-4 key; the rest still widen the set.
    assert card.origin == "https://other.test"
    assert list(card.allowed_origins) == ["https://other.test", "https://shop.test"]

    int_key = DashlaneLoginBackend({"enabled": True, "binary_path": str(exe),
                                    "card_origins": {4242: "https://int-key.test"}})
    int_key.unlock("correct horse")
    card = next(m for m in int_key.list_items() if m.kind == "payment")
    assert card.origin == "https://int-key.test"


def test_dashlane_card_secret_maps_to_hermes_payment_fields(fake_dcli):
    from agent.vault_backends.dashlane import DashlaneLoginBackend

    exe, _log = fake_dcli
    backend = DashlaneLoginBackend({"enabled": True, "binary_path": str(exe)})
    backend.unlock("correct horse")
    assert backend.resolve_secret("dl:card:{CARD-1}") == {
        "card_number": "5555555555554444", "cardholder_name": "Jane Example",
        "exp_month": "09", "exp_year": "2030", "cvc": "123"}
    with pytest.raises(RuntimeError, match="not found"):
        backend.resolve_secret("dl:card:{NOPE}")


def test_dashlane_unpatched_cli_lists_logins_only(fake_dcli):
    """A stock dcli (no `card` command) must not break the login listing."""
    from agent.vault_backends.dashlane import DashlaneLoginBackend

    exe, _log = fake_dcli
    backend = DashlaneLoginBackend({"enabled": True, "binary_path": str(exe)})
    backend.unlock("correct horse")
    real_run = backend._run

    def run(*args):
        if args[:1] == ("card",):
            raise RuntimeError("dcli failed: error: unknown command 'card'")
        return real_run(*args)

    with patch.object(backend, "_run", side_effect=run):
        assert [m.id for m in backend.list_items()] == ["dl:abc", "dl:bare"]


def test_dashlane_card_fill_requires_bound_origin_and_confirmation(fake_dcli):
    """A Dashlane card is filled only on its configured origin and after the payment confirmation;
    the card values reach the guarded JS write, never the tool result."""
    from agent import redact
    from agent.vault_backends.dashlane import DashlaneLoginBackend
    from tools import browser_vault_tool

    exe, _log = fake_dcli
    backend = DashlaneLoginBackend({"enabled": True, "binary_path": str(exe),
                                    "card_origins": {"4242": ["https://shop.test"]}})
    backend.unlock("correct horse")
    controls = [
        {"autocomplete": "cc-number", "index": 0, "type": "text"},
        {"label": "Expiry (MM/YY)", "index": 1, "type": "text"},
        {"label": "CVC", "index": 2, "type": "text"},
    ]
    secret_exprs = []

    def fake_eval(task_id, expression):
        return {"success": True, "result": json.dumps(controls)}

    def fake_eval_secret(task_id, expression):
        secret_exprs.append(expression)
        if "reverted" in expression:
            return {"success": True, "result": json.dumps({"landed": 3, "reverted": 0, "missing": []})}
        return {"success": True, "result": json.dumps({"filled": 3})}

    def fill(consent, origin="https://shop.test"):
        with patch("agent.vault_backends.base.enabled_backends", return_value=[backend]), \
             patch("agent.vault_backends.enabled_backends", return_value=[backend]), \
             patch.object(browser_vault_tool, "_current_page_origin", return_value=origin), \
             patch.object(browser_vault_tool, "_eval_js", side_effect=fake_eval), \
             patch.object(browser_vault_tool, "_eval_js_secret", side_effect=fake_eval_secret), \
             patch("approval.prompt.request_elicitation_consent", return_value=consent):
            return json.loads(browser_vault_tool.browser_vault_fill("dl:card:{CARD-1}"))

    try:
        wrong_site = fill("accept", origin="https://evil.test")
        assert wrong_site["success"] is False and wrong_site["error_type"] == "origin_mismatch"
        assert secret_exprs == []

        declined = fill("decline")
        assert declined["success"] is False and declined["error_type"] == "payment_declined"
        assert secret_exprs == []

        out = fill("accept")
        assert out["success"] is True and out["kind"] == "payment" and out["origin"] == "https://shop.test"
        assert out["fields"] == ["cc-csc", "cc-exp", "cc-number"]
        assert "5555555555554444" not in json.dumps(out) and "123" not in json.dumps(out)
        assert "5555555555554444" in secret_exprs[0] and "09/30" in secret_exprs[0]
        assert "5555555555554444" not in redact.redact_sensitive_text("dom says 5555555555554444")
    finally:
        redact.clear_vault_redaction_values()


def test_dashlane_detection_looks_for_dcli_on_path(monkeypatch):
    from agent.vault_backends import base

    with patch.object(base, "_cfg", return_value={}), \
         patch("shutil.which", side_effect=lambda name: "/usr/bin/dcli" if name == "dcli" else None):
        assert base.is_installed("dashlane") is True
        assert base.is_installed("bitwarden") is False
    with patch.object(base, "_cfg", return_value={"dashlane": {"binary_path": "/opt/dcli"}}), \
         patch("pathlib.Path.is_file", return_value=True):
        assert base.is_installed("dashlane") is True
