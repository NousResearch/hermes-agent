"""setup.runtime_check names another provider only when the gateway would accept a turn on it now (#176266)."""
import asyncio
import base64
import json
import socket
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.session_readiness import readiness
from utils.urls import base_url_hostname

_KEY = "sk-or-v1-" + "a1b2c3d4" * 8
_DEEPSEEK = "sk-" + "d4c3b2a1" * 4
_DEAD_NOUS = {"access_token": "", "refresh_token": "",
              "last_auth_error": {"code": "invalid_grant", "relogin_required": True}}


def _codex(expires_in: float) -> dict:
    def part(value):
        return base64.urlsafe_b64encode(json.dumps(value).encode()).decode().rstrip("=")
    claims = {"exp": int(time.time() + expires_in), "https://api.openai.com/auth": {"chatgpt_account_id": "acct"}}
    return {"tokens": {"access_token": f"{part({'alg': 'none'})}.{part(claims)}.c2ln", "refresh_token": "rt"},
            "last_refresh": "2026-12-31T10:00:00Z", "auth_mode": "chatgpt"}


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: tmp_path / "user"))  # other tools' login files
    for name in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "NOUS_API_KEY", "DEEPSEEK_API_KEY", "HERMES_INFERENCE_PROVIDER",
                 "OPENAI_BASE_URL", "OPENROUTER_BASE_URL", "CUSTOM_BASE_URL", "DEEPSEEK_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    (home / "config.yaml").write_text("model:\n  provider: nous\n  default: hermes-5\n", encoding="utf-8")
    _store(home)
    return home


def _store(home, **providers):
    (home / "auth.json").write_text(json.dumps({
        "version": 1, "active_provider": "nous", "credential_pool": {},
        "providers": {"nous": _DEAD_NOUS, **providers}}), encoding="utf-8")


def _pool(home, **rows):
    store = json.loads((home / "auth.json").read_text(encoding="utf-8"))
    (home / "auth.json").write_text(json.dumps({**store, "credential_pool": rows}), encoding="utf-8")


def _row(token, **extra):
    return {"id": "one", "label": "mine", "auth_type": "api_key", "priority": 0, "source": "manual", "access_token": token, **extra}


def _refuse(_sock, _address):
    raise OSError("no network in this test")


@pytest.fixture
def check(home, monkeypatch):
    profile = str(home.resolve())
    authority = SimpleNamespace(profile_id=profile)
    actor = SimpleNamespace(capabilities={"session:create"}, profile_id=profile)
    dialled = []

    def refuse(_sock, address):
        dialled.append(address)
        raise OSError("no network in this test")

    def run(env=None, **params):
        if env is not None:
            (home / ".env").write_text(env, encoding="utf-8")
        with monkeypatch.context() as patch:
            patch.setattr(socket.socket, "connect", refuse)
            answer = asyncio.run(readiness(authority, actor, params, runtime=True))
        assert not dialled
        assert _KEY not in json.dumps(answer) and _DEEPSEEK not in json.dumps(answer)
        return answer
    return run


def test_a_dead_login_names_the_provider_that_still_works(check):
    answer = check(f"OPENROUTER_API_KEY={_KEY}\n")
    assert answer["ok"] is False
    assert (answer["provider"], answer["other_provider"], answer["other_provider_label"]) == (
        "nous", "openrouter", "OpenRouter")
    assert "other_provider" not in check(provider="nous")  # a check of one named provider stays about it


def test_a_removed_key_no_longer_counts_though_its_pool_row_is_still_there(check, home):
    from agent.credential_pool import load_pool
    (home / ".env").write_text(f"OPENROUTER_API_KEY={_KEY}\n", encoding="utf-8")
    assert load_pool("openrouter").select() is not None  # a turn ran on it: the row is saved
    assert json.loads((home / "auth.json").read_text(encoding="utf-8"))["credential_pool"]["openrouter"]
    assert "other_provider" not in check("")


def test_a_key_added_with_auth_add_counts_and_nothing_is_switched_to_it(check, home):
    from hermes_cli.auth_commands import auth_add_command
    auth_add_command(SimpleNamespace(provider="deepseek", auth_type="api-key", api_key=_DEEPSEEK, label="mine"))
    before = [(home / name).read_bytes() for name in ("config.yaml", "auth.json")]
    answer = check()
    assert (answer["ok"], answer["other_provider"]) == (False, "deepseek")
    assert [(home / name).read_bytes() for name in ("config.yaml", "auth.json")] == before


@pytest.mark.parametrize("env", ["", f"ELEVENLABS_API_KEY={_DEEPSEEK}\nVOICE_TOOLS_OPENAI_KEY={_DEEPSEEK}\n"])
def test_nous_alone_or_beside_speech_keys_still_leads_to_sign_in(check, env):
    assert "other_provider" not in check(env)


def test_a_sign_in_counts_only_while_it_can_be_used_without_renewing_it(check, home):
    _store(home, **{"openai-codex": _codex(864000)})
    assert check()["other_provider"] == "openai-codex"
    _store(home, **{"openai-codex": _codex(-3600)})
    assert "other_provider" not in check()


def test_a_provider_the_gateway_would_refuse_does_not_count(check, home):
    with (home / "config.yaml").open("a", encoding="utf-8") as config:
        config.write("providers:\n  deepseek:\n    enabled: false\n"
                     "  keyless:\n    base_url: http://127.0.0.1:9/v1\n")
    assert "other_provider" not in check(f"DEEPSEEK_API_KEY={_DEEPSEEK}\n")


@pytest.mark.parametrize("selection", ["model:\n  default: hermes-5\n", "model:\n  provider: auto\n",
                                       "model:\n  provider: nous\n", "HERMES_INFERENCE_PROVIDER"])
def test_the_failed_provider_is_named_however_it_was_selected(check, home, monkeypatch, selection):
    _pool(home, deepseek=[_row(_DEEPSEEK)])
    if selection.isupper():
        monkeypatch.setenv(selection, "nous")
        selection = "{}\n"
    (home / "config.yaml").write_text(selection, encoding="utf-8")
    answer = check()
    assert (answer["provider"], answer["other_provider"]) == ("nous", "deepseek")


def test_an_automatic_selection_with_no_dead_login_blames_nobody(check, home):
    _pool(home, deepseek=[_row(_DEEPSEEK)])
    (home / "config.yaml").write_text("model:\n  default: x\n", encoding="utf-8")
    store = json.loads((home / "auth.json").read_text(encoding="utf-8"))
    store["providers"]["nous"] = {"access_token": "", "refresh_token": ""}
    (home / "auth.json").write_text(json.dumps(store), encoding="utf-8")
    assert "other_provider" not in check()


@pytest.mark.parametrize("provider", ["minimax-oauth", "qwen-oauth"])
def test_an_expired_or_undated_stored_sign_in_never_counts(check, home, provider):
    for expires in (int((time.time() - 3600) * 1000), None):
        _pool(home, **{provider: [_row("opaque-token-" + "7" * 20, auth_type="oauth", expires_at_ms=expires)]})
        assert "other_provider" not in check()


def test_a_current_sign_in_hermes_stored_itself_counts(check, home):
    expires = datetime.fromtimestamp(time.time() + 864000, UTC).isoformat()
    _store(home, **{"minimax-oauth": {"access_token": "opaque-token-" + "7" * 20, "expires_at": expires,
                                      "inference_base_url": "https://api.minimax.io/anthropic"}})
    assert check()["other_provider"] == "minimax-oauth"


def test_another_tools_login_is_neither_read_nor_counted(check, home, tmp_path, monkeypatch):
    from agent import anthropic_credentials
    from hermes_cli import auth
    in_an_hour = int((time.time() + 3600) * 1000)
    (tmp_path / "user" / ".qwen").mkdir(parents=True)
    (tmp_path / "user" / ".qwen" / "oauth_creds.json").write_text(json.dumps(
        {"access_token": "qwen-cli-" + "8" * 20, "refresh_token": "r", "expiry_date": in_an_hour}), encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_TOKEN", "sk-ant-oat01-" + "6" * 30)  # Anthropic explicitly configured
    read = []
    monkeypatch.setattr(anthropic_credentials, "read_claude_code_credentials", lambda *_a, **_k: read.append("claude"))
    monkeypatch.setattr(auth, "resolve_qwen_runtime_credentials", lambda *_a, **_k: read.append("qwen") or {})
    assert "other_provider" not in check()
    assert not read


@pytest.mark.parametrize(("env", "config", "offered"), [
    ({"CUSTOM_BASE_URL": "https://api.openai.com/v1", "OPENAI_API_KEY": _DEEPSEEK}, "", "openai-api"),
    ({"OPENAI_API_KEY": _KEY}, "providers:\n  openrouter:\n    enabled: false\n", None),
    ({"DEEPSEEK_API_KEY": _DEEPSEEK, "DEEPSEEK_BASE_URL": "https://relay.example/v1"}, "", None),
    ({"DEEPSEEK_API_KEY": _DEEPSEEK},
     f"providers:\n  deepseek:\n    name: Lab Relay\n    base_url: https://relay.example/v1\n    api_key: {_DEEPSEEK}\n", None),
    ({}, f"providers:\n  lab:\n    base_url: https://lab.example/v1\n    api_key: {_DEEPSEEK}\n", None),
])
def test_only_a_providers_own_address_and_key_count(check, home, env, config, offered):
    with (home / "config.yaml").open("a", encoding="utf-8") as file:
        file.write(config)
    assert check("".join(f"{k}={v}\n" for k, v in env.items())).get("other_provider") == offered


@pytest.mark.parametrize("strategy", ["fill_first", "random", "round_robin", "least_used"])
@pytest.mark.parametrize(("second", "offered"), [
    ({"access_token": "sk-proj-" + "6" * 32}, "openai-api"),
    ({"access_token": _KEY}, None),
    ({"access_token": "sk-proj-" + "6" * 32, "base_url": "https://relay.example/v1"}, None),
])
def test_every_key_a_turn_may_pick_has_to_be_the_providers_own(check, home, strategy, second, offered):
    with (home / "config.yaml").open("a", encoding="utf-8") as file:
        file.write(f"credential_pool_strategies:\n  openai-api: {strategy}\n")
    own, other = _row("sk-proj-" + "5" * 32), {**_row(""), "id": "two", "label": "second", **second}
    for rows in ([own, other], [other, own]):
        _pool(home, **{"openai-api": [{**row, "priority": n} for n, row in enumerate(rows)]})
        assert {check().get("other_provider") for _ in range(4)} == {offered}


def test_a_second_key_from_the_environment_counts_too(check):
    assert "other_provider" not in check(
        f"OPENAI_API_KEY=sk-proj-{'5' * 32}\nOPENAI_API_KEY_2={_KEY}\n")


def test_a_sign_in_the_codex_app_server_would_replace_with_its_own_does_not_count(check, home):
    _store(home, **{"openai-codex": _codex(864000)})
    (home / "config.yaml").write_text("model:\n  provider: nous\n  openai_runtime: codex_app_server\n", encoding="utf-8")
    assert "other_provider" not in check()


def test_looking_for_another_provider_asks_no_local_server_for_its_model(home, monkeypatch):
    from hermes_cli import runtime_provider
    from hermes_cli.runtime_readiness import name_other_provider
    asked = []
    monkeypatch.setattr(runtime_provider, "_auto_detect_local_model", lambda url: asked.append(url) or "")
    (home / "config.yaml").write_text("model:\n  provider: nous\n  base_url: http://127.0.0.1:9/v1\n", encoding="utf-8")
    _pool(home, deepseek=[_row(_DEEPSEEK)])
    assert name_other_provider({"ok": False})["other_provider"] == "deepseek"
    assert not asked


_SECRET = {"openrouter": _KEY, "deepseek": _DEEPSEEK, "openai-api": "sk-proj-" + "5" * 32}
_HOST = {"openrouter": "openrouter.ai", "deepseek": "api.deepseek.com", "openai-api": "api.openai.com",
         "openai-codex": "chatgpt.com", "minimax-oauth": "api.minimax.io", "anthropic": "api.anthropic.com",
         "qwen-oauth": "portal.qwen.ai", "zai": "api.z.ai"}
_SIGN_INS = ("openai-codex", "minimax-oauth", "qwen-oauth")
_STATES = ("env", "stored", "expired", "no expiry", "benched", "expired before current", "own address", "openrouter key")
_SELECTIONS = ("pinned", "auto", "unset", "environment")


def _credential(name: str, state: str):
    """(env lines, pool rows) that put *name* in *state*, or None where that state does not exist for it."""
    signs_in = name in _SIGN_INS
    if state in (("env", "own address", "openrouter key") if signs_in else ("expired", "no expiry", "expired before current")):
        return None
    var = f"{name.removesuffix('-api').upper()}_API_KEY".replace("ZAI", "GLM")
    if not signs_in:
        key = _KEY if state == "openrouter key" else _SECRET.get(name, "key-" + "4" * 30)
        if state == "stored":
            return "", [_row(key)]
        if state == "benched":
            return "", [_row(key, last_status="exhausted", last_error_code=402, last_status_at=time.time())]
        address = f"{var.removesuffix('_API_KEY')}_BASE_URL=https://relay.example/v1\n" if state == "own address" else ""
        return f"{var}={key}\n{address}", []

    def sign_in(seconds, **extra):
        token = _codex(seconds)["tokens"]["access_token"] if name == "openai-codex" else f"opaque-{'3' * 24}{int(seconds)}"
        return _row(token, auth_type="oauth", expires_at_ms=int((time.time() + seconds) * 1000), **extra)
    if state == "no expiry":
        return "", [_row("opaque-" + "3" * 24, auth_type="oauth")]
    if state == "expired before current":
        return "", [sign_in(-3600), sign_in(864000, id="second", priority=1)]
    bench = {"last_status": "exhausted", "last_error_code": 402, "last_status_at": time.time()} if state == "benched" else {}
    return "", [sign_in(-3600 if state == "expired" else 864000, **bench)]


@pytest.mark.parametrize("selection", _SELECTIONS)
@pytest.mark.parametrize("state", _STATES)
def test_an_offered_provider_would_really_take_the_turn_with_its_own_address_and_key(
        check, home, monkeypatch, state, selection):
    from hermes_cli.runtime_provider import resolve_runtime_provider
    if selection == "environment":
        monkeypatch.setenv("HERMES_INFERENCE_PROVIDER", "nous")
    (home / "config.yaml").write_text(
        {"pinned": "model:\n  provider: nous\n", "auto": "model:\n  provider: auto\n"}.get(selection, "{}\n"), encoding="utf-8")
    offered = set()
    for name, host in _HOST.items():
        if (made := _credential(name, state)) is None:
            continue
        env, rows = made
        _pool(home, **({name: rows} if rows else {}))
        answer = check(env)
        if (other := answer.get("other_provider")) is None:
            continue
        offered.add(other)
        assert (answer["ok"], answer["provider"], other) == (False, "nous", name)
        own = {row["access_token"] for row in rows} | {line.split("=", 1)[1] for line in env.split()}
        with monkeypatch.context() as patch:
            patch.setattr(socket.socket, "connect", _refuse)
            turn = resolve_runtime_provider(requested=other)  # what the turn itself is built with
        assert (turn["provider"], base_url_hostname(turn["base_url"])) == (name, host)
        assert turn["api_key"] in own
        assert turn["api_key"].startswith("sk-or-") == (name == "openrouter")
    keys = {"openrouter", "deepseek", "openai-api"}
    # With a key in .env an automatic selection runs on it: nothing failed, so nothing is offered.
    automatic = selection in ("auto", "unset")
    assert offered == {"env": set() if automatic else keys, "openrouter key": set() if automatic else {"openrouter"},
                       "stored": (keys if not automatic else keys - {"openrouter"}) | {"openai-codex", "minimax-oauth"}}.get(state, set())
