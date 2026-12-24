"""Tests for auth subcommands backed by the credential pool."""

from __future__ import annotations

import base64
import json
import re
import sys
import time
from unittest.mock import patch

import pytest
import hermes_yaml as yaml


def _write_auth_store(tmp_path, payload: dict) -> None:
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_groq_provider_config(
    tmp_path, *, provider_key="groq", name="Groq", base_url=None
) -> None:
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "providers": {
                    provider_key: {
                        "name": name,
                        "base_url": base_url or "https://api.groq.com/openai/v1",
                        "key_env": "GROQ_API_KEY",
                        "discover_models": True,
                    }
                }
            }
        ),
        encoding="utf-8",
    )


def _jwt_with_email(email: str) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"RS256","typ":"JWT"}').rstrip(b"=").decode()
    payload = base64.urlsafe_b64encode(
        json.dumps({"email": email}).encode()
    ).rstrip(b"=").decode()
    return f"{header}.{payload}.signature"


def _codex_pool_only_store(*, exhausted: bool = False) -> dict:
    entry = {
        "id": "codex-1",
        "label": "codex@example.com",
        "auth_type": "oauth",
        "priority": 0,
        "source": "manual:device_code",
        "access_token": _jwt_with_email("codex@example.com"),
        "refresh_token": "refresh-token",
        "base_url": "https://chatgpt.com/backend-api/codex",
        "last_refresh": "2026-06-15T10:00:00Z",
    }
    if exhausted:
        entry.update(
            {
                "last_status": "exhausted",
                "last_status_at": time.time(),
                "last_error_code": 429,
                "last_error_reason": "usage_limit_reached",
                "last_error_message": "The usage limit has been reached",
                "last_error_reset_at": time.time() + 3600,
            }
        )
    return {
        "version": 1,
        "active_provider": "openai-codex",
        "providers": {},
        "credential_pool": {"openai-codex": [entry]},
    }


@pytest.fixture(autouse=True)
def _clear_provider_env(monkeypatch):
    for key in (
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)


def test_auth_add_api_key_persists_manual_entry(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    _write_auth_store(tmp_path, {"version": 1, "providers": {}})

    from hermes_cli.auth_commands import auth_add_command

    class _Args:
        provider = "openrouter"
        auth_type = "api-key"
        api_key = "sk-or-manual"
        label = "personal"

    auth_add_command(_Args())

    payload = json.loads((tmp_path / "hermes" / "auth.json").read_text(encoding="utf-8-sig"))
    entries = payload["credential_pool"]["openrouter"]
    entry = next(item for item in entries if item["source"] == "manual")
    assert entry["label"] == "personal"
    assert entry["auth_type"] == "api_key"
    assert entry["source"] == "manual"
    assert entry["access_token"] == "sk-or-manual"


def test_auth_add_with_a_closed_stdin_exits_cleanly_and_saves_nothing(tmp_path, monkeypatch):
    """No answer at the key prompt (``< /dev/null``, Ctrl-D) is the designed exit, not a traceback (#136736)."""
    import io

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    _write_auth_store(tmp_path, {"version": 1, "providers": {}})
    monkeypatch.setattr("sys.stdin", io.StringIO(""))

    def _closed_stdin_getpass(prompt):
        raise EOFError  # what getpass raises when stdin is exhausted

    monkeypatch.setattr("getpass.getpass", _closed_stdin_getpass)
    from types import SimpleNamespace
    from hermes_cli.auth_commands import auth_add_command

    with pytest.raises(SystemExit, match="No API key provided"):
        auth_add_command(SimpleNamespace(provider="openrouter", auth_type="api-key", api_key=None, label=None))

    payload = json.loads((tmp_path / "hermes" / "auth.json").read_text(encoding="utf-8-sig"))
    assert not payload.get("credential_pool", {}).get("openrouter")


def test_auth_add_migrates_legacy_prefixed_key_for_configured_provider(
    tmp_path, monkeypatch
):
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    _write_auth_store(
        tmp_path,
        {
            "version": 1,
            "providers": {},
            "credential_pool": {
                "custom:groq": [
                    {
                        "id": "legacy-key",
                        "label": "legacy",
                        "auth_type": "api_key",
                        "priority": 0,
                        "source": "manual",
                        "access_token": "gsk-legacy",
                    }
                ]
            },
        },
    )
    _write_groq_provider_config(tmp_path)

    from hermes_cli.auth_commands import auth_add_command

    class _Args:
        provider = "groq"
        auth_type = "api-key"
        api_key = "gsk-new"
        label = "new"

    auth_add_command(_Args())

    payload = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8-sig"))
    assert "custom:groq" not in payload["credential_pool"]
    assert {
        entry["access_token"] for entry in payload["credential_pool"]["groq"]
    } == {"gsk-legacy", "gsk-new"}


def test_auth_add_migrates_display_name_derived_legacy_pool_key(
    tmp_path, monkeypatch
):
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    _write_auth_store(
        tmp_path,
        {
            "version": 1,
            "providers": {},
            "credential_pool": {
                "custom:groq": [
                    {
                        "id": "legacy-key",
                        "label": "legacy",
                        "auth_type": "api_key",
                        "priority": 0,
                        "source": "manual",
                        "access_token": "gsk-legacy",
                    }
                ]
            },
        },
    )
    _write_groq_provider_config(tmp_path, provider_key="groq-cloud", name="Groq")

    from hermes_cli.auth_commands import auth_add_command

    class _Args:
        provider = "groq-cloud"
        auth_type = "api-key"
        api_key = "gsk-new"
        label = "new"

    with patch("hermes_cli.models.clear_provider_models_cache"):
        auth_add_command(_Args())

    payload = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8-sig"))
    assert "custom:groq" not in payload["credential_pool"]
    assert {
        entry["access_token"]
        for entry in payload["credential_pool"]["groq-cloud"]
    } == {"gsk-legacy", "gsk-new"}


def test_auth_add_non_registry_configured_provider_preserves_endpoint(
    tmp_path, monkeypatch
):
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    _write_auth_store(tmp_path, {"version": 1, "providers": {}})
    _write_groq_provider_config(
        tmp_path,
        provider_key="private-groq",
        base_url="https://private.example/v1",
    )

    from hermes_cli.auth_commands import auth_add_command

    auth_add_command(
        type(
            "Args",
            (),
            {
                "provider": "private-groq",
                "auth_type": "api-key",
                "api_key": "private-key",
                "label": "private",
            },
        )()
    )

    payload = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8-sig"))
    entry = payload["credential_pool"]["private-groq"][0]
    assert entry["base_url"] == "https://private.example/v1"


def test_auth_list_includes_non_registry_configured_provider(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    _write_groq_provider_config(tmp_path, provider_key="private-groq")
    _write_auth_store(
        tmp_path,
        {
            "version": 1,
            "providers": {},
            "credential_pool": {
                "private-groq": [
                    {
                        "id": "private-key",
                        "label": "private",
                        "auth_type": "api_key",
                        "priority": 0,
                        "source": "manual",
                        "access_token": "secret",
                    }
                ]
            },
        },
    )

    from hermes_cli.auth_commands import auth_list_command

    auth_list_command(type("Args", (), {"provider": None})())

    assert "private-groq" in capsys.readouterr().out


def _codex_pool_with_model_cooldowns(tmp_path, monkeypatch, cooldowns: dict) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    now = time.time()
    _write_auth_store(
        tmp_path,
        {
            "version": 1,
            "providers": {},
            "credential_pool": {
                "openai-codex": [
                    {
                        "id": "acct1",
                        "label": "work",
                        "auth_type": "oauth",
                        "priority": 0,
                        "source": "manual:device_code",
                        "access_token": "tok-a",
                        "refresh_token": "rt-a",
                        "base_url": "https://chatgpt.com/backend-api/codex",
                        "model_cooldowns": {m: now + offset for m, offset in cooldowns.items()},
                    }
                ]
            },
        },
    )


def test_auth_list_shows_the_model_cooldowns_that_refuse_a_credential(tmp_path, monkeypatch, capsys):
    """A model-scoped cooldown leaves ``last_status`` alone, so the row used to look healthy while
    selection refused the credential for that model, for a year in the Codex entitlement case. The
    oracle is the pool itself: every model the list says is cooling down is a model ``select``
    refuses, and the model it does not mention is still served."""
    _codex_pool_with_model_cooldowns(
        tmp_path, monkeypatch, {"gpt-5.6-sol": 365 * 86400, "gpt-5.5": 3 * 3600 + 120})

    from agent.credential_pool import load_pool
    from hermes_cli.auth_commands import auth_list_command

    auth_list_command(type("Args", (), {"provider": "openai-codex"})())
    out = capsys.readouterr().out

    shown = [line.split("cooling down for ", 1)[1].split(" (", 1)[0]
             for line in out.splitlines() if "cooling down for " in line]
    assert shown == ["gpt-5.5", "gpt-5.6-sol"]  # soonest first
    # Days-scale, not a fixed figure: the time shown is whatever the pool holds after loading, and
    # pending work bounds entitlement cooldowns (#119652 brings this one down to 2d on a sole credential).
    assert re.search(r"cooling down for gpt-5\.6-sol \(\d+d \d+h left\)", out), out
    assert "`hermes auth reset openai-codex` clears them now" in out

    pool = load_pool("openai-codex")
    assert [pool.select(model=model) for model in shown] == [None, None]
    assert pool.select(model="gpt-5.4") is not None


def test_auth_list_is_unchanged_without_an_active_model_cooldown(tmp_path, monkeypatch, capsys):
    """Control: an expired cooldown is not a cooldown, so the row and the provider block print
    exactly as before, with no reset hint."""
    _codex_pool_with_model_cooldowns(tmp_path, monkeypatch, {"gpt-5.6-sol": -60})

    from hermes_cli.auth_commands import auth_list_command

    auth_list_command(type("Args", (), {"provider": "openai-codex"})())
    out = capsys.readouterr().out

    assert "cooling down" not in out
    assert "hermes auth reset" not in out
    assert "#1  work" in out


def test_interactive_auth_add_normalizes_display_name_to_provider_key(
    tmp_path, monkeypatch
):
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    _write_auth_store(tmp_path, {"version": 1, "providers": {}})
    _write_groq_provider_config(
        tmp_path, provider_key="groq-cloud", name="Groq Enterprise"
    )

    from hermes_cli import auth_commands

    answers = iter(["Groq Enterprise", "primary"])
    monkeypatch.setattr(auth_commands, "line_input", lambda _prompt: next(answers))
    monkeypatch.setattr(auth_commands, "masked_secret_prompt", lambda _prompt: "gsk-test")

    auth_commands._interactive_add()

    payload = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8-sig"))
    assert "custom:groq-enterprise" not in payload["credential_pool"]
    assert payload["credential_pool"]["groq-cloud"][0]["access_token"] == "gsk-test"


def test_auth_add_explicit_custom_provider_keeps_prefixed_pool_key(
    tmp_path, monkeypatch
):
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    _write_auth_store(tmp_path, {"version": 1, "providers": {}})
    _write_groq_provider_config(
        tmp_path,
        name="Groq Proxy",
        base_url="https://proxy.example/v1",
    )

    from hermes_cli.auth_commands import auth_add_command

    class _Args:
        provider = "custom:groq"
        auth_type = "api-key"
        api_key = "proxy-key"
        label = "proxy"

    auth_add_command(_Args())

    payload = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8-sig"))
    assert "custom:groq" in payload["credential_pool"]
    assert "groq" not in payload["credential_pool"]


@pytest.mark.parametrize("ending, first_line", [
    ("expired", "Could not sign in. Run `hermes auth add nous` to try again"),
    ("refused", "The sign-in code was not accepted by the server."),
])
def test_auth_add_nous_sign_in_that_ends_unapproved_exits_with_guidance_not_a_traceback(
        tmp_path, monkeypatch, ending, first_line):
    """The device flow's own endings are a TimeoutError (code ran out) and a RuntimeError (portal
    refused the code), not AuthError: both are outcomes the user is told about, never a crash."""
    import types

    from hermes_cli.auth_commands import auth_add_command
    from hermes_cli.auth_error_copy import DeviceCodeExpired, device_flow_error

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    _write_auth_store(tmp_path, {"version": 1, "providers": {}})
    endings = {"expired": DeviceCodeExpired("Timed out waiting for device authorization."),
               "refused": device_flow_error("invalid_grant", "Invalid device code")}

    def login(**_kwargs):
        raise endings[ending]

    monkeypatch.setattr("hermes_cli.auth._nous_device_code_login", login)
    args = types.SimpleNamespace(provider="nous", auth_type="oauth", api_key=None, label=None, portal_url=None,
                                 inference_url=None, client_id=None, scope=None, no_browser=True, timeout=None,
                                 insecure=False, ca_bundle=None)

    with pytest.raises(SystemExit) as exited:
        auth_add_command(args)

    assert str(exited.value.code).startswith(first_line)


def test_auth_add_nous_oauth_persists_pool_entry(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    _write_auth_store(tmp_path, {"version": 1, "providers": {}})
    token = _jwt_with_email("nous@example.com")
    monkeypatch.setattr(
        "hermes_cli.auth._nous_device_code_login",
        lambda **kwargs: {
            "portal_base_url": "https://portal.example.com",
            "inference_base_url": "https://inference.example.com/v1",
            "client_id": "hermes-cli",
            "scope": "inference:invoke",
            "token_type": "Bearer",
            "access_token": token,
            "refresh_token": "refresh-token",
            "obtained_at": "2026-03-23T10:00:00+00:00",
            "expires_at": "2026-03-23T11:00:00+00:00",
            "expires_in": 3600,
            "agent_key": token,
            "agent_key_id": None,
            "agent_key_expires_at": "2026-03-23T10:30:00+00:00",
            "agent_key_expires_in": 1800,
            "agent_key_reused": False,
            "agent_key_obtained_at": "2026-03-23T10:00:10+00:00",
            "tls": {"insecure": False, "ca_bundle": None},
        },
    )

    from hermes_cli.auth_commands import auth_add_command

    class _Args:
        provider = "nous"
        auth_type = "oauth"
        api_key = None
        label = None
        portal_url = None
        inference_url = None
        client_id = None
        scope = None
        no_browser = False
        timeout = None
        insecure = False
        ca_bundle = None

    auth_add_command(_Args())

    payload = json.loads((tmp_path / "hermes" / "auth.json").read_text(encoding="utf-8-sig"))

    # Pool has exactly one canonical `device_code` entry — not a duplicate
    # pair of `manual:device_code` + `device_code` (the latter would be
    # materialised by _seed_from_singletons on every load_pool).
    entries = payload["credential_pool"]["nous"]
    device_code_entries = [
        item for item in entries if item["source"] == "device_code"
    ]
    assert len(device_code_entries) == 1, entries
    assert not any(item["source"] == "manual:device_code" for item in entries)
    entry = device_code_entries[0]
    assert entry["source"] == "device_code"
    assert entry["agent_key"] == token
    assert entry["portal_base_url"] == "https://portal.example.com"

    # `hermes auth add nous` must also populate providers.nous so the
    # 401-recovery path (resolve_nous_runtime_credentials) can refresh an
    # invoke JWT when the token expires. If this mirror is missing, recovery
    # raises "Hermes is not logged into Nous Portal" and the agent dies.
    singleton = payload["providers"]["nous"]
    assert singleton["access_token"] == token
    assert singleton["refresh_token"] == "refresh-token"
    assert singleton["agent_key"] == token
    assert singleton["portal_base_url"] == "https://portal.example.com"
    assert singleton["inference_base_url"] == "https://inference.example.com/v1"


def test_auth_add_nous_oauth_honors_custom_label(tmp_path, monkeypatch):
    """`hermes auth add nous --type oauth --label <name>` must preserve the
    custom label end-to-end — it was silently dropped in the first cut of the
    persist_nous_credentials helper because `--label` wasn't threaded through.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    _write_auth_store(tmp_path, {"version": 1, "providers": {}})
    token = _jwt_with_email("nous@example.com")
    monkeypatch.setattr(
        "hermes_cli.auth._nous_device_code_login",
        lambda **kwargs: {
            "portal_base_url": "https://portal.example.com",
            "inference_base_url": "https://inference.example.com/v1",
            "client_id": "hermes-cli",
            "scope": "inference:invoke",
            "token_type": "Bearer",
            "access_token": token,
            "refresh_token": "refresh-token",
            "obtained_at": "2026-03-23T10:00:00+00:00",
            "expires_at": "2026-03-23T11:00:00+00:00",
            "expires_in": 3600,
            "agent_key": token,
            "agent_key_id": None,
            "agent_key_expires_at": "2026-03-23T10:30:00+00:00",
            "agent_key_expires_in": 1800,
            "agent_key_reused": False,
            "agent_key_obtained_at": "2026-03-23T10:00:10+00:00",
            "tls": {"insecure": False, "ca_bundle": None},
        },
    )

    from hermes_cli.auth_commands import auth_add_command

    class _Args:
        provider = "nous"
        auth_type = "oauth"
        api_key = None
        label = "my-nous"
        portal_url = None
        inference_url = None
        client_id = None
        scope = None
        no_browser = False
        timeout = None
        insecure = False
        ca_bundle = None

    auth_add_command(_Args())

    payload = json.loads((tmp_path / "hermes" / "auth.json").read_text(encoding="utf-8-sig"))

    # Custom label reaches the pool entry …
    pool_entry = payload["credential_pool"]["nous"][0]
    assert pool_entry["source"] == "device_code"
    assert pool_entry["label"] == "my-nous"

    # … and survives in providers.nous so a subsequent load_pool() re-seeds
    # it without reverting to the auto-derived fingerprint.
    assert payload["providers"]["nous"]["label"] == "my-nous"


def test_auth_add_codex_oauth_keeps_distinct_pool_accounts(tmp_path, monkeypatch):
    """Two ``hermes auth add openai-codex`` runs for different ChatGPT
    accounts must produce two independent pool entries with distinct tokens.

    Regression for #39236: the add path used to route through the singleton
    ``_save_codex_tokens`` save, so the second login overwrote the first
    account's singleton-mirrored ``device_code`` entry instead of adding a
    second independent one. ``hermes auth list`` showed two labels sharing
    one token pair, and rotation silently always used the latest account.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    _write_auth_store(tmp_path, {"version": 1, "providers": {}})
    first_token = _jwt_with_email("first-codex@example.com")
    second_token = _jwt_with_email("second-codex@example.com")
    logins = iter(
        [
            {
                "tokens": {
                    "access_token": first_token,
                    "refresh_token": "first-refresh-token",
                },
                "base_url": "https://chatgpt.com/backend-api/codex",
                "last_refresh": "2026-03-23T10:00:00Z",
            },
            {
                "tokens": {
                    "access_token": second_token,
                    "refresh_token": "second-refresh-token",
                },
                "base_url": "https://chatgpt.com/backend-api/codex",
                "last_refresh": "2026-03-23T10:05:00Z",
            },
        ]
    )
    monkeypatch.setattr("hermes_cli.auth._codex_device_code_login", lambda: next(logins))

    from hermes_cli.auth_commands import auth_add_command
    from agent.credential_pool import load_pool

    class _Args:
        provider = "openai-codex"
        auth_type = "oauth"
        api_key = None
        label = None

    auth_add_command(_Args())
    auth_add_command(_Args())

    pool = load_pool("openai-codex")
    entries = pool.entries()

    assert [entry.source for entry in entries] == [
        "manual:device_code",
        "manual:device_code",
    ]
    assert [entry.label for entry in entries] == [
        "first-codex@example.com",
        "second-codex@example.com",
    ]
    assert [entry.access_token for entry in entries] == [first_token, second_token]
    assert [entry.refresh_token for entry in entries] == [
        "first-refresh-token",
        "second-refresh-token",
    ]

    payload = json.loads((tmp_path / "hermes" / "auth.json").read_text(encoding="utf-8-sig"))
    # No singleton block — the add path is now pool-only.
    assert "openai-codex" not in payload.get("providers", {})
    # First add activated the provider; second add left it as-is.
    assert payload["active_provider"] == "openai-codex"


def _codex_jwt(email: str, account_id: str, subject: str) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"RS256","typ":"JWT"}').rstrip(b"=").decode()
    claims = {"email": email, "sub": subject, "https://api.openai.com/auth": {"chatgpt_account_id": account_id}}
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    return f"{header}.{payload}.signature"


def _add_codex_twice(tmp_path, monkeypatch, capsys, second_token: str) -> str:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    _write_auth_store(tmp_path, {"version": 1, "providers": {}})
    codex_login = {"base_url": "https://chatgpt.com/backend-api/codex", "last_refresh": "2026-09-01T00:00:00Z"}
    logins = iter([
        {"tokens": {"access_token": _codex_jwt("me@example.com", "acct-A", "user-1"), "refresh_token": "rt-1"}, **codex_login},
        {"tokens": {"access_token": second_token, "refresh_token": "rt-2"}, **codex_login},
    ])
    monkeypatch.setattr("hermes_cli.auth._codex_device_code_login", lambda: next(logins))
    from hermes_cli.auth_commands import auth_add_command

    class _Args:
        provider = "openai-codex"
        auth_type = "oauth"
        api_key = None
        label = None

    auth_add_command(_Args())
    capsys.readouterr()
    auth_add_command(_Args())
    return capsys.readouterr().err


def test_auth_add_codex_warns_when_login_is_same_account_as_pooled_entry(tmp_path, monkeypatch, capsys):
    """A second ``hermes auth add openai-codex`` for the SAME OpenAI account must tell the user
    which existing credential it duplicates (#47096): the two logins share one token family and
    the provider revokes the older one, so the extra entry buys no quota. Different accounts
    get no warning — they rotate independently.
    """
    from agent.credential_pool import load_pool

    err = _add_codex_twice(tmp_path, monkeypatch, capsys, _codex_jwt("me@example.com", "acct-A", "user-1"))
    assert "me@example.com" in err
    # The warning informs; it never blocks the add.
    assert len(load_pool("openai-codex").entries()) == 2


def test_codex_auth_status_reports_pool_only_credential(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    _write_auth_store(tmp_path, _codex_pool_only_store())

    from hermes_cli.auth import get_codex_auth_status

    status = get_codex_auth_status()

    assert status["logged_in"] is True
    assert status["source"] == "pool:codex@example.com"


def test_codex_runtime_pool_only_rate_limit_is_not_missing_auth(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    _write_auth_store(tmp_path, _codex_pool_only_store(exhausted=True))

    from hermes_cli.auth import AuthError, CODEX_RATE_LIMITED_CODE, resolve_codex_runtime_credentials

    with pytest.raises(AuthError) as exc_info:
        resolve_codex_runtime_credentials()

    assert exc_info.value.code == CODEX_RATE_LIMITED_CODE
    assert exc_info.value.relogin_required is False


def test_auth_add_xai_oauth_keeps_distinct_pool_accounts(tmp_path, monkeypatch):
    """Two ``hermes auth add xai-oauth`` runs must produce independent pool entries.

    Regression for the same collapse class as #39236 / #42316 for Codex: the
    add path used to route through the singleton ``_save_xai_oauth_tokens``
    save, so the second login overwrote the first account's singleton-mirrored
    ``device_code`` entry instead of adding a second independent one.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    _write_auth_store(tmp_path, {"version": 1, "providers": {}})
    first_token = "xai-access-token-account-a"
    second_token = "xai-access-token-account-b"
    logins = iter(
        [
            {
                "tokens": {
                    "access_token": first_token,
                    "refresh_token": "first-xai-refresh",
                    "id_token": "",
                    "token_type": "Bearer",
                },
                "discovery": {"token_endpoint": "https://auth.x.ai/token"},
                "redirect_uri": "",
                "base_url": "https://api.x.ai/v1",
                "last_refresh": "2026-07-10T10:00:00Z",
                "source": "oauth-device-code",
            },
            {
                "tokens": {
                    "access_token": second_token,
                    "refresh_token": "second-xai-refresh",
                    "id_token": "",
                    "token_type": "Bearer",
                },
                "discovery": {"token_endpoint": "https://auth.x.ai/token"},
                "redirect_uri": "",
                "base_url": "https://api.x.ai/v1",
                "last_refresh": "2026-07-10T10:05:00Z",
                "source": "oauth-device-code",
            },
        ]
    )
    monkeypatch.setattr(
        "hermes_cli.auth._xai_oauth_device_code_login",
        lambda **kwargs: next(logins),
    )

    from hermes_cli.auth_commands import auth_add_command
    from agent.credential_pool import load_pool

    class _Args:
        provider = "xai-oauth"
        auth_type = "oauth"
        api_key = None
        label = None
        timeout = None
        no_browser = False

    # Distinct labels so order is unambiguous even without JWT email claims.
    class _ArgsA(_Args):
        label = "xai-heavy"

    class _ArgsB(_Args):
        label = "xai-premium"

    auth_add_command(_ArgsA())
    auth_add_command(_ArgsB())

    pool = load_pool("xai-oauth")
    entries = pool.entries()

    assert [entry.source for entry in entries] == [
        "manual:device_code",
        "manual:device_code",
    ]
    assert [entry.label for entry in entries] == ["xai-heavy", "xai-premium"]
    assert [entry.access_token for entry in entries] == [first_token, second_token]
    assert [entry.refresh_token for entry in entries] == [
        "first-xai-refresh",
        "second-xai-refresh",
    ]

    payload = json.loads((tmp_path / "hermes" / "auth.json").read_text(encoding="utf-8-sig"))
    # No singleton block — the add path is now pool-only.
    assert "xai-oauth" not in payload.get("providers", {})
    # First add activated the provider; second add left it as-is.
    assert payload["active_provider"] == "xai-oauth"


def test_auth_remove_reindexes_priorities(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    # Prevent pool auto-seeding from host env vars and file-backed sources
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_TOKEN", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.setattr(
        "agent.credential_pool.seeding._seed_from_singletons",
        lambda provider, entries: (False, set()),
    )
    _write_auth_store(
        tmp_path,
        {
            "version": 1,
            "credential_pool": {
                "anthropic": [
                    {
                        "id": "cred-1",
                        "label": "primary",
                        "auth_type": "api_key",
                        "priority": 0,
                        "source": "manual",
                        "access_token": "sk-ant-api-primary",
                    },
                    {
                        "id": "cred-2",
                        "label": "secondary",
                        "auth_type": "api_key",
                        "priority": 1,
                        "source": "manual",
                        "access_token": "sk-ant-api-secondary",
                    },
                ]
            },
        },
    )

    from hermes_cli.auth_commands import auth_remove_command

    class _Args:
        provider = "anthropic"
        target = "1"

    auth_remove_command(_Args())

    payload = json.loads((tmp_path / "hermes" / "auth.json").read_text(encoding="utf-8-sig"))
    entries = payload["credential_pool"]["anthropic"]
    assert len(entries) == 1
    assert entries[0]["label"] == "secondary"
    assert entries[0]["priority"] == 0


def test_auth_remove_digit_target_is_an_index_not_a_label(tmp_path, monkeypatch):
    """A pure-digit target resolves as the numbered position, never a label.

    Labels are free-form, so an entry can be labelled "2"; before the reorder the
    label match ran first and `auth remove 2` deleted that entry instead of the
    credential shown as #2 in `auth list`. Duplicated numeric labels were worse:
    the ambiguous-label error advised the numeric index, which could never be
    reached. Pins both cases: the digit target picks the position, and a
    numeric label on a different entry survives.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_TOKEN", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    # Prevent pool auto-seeding from host env vars and file-backed sources
    monkeypatch.setattr(
        "agent.credential_pool.seeding._seed_from_singletons",
        lambda provider, entries: (False, set()),
    )
    _write_auth_store(
        tmp_path,
        {
            "version": 1,
            "credential_pool": {
                "anthropic": [
                    {
                        "id": "cred-1",
                        "label": "2",
                        "auth_type": "api_key",
                        "priority": 0,
                        "source": "manual",
                        "access_token": "sk-ant-api-numericlabel",
                    },
                    {
                        "id": "cred-2",
                        "label": "real-two",
                        "auth_type": "api_key",
                        "priority": 1,
                        "source": "manual",
                        "access_token": "sk-ant-api-realtwo",
                    },
                    {
                        "id": "cred-3",
                        "label": "2",
                        "auth_type": "api_key",
                        "priority": 2,
                        "source": "manual",
                        "access_token": "sk-ant-api-duplabel",
                    },
                    {
                        "id": "cred-4",
                        "label": "99",
                        "auth_type": "api_key",
                        "priority": 3,
                        "source": "manual",
                        "access_token": "sk-ant-api-outofrange",
                    },
                ]
            },
        },
    )

    from agent.credential_pool import load_pool

    pool = load_pool("anthropic")
    assert len(pool.entries()) == 4
    # "2" is a duplicated label AND a valid index: the index wins (old code
    # dead-ended on the ambiguous-label error whose index advice was
    # unreachable for a digit target).
    index, entry, error = pool.resolve_target("2")
    assert (index, entry.id) == (2, "cred-2")
    # An out-of-range digit does not fall back to the matching label; the error
    # names the shadowed label and the id escape hatch.
    index, entry, error = pool.resolve_target("99")
    assert index is None and 'labelled "99"' in error and "entry id" in error
    # Non-digit labels still resolve, and a numeric-labelled entry stays
    # reachable by its id.
    assert pool.resolve_target("real-two")[0] == 2
    assert pool.resolve_target("cred-1")[0] == 1
    # Superscript digits satisfy isdigit() but not int(); they must not crash.
    index, entry, error = pool.resolve_target("²")
    assert index is None and error is not None
    # Beyond int()'s str-digit cap the target cannot be an index; no traceback.
    index, entry, error = pool.resolve_target("9" * 5000)
    assert index is None and error is not None

    from hermes_cli.auth_commands import auth_remove_command

    class _Args:
        provider = "anthropic"
        target = "2"

    auth_remove_command(_Args())

    entries = json.loads((tmp_path / "hermes" / "auth.json").read_text(encoding="utf-8-sig"))["credential_pool"]["anthropic"]
    assert [e["label"] for e in entries] == ["2", "2", "99"]
    assert "cred-2" not in {e["id"] for e in entries}


def test_auth_remove_prefers_exact_stored_alias_pool(tmp_path, monkeypatch):
    """An alias-named pool listed by ``auth list`` remains addressable, and removing its stale
    ``env:`` row leaves the variable the canonical pool still signs in with."""
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("BAR_API_KEY", raising=False)
    _write_auth_store(
        tmp_path,
        {
            "version": 1,
            "providers": {},
            "credential_pool": {
                "bar": [{"id": "bar-key", "label": "canonical", "auth_type": "api_key",
                         "priority": 0, "source": "manual", "access_token": "bar-secret"}],
                "foo": [{"id": "foo-key", "label": "alias", "auth_type": "api_key",
                         "priority": 0, "source": "env:BAR_API_KEY"}],
            },
        },
    )
    (hermes_home / ".env").write_text("BAR_API_KEY=bar-env-secret\n", encoding="utf-8")
    monkeypatch.setattr("hermes_cli.auth._plugin_aliases", lambda: {"foo": "bar"})

    from hermes_cli.auth_commands import auth_remove_command

    auth_remove_command(type("Args", (), {"provider": "foo", "target": "1"})())

    payload = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8-sig"))
    assert payload["credential_pool"]["foo"] == []
    assert payload["credential_pool"]["bar"][0]["id"] == "bar-key"
    assert "BAR_API_KEY=bar-env-secret" in (hermes_home / ".env").read_text(encoding="utf-8-sig")
    assert "env:BAR_API_KEY" in payload["suppressed_sources"]["foo"]  # the alias reload stays empty
    assert "bar" not in payload["suppressed_sources"]


def test_auth_list_alias_filter_shows_the_pool_remove_edits(tmp_path, monkeypatch, capsys):
    """`auth list <alias>` numbers the same rows `auth refresh`/`auth remove <alias> N` act on."""
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    _write_auth_store(
        tmp_path,
        {
            "version": 1,
            "providers": {},
            "credential_pool": {
                "bar": [{"id": "bar-key", "label": "canonical-demo", "auth_type": "api_key",
                         "priority": 0, "source": "manual", "access_token": "bar-secret"}],
                "foo": [{"id": "foo-key", "label": "alias-demo", "auth_type": "api_key",
                         "priority": 0, "source": "manual", "access_token": "foo-secret"}],
            },
        },
    )
    monkeypatch.setattr("hermes_cli.auth._plugin_aliases", lambda: {"foo": "bar"})

    from hermes_cli.auth_commands import auth_list_command, auth_refresh_command, auth_remove_command

    auth_list_command(type("Args", (), {"provider": "foo"})())
    listed_first = next(line for line in capsys.readouterr().out.splitlines() if "#1" in line)
    with pytest.raises(SystemExit) as refused:  # an api_key row is not refreshable; the error names it
        auth_refresh_command(type("Args", (), {"provider": "foo", "target": "1"})())
    assert f"({listed_first.split()[1]})" in str(refused.value)
    auth_remove_command(type("Args", (), {"provider": "foo", "target": "1"})())

    payload = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8-sig"))
    remaining = {row["label"] for rows in payload["credential_pool"].values() for row in rows}
    assert listed_first.split()[1] not in remaining


def test_auth_refresh_alias_oauth_pool_names_the_provider_that_renews_it(tmp_path, monkeypatch):
    """An alias-keyed OAuth pool's row is refused with the canonical provider to sign in with, never
    "not a refreshable OAuth credential" (and never a refresh dispatched on the alias id)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    row = lambda rid: {"id": rid, "label": rid, "auth_type": "oauth", "priority": 0, "source": "manual:device_code",
                       "access_token": "at-" + rid, "refresh_token": "rt-" + rid}
    _write_auth_store(tmp_path, {"version": 1, "providers": {},
                                 "credential_pool": {"openai-codex": [row("c1")], "codex": [row("a1")]}})
    from agent.credential_pool import CredentialPool
    from hermes_cli.auth_commands import auth_refresh_command

    monkeypatch.setattr(CredentialPool, "try_refresh_matching",
                        lambda *a, **k: pytest.fail("refresh must not run on an alias pool"))
    with pytest.raises(SystemExit) as refused:
        auth_refresh_command(type("Args", (), {"provider": "codex", "target": "1"})())
    message = str(refused.value)
    assert "(a1)" in message and "hermes auth add openai-codex --type oauth" in message
    assert "not a refreshable" not in message


def test_auth_remove_builtin_pool_beside_same_named_custom_provider(tmp_path, monkeypatch, capsys):
    """`auth remove fireworks 1` with a custom provider named "Fireworks" is a canonical removal: the
    built-in row and its .env key go, the explicit `custom:fireworks` pool stays."""
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    _write_auth_store(tmp_path, {"version": 1, "providers": {}, "credential_pool": {
        "fireworks": [{"id": "fw1", "label": "fw-env", "auth_type": "api_key", "priority": 0,
                       "source": "env:FIREWORKS_API_KEY", "access_token": "fw-env-secret"}],
        "custom:fireworks": [{"id": "c1", "label": "proxy-key", "auth_type": "api_key", "priority": 0,
                              "source": "manual", "access_token": "proxy-secret"}]}})
    (hermes_home / ".env").write_text("FIREWORKS_API_KEY=fw-env-secret\n", encoding="utf-8")
    (hermes_home / "config.yaml").write_text(
        "custom_providers:\n  - name: Fireworks\n    base_url: http://127.0.0.1:9/v1\n")

    from hermes_cli.main import main

    monkeypatch.setattr(sys, "argv", ["hermes", "auth", "remove", "fireworks", "1"])
    main()

    payload = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8-sig"))
    assert not payload["credential_pool"].get("fireworks")
    assert payload["credential_pool"]["custom:fireworks"][0]["id"] == "c1"
    assert "FIREWORKS_API_KEY" not in (hermes_home / ".env").read_text(encoding="utf-8-sig")
    output = capsys.readouterr()
    assert "still reads it" not in output.out
    # The built-in wins silently otherwise: a proxy key typed as `Fireworks` would go to fireworks.ai.
    assert "use custom:fireworks for the custom provider" in output.err


@pytest.mark.parametrize(("custom_config", "reach"), [
    ("custom_providers:\n  - name: OpenRouter\n    base_url: http://127.0.0.1:9/v1\n", "use custom:openrouter for"),
    # A `providers:` key that is itself a built-in alias can't be typed; its legacy `custom:<name>` pool
    # is what the runtime still reads, so that is the spelling to recommend (never "rename").
    ("providers:\n  or:\n    name: OpenRouter\n    base_url: http://127.0.0.1:9/v1\n", "use custom:openrouter for")])
def test_auth_add_builtin_name_shared_with_a_custom_provider_names_the_custom_spelling(
        tmp_path, monkeypatch, capsys, custom_config, reach):
    """`auth add OpenRouter` keeps the built-in, but says how to reach the same-named custom provider,
    so a proxy key isn't silently sent to openrouter.ai."""
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    _write_auth_store(tmp_path, {"version": 1, "providers": {}})
    (hermes_home / "config.yaml").write_text(custom_config, encoding="utf-8")

    from hermes_cli.main import main

    monkeypatch.setattr(sys, "argv", ["hermes", "auth", "add", "OpenRouter", "--api-key", "sk-proxy", "--label", "p"])
    main()

    pools = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8-sig"))["credential_pool"]
    assert [row["label"] for row in pools["openrouter"]] == ["p"]
    assert f'"OpenRouter" is the built-in openrouter provider; {reach}' in capsys.readouterr().err


def test_interactive_remove_prefers_exact_stored_alias_pool(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    _write_auth_store(
        tmp_path,
        {
            "version": 1,
            "providers": {},
            "credential_pool": {
                "bar": [{"id": "bar-key", "label": "canonical", "auth_type": "api_key",
                         "priority": 0, "source": "manual", "access_token": "bar-secret"}],
                "foo": [{"id": "foo-key", "label": "alias", "auth_type": "api_key",
                         "priority": 0, "source": "manual", "access_token": "foo-secret"}],
            },
        },
    )
    monkeypatch.setattr("hermes_cli.auth._plugin_aliases", lambda: {"foo": "bar"})
    answers = iter(("Foo", "1"))  # the pool `auth list` shows, matched regardless of case
    monkeypatch.setattr("hermes_cli.auth_commands._ask", lambda *args: next(answers))

    from hermes_cli.auth_commands import _interactive_remove

    _interactive_remove()

    payload = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8-sig"))
    assert payload["credential_pool"]["foo"] == []
    assert payload["credential_pool"]["bar"][0]["id"] == "bar-key"


def test_auth_remove_codex_migrates_legacy_dict_suppression(tmp_path, monkeypatch):
    """Removing a Codex credential must tolerate legacy dict suppression data."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    store = _codex_pool_only_store()
    primary = store["credential_pool"]["openai-codex"][0]
    primary.update({"id": "codex-qb", "label": "qb"})
    store["suppressed_sources"] = {"openai-codex": {"legacy": True}}
    _write_auth_store(tmp_path, store)

    from hermes_cli.auth_commands import auth_remove_command

    class _Args:
        provider = "openai-codex"
        target = "qb"

    auth_remove_command(_Args())

    payload = json.loads((tmp_path / "hermes" / "auth.json").read_text(encoding="utf-8-sig"))
    assert payload.get("credential_pool", {}).get("openai-codex", []) == []
    assert payload["suppressed_sources"]["openai-codex"] == [
        "legacy",
        "device_code",
        "manual:device_code",
    ]

    from agent.credential_pool import load_pool

    assert load_pool("openai-codex").peek() is None


def test_clear_provider_auth_removes_provider_pool_entries(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    _write_auth_store(
        tmp_path,
        {
            "version": 1,
            "active_provider": "anthropic",
            "providers": {
                "anthropic": {"access_token": "legacy-token"},
            },
            "credential_pool": {
                "anthropic": [
                    {
                        "id": "cred-1",
                        "label": "primary",
                        "auth_type": "oauth",
                        "priority": 0,
                        "source": "manual:hermes_pkce",
                        "access_token": "pool-token",
                    }
                ],
                "openrouter": [
                    {
                        "id": "cred-2",
                        "label": "other-provider",
                        "auth_type": "api_key",
                        "priority": 0,
                        "source": "manual",
                        "access_token": "sk-or-test",
                    }
                ],
            },
        },
    )

    from hermes_cli.auth import clear_provider_auth

    assert clear_provider_auth("anthropic") is True

    payload = json.loads((tmp_path / "hermes" / "auth.json").read_text(encoding="utf-8-sig"))
    assert payload["active_provider"] is None
    assert "anthropic" not in payload.get("providers", {})
    assert "anthropic" not in payload.get("credential_pool", {})
    assert "openrouter" in payload.get("credential_pool", {})


def test_logout_resets_codex_config_when_auth_state_already_cleared(tmp_path, monkeypatch, capsys):
    """`hermes logout --provider openai-codex` must still clear model.provider.

    Users can end up with auth.json already cleared but config.yaml still set to
    openai-codex.  Previously logout reported no auth state and left the agent
    pinned to the Codex provider.
    """
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    _write_auth_store(tmp_path, {"version": 1, "providers": {}, "credential_pool": {}})
    (hermes_home / "config.yaml").write_text(
        "model:\n"
        "  default: gpt-5.3-codex\n"
        "  provider: openai-codex\n"
        "  base_url: https://chatgpt.com/backend-api/codex\n"
    )

    from types import SimpleNamespace
    from hermes_cli.auth import logout_command

    logout_command(SimpleNamespace(provider="openai-codex"))

    config_text = (hermes_home / "config.yaml").read_text(encoding="utf-8-sig")
    assert "provider: auto" in config_text
    assert "base_url: https://openrouter.ai/api/v1" in config_text


@pytest.mark.parametrize(("typed", "provider", "custom_name"), [
    ("OpenAI-Codex", "openai-codex", None), ("grok-oauth", "xai-oauth", None),
    # A custom provider named like a built-in must not retarget the logout onto `custom:<name>`.
    ("anthropic", "anthropic", "Anthropic"), ("openai-codex", "openai-codex", "OpenAI Codex")])
def test_auth_logout_clears_the_provider_auth_add_accepts_under_that_name(
        tmp_path, monkeypatch, capsys, typed, provider, custom_name):
    """`hermes auth logout` takes the same spellings as `auth add`/`status` and clears the login it names."""
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    _write_auth_store(tmp_path, {
        "version": 1, "active_provider": provider,
        "providers": {provider: {"tokens": {"access_token": "a", "refresh_token": "r"}}}})
    custom = (f"custom_providers:\n  - name: {custom_name}\n    base_url: http://127.0.0.1:9/v1\n"
              if custom_name else "")
    (hermes_home / "config.yaml").write_text(f"{custom}model:\n  provider: {provider}\n", encoding="utf-8")

    from hermes_cli.auth import _load_auth_store
    from hermes_cli.main import main

    monkeypatch.setattr(sys, "argv", ["hermes", "auth", "logout", typed])
    main()

    store = _load_auth_store()
    assert provider not in store.get("providers", {})
    assert store.get("active_provider") is None
    assert ("for the custom provider of the same name" in capsys.readouterr().err) == bool(custom_name)


def test_unsuppress_credential_source_clears_marker(tmp_path, monkeypatch):
    """unsuppress_credential_source() removes a previously-set marker."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    _write_auth_store(tmp_path, {"version": 1})

    from hermes_cli.auth import suppress_credential_source, unsuppress_credential_source, is_source_suppressed

    suppress_credential_source("openai-codex", "device_code")
    assert is_source_suppressed("openai-codex", "device_code") is True

    cleared = unsuppress_credential_source("openai-codex", "device_code")
    assert cleared is True
    assert is_source_suppressed("openai-codex", "device_code") is False

    payload = json.loads((tmp_path / "hermes" / "auth.json").read_text(encoding="utf-8-sig"))
    # Empty suppressed_sources dict should be cleaned up entirely
    assert "suppressed_sources" not in payload


def test_unsuppress_credential_source_preserves_other_markers(tmp_path, monkeypatch):
    """Clearing one marker must not affect unrelated markers."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    _write_auth_store(tmp_path, {"version": 1})

    from hermes_cli.auth import (
        suppress_credential_source,
        unsuppress_credential_source,
        is_source_suppressed,
    )

    suppress_credential_source("openai-codex", "device_code")
    suppress_credential_source("anthropic", "claude_code")

    assert unsuppress_credential_source("openai-codex", "device_code") is True
    assert is_source_suppressed("anthropic", "claude_code") is True


# =============================================================================
# Unified credential-source stickiness — every source Hermes reads from has a
# registered RemovalStep in agent.credential_sources, and every seeding path
# gates on is_source_suppressed.  Below: one test per source proving remove
# sticks across a fresh load_pool() call.
# =============================================================================


def test_seed_from_singletons_respects_hermes_pkce_suppression(tmp_path, monkeypatch):
    """anthropic hermes_pkce must not re-seed from ~/.hermes/.anthropic_oauth.json when suppressed."""
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    import hermes_yaml as yaml
    (hermes_home / "config.yaml").write_text(yaml.safe_dump({"model": {"provider": "anthropic", "model": "claude"}}), encoding="utf-8")
    (hermes_home / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {},
        "suppressed_sources": {"anthropic": ["hermes_pkce"]},
    }))

    # Stub the readers so only hermes_pkce is "available"; claude_code returns None
    import agent.anthropic_credentials as aa
    monkeypatch.setattr(aa, "read_hermes_oauth_credentials", lambda: {
        "accessToken": "tok", "refreshToken": "r", "expiresAt": 9999999999000,
    })
    monkeypatch.setattr(aa, "read_claude_code_credentials", lambda: None)

    from agent.credential_pool.seeding import _seed_from_singletons
    entries = []
    _changed, active = _seed_from_singletons("anthropic", entries)
    # hermes_pkce suppressed, claude_code returns None → nothing should be seeded
    assert entries == []
    assert "hermes_pkce" not in active


def test_auth_remove_env_seeded_dotenv_with_bom_no_shell_hint(tmp_path, monkeypatch, capsys):
    """A Notepad-edited .env carries a UTF-8 BOM. The dotenv-vs-shell
    detector must still see the first variable as living in .env (and not
    warn about a phantom shell export). Regression for the reader that
    dropped encoding='utf-8-sig' and misread the BOM'd first line.
    """
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    # BOM prefix (utf-8-sig) + the target var as the FIRST line.
    (hermes_home / ".env").write_bytes(
        b"\xef\xbb\xbfDEEPSEEK_API_KEY=sk-ds-only\n"
    )
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-only")

    _write_auth_store(
        tmp_path,
        {
            "version": 1,
            "credential_pool": {
                "deepseek": [{
                    "id": "env-1",
                    "label": "DEEPSEEK_API_KEY",
                    "auth_type": "api_key",
                    "priority": 0,
                    "source": "env:DEEPSEEK_API_KEY",
                    "access_token": "sk-ds-only",
                }]
            },
        },
    )

    from types import SimpleNamespace
    from hermes_cli.auth_commands import auth_remove_command
    auth_remove_command(SimpleNamespace(provider="deepseek", target="1"))

    out = capsys.readouterr().out
    assert "DEEPSEEK_API_KEY" not in (hermes_home / ".env").read_text(encoding="utf-8-sig")
    assert "still set in your shell environment" not in out


def test_auth_add_openrouter_oauth_persists_pkce_key_without_touching_api_key_default(tmp_path, monkeypatch):
    """`hermes auth add openrouter --type oauth` stores the PKCE-minted key as an ``api_key`` pool row
    (OpenRouter returns a plain key, no refresh pair) that ``resolve_provider("auto")`` picks up with no
    env var — same as a pasted key; the bare `--api-key` path keeps its API-key default."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    _write_auth_store(tmp_path, {"version": 1, "providers": {}})
    monkeypatch.setattr("hermes_cli.auth._openrouter_pkce_login", lambda **kw: {"api_key": "sk-or-v1-from-pkce"})

    from hermes_cli.auth import resolve_provider
    from hermes_cli.auth_commands import auth_add_command

    class _Oauth:
        provider = "openrouter"
        auth_type = "oauth"
        api_key = None
        label = "browser-login"
        timeout = None
        no_browser = True

    class _Plain:
        provider = "openrouter"
        auth_type = None  # no --type: must NOT fall into the OAuth flow
        api_key = "sk-or-v1-pasted"
        label = "pasted"

    auth_add_command(_Oauth())
    # No env var, no config.yaml provider: the pooled PKCE key alone must make openrouter resolvable.
    assert resolve_provider("auto") == "openrouter"
    auth_add_command(_Plain())

    payload = json.loads((tmp_path / "hermes" / "auth.json").read_text(encoding="utf-8-sig"))
    by_source = {e["source"]: e for e in payload["credential_pool"]["openrouter"]}
    assert by_source["manual:openrouter_pkce"]["auth_type"] == "api_key"
    assert by_source["manual:openrouter_pkce"]["access_token"] == "sk-or-v1-from-pkce"
    assert by_source["manual:openrouter_pkce"]["base_url"] == "https://openrouter.ai/api/v1"
    assert by_source["manual"]["access_token"] == "sk-or-v1-pasted"


def test_openrouter_loopback_callback_binds_nonce_path_and_rejects_forged_redirect(monkeypatch):
    """The CSRF nonce lives in the callback PATH (OpenRouter echoes no ``state``): a redirect that
    knows the port but not the nonce is a 404 and never yields a code; the genuine path does."""
    import threading
    import urllib.error
    import urllib.parse
    import urllib.request

    import hermes_cli.auth_openrouter as orm

    seen: dict = {}

    def _browser(url):
        callback = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["callback_url"][0]
        seen["callback"] = callback
        forged = callback.rsplit("/", 1)[0] + "/forged-nonce?code=evil"

        def _redirects():
            try:
                urllib.request.urlopen(forged, timeout=5)
            except urllib.error.HTTPError as exc:
                seen["forged_status"] = exc.code
            with urllib.request.urlopen(f"{callback}?code=good-code", timeout=5) as resp:
                seen["genuine_status"] = resp.status

        threading.Thread(target=_redirects, daemon=True).start()
        return True

    monkeypatch.setattr(orm, "_can_open_graphical_browser", lambda: True)
    monkeypatch.setattr(orm.webbrowser, "open", _browser)

    code = orm._openrouter_loopback_code(
        {"code_challenge": "c", "code_challenge_method": "S256"}, open_browser=True, timeout_seconds=10)

    parsed = urllib.parse.urlparse(seen["callback"])
    assert parsed.hostname == "127.0.0.1" and parsed.path.startswith("/callback/") and len(parsed.path) > 20
    assert seen["forged_status"] == 404
    assert seen["genuine_status"] == 200
    assert code == "good-code"


def test_auth_list_shows_a_signed_out_login_as_out_of_rotation(tmp_path, monkeypatch, capsys):
    """A dead row (revoked grant, signed-out CLI login) is skipped by every request; the list must say so."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    row = {"label": "work", "auth_type": "oauth", "source": "manual", "access_token": "tok", "last_status_at": 1.0}
    _write_auth_store(tmp_path, {"version": 1, "providers": {}, "credential_pool": {"openrouter": [
        {**row, "id": "dead01", "priority": 0, "last_status": "dead", "last_error_code": 401,
         "last_error_reason": "invalid_token"},
        {**row, "id": "live01", "label": "home", "priority": 1, "access_token": "tok2"}]}})

    from hermes_cli.auth_commands import auth_list_command

    auth_list_command(type("Args", (), {"provider": "openrouter"})())

    lines = {line.split()[1]: line for line in capsys.readouterr().out.splitlines() if line.strip().startswith("#")}
    assert "signed out" in lines["work"] and "left rotation" in lines["work"]
    assert "signed out" not in lines["home"]


def test_auth_add_qwen_oauth_redirects_to_subscription(tmp_path, monkeypatch, capsys):
    """#156945: `hermes auth add qwen-oauth` can never succeed via the retired
    portal. It now adds the active Qwen CLI (subscription) credential instead,
    under the qwen-subscription pool key that runtime resolution uses."""
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    _write_auth_store(tmp_path, {"version": 1, "providers": {}})

    creds = {
        "api_key": "***",
        "base_url": "https://api.qwen.ai/compatible-mode/v1",
        "expires_at_ms": 1795983055448,
        "source": "qwen-cli-subscription",
    }
    monkeypatch.setattr(
        "hermes_cli.auth.resolve_qwen_subscription_runtime_credentials",
        lambda *a, **k: dict(creds),
    )
    # The add path mints an independent account via a fresh device flow (never reuses the
    # singleton); stub the flow so the redirect test stays offline.
    monkeypatch.setattr(
        "hermes_cli.auth_qwen_subscription._qwen_subscription_device_code_login",
        lambda **k: {"api_key": "cli-at", "refresh_token": "cli-rt",
                     "base_url": "https://api.qwen.ai/compatible-mode/v1",
                     "expires_at_ms": 1795983055448, "source": "device_code"},
    )
    monkeypatch.setattr(
        "hermes_cli.auth_qwen_subscription._mark_qwen_subscription_active",
        lambda *a, **k: None,
    )

    from hermes_cli.auth_commands import auth_add_command

    args = type("Args", (), {
        "provider": "qwen-oauth", "auth_type": "oauth", "label": None,
        "priority": None, "timeout": None, "no_browser": True,
    })()
    auth_add_command(args)

    out = capsys.readouterr().out
    assert "discontinued on 2026-04-15" in out
    assert "Adding the Qwen CLI login (qwen-subscription) instead." in out
    assert args.provider == "qwen-subscription"

    payload = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8-sig"))
    pool = payload["credential_pool"]
    assert "qwen-oauth" not in pool
    by_source = {r["source"]: r for r in pool["qwen-subscription"]}
    # The singleton-seeded row borrows the CLI grant: fingerprinted on disk, no raw
    # secret duplicated (borrowed-credential convention).
    seeded = by_source["qwen-cli-subscription"]
    assert seeded["base_url"] == "https://api.qwen.ai/compatible-mode/v1"
    assert seeded["auth_type"] == "oauth"
    assert "access_token" not in seeded
    assert seeded.get("secret_fingerprint")
    # The added row is an independent manual:device_code account (the fresh device flow),
    # self-contained and carrying the token snapshot beside the borrowed singleton seed.
    added = by_source["manual:device_code"]
    assert added["base_url"] == "https://api.qwen.ai/compatible-mode/v1"
    assert "access_token" in added  # manual row carries the token field (value secret-redacted)


@pytest.mark.parametrize("auth_type", ["api-key", "api_key"], ids=["hyphen", "underscore"])
def test_auth_add_qwen_oauth_api_key_redirect_notice(tmp_path, monkeypatch, capsys, auth_type):
    # The retired qwen-oauth redirect tailors its notice to the api-key path (both spellings
    # the parser accepts): --type api-key/api_key adds a qwen-subscription API-key credential.
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    _write_auth_store(tmp_path, {"version": 1, "providers": {}})

    from hermes_cli.auth_commands import auth_add_command

    args = type("Args", (), {
        "provider": "qwen-oauth", "auth_type": auth_type, "api_key": "***",
        "label": None, "priority": None, "timeout": None, "no_browser": True,
    })()
    auth_add_command(args)

    out = capsys.readouterr().out
    assert "discontinued on 2026-04-15" in out
    assert "Adding a qwen-subscription API-key credential instead." in out
    assert args.provider == "qwen-subscription"
    payload = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8-sig"))
    pool = payload["credential_pool"]
    assert "qwen-oauth" not in pool
    assert any(r.get("auth_type") == "api_key" for r in pool["qwen-subscription"])
