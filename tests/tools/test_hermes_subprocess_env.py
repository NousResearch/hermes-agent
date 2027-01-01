"""Tests for hermes_subprocess_env() — the centralized credential-safe env
builder for the non-terminal subprocess spawn surface.

Covers GHSA-m4m8-xjp4-5rmm / issue #29157: subprocesses spawned by the
gateway/browser/ACP/installer paths must not blindly inherit the operator's
full credential environment. Two tiers:

  * Tier 1 (_ALWAYS_STRIP_KEYS): gateway bot tokens, GitHub auth, infra
    secrets — stripped even when inherit_credentials=True.
  * Tier 2 (_HERMES_PROVIDER_ENV_BLOCKLIST): LLM provider/tool keys — stripped
    unless the caller opts into inherit_credentials=True.
"""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from terminal_backends.local import _sanitize_subprocess_env, build_subprocess_env, hermes_subprocess_env
from terminal_backends.local_env_policy import _ALWAYS_STRIP_KEYS, _HERMES_PROVIDER_ENV_FORCE_PREFIX


_TIER1_SAMPLE = {
    "GH_TOKEN": "ghp_secret",
    "TELEGRAM_BOT_TOKEN": "bot-token",
    "SLACK_APP_TOKEN": "xapp-secret",
    "MODAL_TOKEN_SECRET": "modal-secret",
    "HERMES_DASHBOARD_SESSION_TOKEN": "dash-secret",
    "OSC7577_TOKEN": "dummy-token-replace-me",
}

_PROVIDER_SAMPLE = {
    "OPENAI_API_KEY": "sk-fake",
    "ANTHROPIC_API_KEY": "ant-fake",
    "OPENROUTER_API_KEY": "or-fake",
}

_SAFE_SAMPLE = {
    "PATH": "/usr/bin:/bin",
    "HOME": "/home/user",
    "USER": "testuser",
    "MY_APP_VAR": "keep-me",
}


def _build(extra=None, *, inherit_credentials=False):
    env = dict(_SAFE_SAMPLE)
    if extra:
        env.update(extra)
    with patch.dict(os.environ, env, clear=True):
        return hermes_subprocess_env(inherit_credentials=inherit_credentials)


class TestStripByDefault:
    def test_provider_keys_stripped_by_default(self):
        result = _build(_PROVIDER_SAMPLE)
        for var in _PROVIDER_SAMPLE:
            assert var not in result, f"{var} leaked with inherit_credentials=False"

    def test_tier1_secrets_stripped_by_default(self):
        result = _build(_TIER1_SAMPLE)
        for var in _TIER1_SAMPLE:
            assert var not in result, f"{var} leaked (Tier-1) with inherit_credentials=False"

    def test_buzz_platform_vars_stripped_by_default(self):
        """BUZZ_* first-party platform credentials must NOT reach the
        non-terminal spawn surface (browser / TUI host / copilot-executor),
        even though they pass through to terminal children (issue #78026)."""
        buzz_sample = {
            "BUZZ_PRIVATE_KEY": "nsec1fake",
            "BUZZ_AUTH_TAG": '["tag","data","kind","sig"]',
            "BUZZ_RELAY_URL": "https://mycommunity.communities.buzz.xyz",
        }
        result = _build(buzz_sample)
        for var in buzz_sample:
            assert var not in result, f"{var} leaked via hermes_subprocess_env"


    def test_pythonutf8_set(self):
        result = _build()
        assert result.get("PYTHONUTF8") == "1"


class TestInheritCredentials:
    def test_provider_keys_preserved_when_inheriting(self):
        result = _build(_PROVIDER_SAMPLE, inherit_credentials=True)
        for var, val in _PROVIDER_SAMPLE.items():
            assert result.get(var) == val, f"{var} should survive inherit_credentials=True"

    def test_tier1_secrets_stripped_even_when_inheriting(self):
        """The whole point of Tier 1: gateway/GitHub/infra secrets never reach
        a child, even a model-driving CLI that legitimately needs provider keys."""
        result = _build({**_PROVIDER_SAMPLE, **_TIER1_SAMPLE}, inherit_credentials=True)
        for var in _TIER1_SAMPLE:
            assert var not in result, (
                f"{var} (Tier-1) must be stripped even with inherit_credentials=True"
            )
        # ...while provider keys survive.
        for var in _PROVIDER_SAMPLE:
            assert var in result

    def test_pythonutf8_set_when_inheriting(self):
        assert _build(inherit_credentials=True).get("PYTHONUTF8") == "1"


class TestTierInvariants:
    def test_tier1_always_stripped_both_paths(self):
        """Behavioral invariant: every Tier-1 key is stripped on BOTH the
        default path and the inherit_credentials=True path. This is what
        guarantees no gap, regardless of whether the key also happens to be
        in the provider blocklist."""
        sample = {k: f"secret-{k}" for k in _ALWAYS_STRIP_KEYS}
        for inherit in (False, True):
            result = _build(sample, inherit_credentials=inherit)
            leaked = {k for k in _ALWAYS_STRIP_KEYS if k in result}
            assert not leaked, (
                f"Tier-1 keys leaked with inherit_credentials={inherit}: {sorted(leaked)}"
            )

    def test_left_core_secrets_stripped_without_their_plugin(self):
        """A feature that left core for a catalog plugin keeps its credentials out of children even
        when the plugin is not installed (no manifest declares them then)."""
        from hermes_cli.left_core_migration import LEFT_CORE
        names = {"HASS_TOKEN"} | {n for feature in LEFT_CORE for n in feature.secret_env}
        for inherit in (False, True):
            assert not names & set(_build({n: "secret" for n in names}, inherit_credentials=inherit))

    def test_tier1_covers_github_auth(self):
        assert {"GH_TOKEN", "GITHUB_TOKEN"} <= _ALWAYS_STRIP_KEYS

    def test_tier1_covers_gitea_auth(self):
        """A Gitea PAT is the same class of credential as GH_TOKEN: no spawned child
        (terminal, background, cron, MCP, code-exec) consumes it. GITEA_TOKEN_FILE is a
        path pointer that callers legitimately inherit, and GITEA_USER is a label Gitea
        Basic auth ignores, so neither belongs in the strip set."""
        assert "GITEA_TOKEN" in _ALWAYS_STRIP_KEYS
        env = {**_SAFE_SAMPLE, "GITEA_TOKEN": "gitea-pat",
               "GITEA_TOKEN_FILE": "/run/secrets/gitea-token", "GITEA_USER": "operator"}
        assert "GITEA_TOKEN" not in _sanitize_subprocess_env(dict(env))
        with patch.dict(os.environ, env, clear=True):
            built = build_subprocess_env(scrub_secrets=True)
            assert "GITEA_TOKEN" not in built
            assert built["GITEA_TOKEN_FILE"] == "/run/secrets/gitea-token"
            assert built["GITEA_USER"] == "operator"

    def test_tier1_covers_infra_secrets(self):
        assert {"MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "DAYTONA_API_KEY"} <= _ALWAYS_STRIP_KEYS

    def test_tier1_covers_dashboard_auth(self):
        # Credentialed CLIs (claude/codex) must not be able to mint dashboard sessions.
        assert {"HERMES_DASHBOARD_BASIC_AUTH_PASSWORD", "HERMES_DASHBOARD_BASIC_AUTH_SECRET",
                "HERMES_DASHBOARD_OIDC_CLIENT_SECRET", "HERMES_DASHBOARD_DRAIN_SECRET",
                "HERMES_POOL_CLAIM_SECRET"} <= _ALWAYS_STRIP_KEYS


_DASHBOARD_LOGIN = {
    "HERMES_DASHBOARD_BASIC_AUTH_USERNAME": "admin",
    "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD": "fake-password",
    "HERMES_DASHBOARD_BASIC_AUTH_SECRET": "fake-signing-secret-0123456789abcdef",
}
_BASIC_AUTH_PROBE = """
from plugins.dashboard_auth._shared import SkipRegistration
from plugins.dashboard_auth.basic import _settings
try:
    _settings()
except SkipRegistration as skip:
    print(skip.level)
"""


@pytest.mark.parametrize("inherit_credentials", [False, True], ids=["scrubbed", "inherit-credentials"])
def test_child_loading_basic_auth_plugin_sees_no_half_configured_login(tmp_path, inherit_credentials):
    """Regression for #156922: the child got the dashboard username without its password, so every
    plugin-loading child warned of a half-configured login the dashboard itself did not have."""
    parent = {**_SAFE_SAMPLE, "HOME": str(tmp_path), "HERMES_HOME": str(tmp_path / "hermes"),
              **_DASHBOARD_LOGIN}
    with patch.dict(os.environ, parent, clear=True):
        env = hermes_subprocess_env(inherit_credentials=inherit_credentials)
    result = subprocess.run([sys.executable, "-c", _BASIC_AUTH_PROBE], env=env,
                            cwd=Path(__file__).resolve().parents[2], stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, check=True, timeout=60)
    assert result.stdout.strip() == "debug"


def test_launch_profile_gateway_restart_keeps_the_dashboard_login_name(tmp_path):
    """The username is Tier 1, but a restart of the launch profile's own gateway keeps it: its
    ``password_hash`` may sit in config.yaml while the name came only from the process env. A
    gateway for another profile still never gets it."""
    from terminal_backends.local import gateway_child_env, host_gateway_child_env
    home = tmp_path / "hermes"
    (home / "profiles" / "other").mkdir(parents=True)
    parent = {**_SAFE_SAMPLE, "HOME": str(tmp_path), "HERMES_HOME": str(home),
              "HERMES_DASHBOARD_BASIC_AUTH_USERNAME": "admin"}
    with patch.dict(os.environ, parent, clear=True):
        restart, other = host_gateway_child_env(), gateway_child_env(home / "profiles" / "other")
    assert restart["HERMES_DASHBOARD_BASIC_AUTH_USERNAME"] == "admin"
    assert "HERMES_DASHBOARD_BASIC_AUTH_USERNAME" not in other


class TestBrowserPassthroughPattern:
    def test_browser_keys_recoverable_after_strip(self):
        """browser_exec pattern: strip everything, then re-add only the key
        the browser harness itself reads."""
        from tools.browser_use_cli import _HARNESS_PASSTHROUGH_KEYS

        leaked = {
            "BROWSER_USE_API_KEY": "bu-key",
            "BROWSERBASE_API_KEY": "bb-key",
            "ANTHROPIC_API_KEY": "ant-should-go",
            "TELEGRAM_BOT_TOKEN": "bot-should-go",
        }
        with patch.dict(os.environ, {**_SAFE_SAMPLE, **leaked}, clear=True):
            env = hermes_subprocess_env(inherit_credentials=False)
            for key in _HARNESS_PASSTHROUGH_KEYS:
                if key in os.environ:
                    env[key] = os.environ[key]

        assert env["BROWSER_USE_API_KEY"] == "bu-key"
        # Cloud-provider keys stay in-process (sessions are created over HTTP), never in the child.
        assert "BROWSERBASE_API_KEY" not in env
        # Provider + gateway secrets must NOT come back.
        assert "ANTHROPIC_API_KEY" not in env
        assert "TELEGRAM_BOT_TOKEN" not in env


class TestDelegatedChildMarker:
    def test_delegated_child_context_scrubs_parent_kanban_keys_and_sets_marker(self):
        from agent.delegation_context import delegated_child_context

        with patch.dict(
            os.environ,
            {
                **_SAFE_SAMPLE,
                "HERMES_KANBAN_TASK": "t_parent",
                "HERMES_KANBAN_RUN_ID": "123",
                "HERMES_KANBAN_DB": "/tmp/parent-kanban.db",
                "HERMES_KANBAN_WORKSPACE": "/tmp/parent-workspace",
            },
            clear=True,
        ):
            with delegated_child_context():
                env = hermes_subprocess_env(inherit_credentials=True)

        assert env["HERMES_DELEGATED_CHILD_CONTEXT"]  # fenced board root (path), not a bare flag
        # Worker identity is scrubbed; board location and workspace routing survive so the
        # fenced descendant can still read the board it belongs to.
        assert "HERMES_KANBAN_TASK" not in env
        assert "HERMES_KANBAN_RUN_ID" not in env
        assert env["HERMES_KANBAN_DB"] == "/tmp/parent-kanban.db"
        assert env["HERMES_KANBAN_WORKSPACE"] == "/tmp/parent-workspace"
        assert env["MY_APP_VAR"] == "keep-me"


_INTERNAL_DYNAMIC_SAMPLE = {
    "AUXILIARY_VISION_API_KEY": "sk-vision",
    "AUXILIARY_VISION_BASE_URL": "http://internal:1234/v1",
    "AUXILIARY_WEB_EXTRACT_API_KEY": "sk-webx",
    "GATEWAY_RELAY_SECRET": "relay-secret",
    "GATEWAY_RELAY_DELIVERY_KEY": "relay-delivery",
}


class TestInternalDynamicSecrets:
    """AUXILIARY_*_API_KEY / _BASE_URL and GATEWAY_RELAY_* auth are stripped on
    BOTH paths — including inherit_credentials=True — since a model-driving CLI
    (codex/copilot) never needs them even when it needs provider keys."""

    def test_stripped_by_default(self):
        result = _build(_INTERNAL_DYNAMIC_SAMPLE)
        for var in _INTERNAL_DYNAMIC_SAMPLE:
            assert var not in result, f"{var} leaked with inherit_credentials=False"


    def test_auxiliary_non_secrets_preserved(self):
        """AUXILIARY_*_PROVIDER / _MODEL routing config survives (not secrets)."""
        result = _build(
            {"AUXILIARY_VISION_PROVIDER": "openai", "AUXILIARY_VISION_MODEL": "gpt-4o"},
        )
        assert result.get("AUXILIARY_VISION_PROVIDER") == "openai"
        assert result.get("AUXILIARY_VISION_MODEL") == "gpt-4o"

    def test_gateway_relay_id_stripped_even_when_inheriting(self):
        """GATEWAY_RELAY_ID has no secret suffix (predicate skips it) but is
        gateway-identifying auth material provisioned alongside the relay
        secret. It's in _ALWAYS_STRIP_KEYS so it's stripped on the inherit path
        too — closes the codex/copilot leak the predicate alone would miss."""
        result = _build(
            {**_PROVIDER_SAMPLE, "GATEWAY_RELAY_ID": "relay-id"},
            inherit_credentials=True,
        )
        assert "GATEWAY_RELAY_ID" not in result
        # provider keys still flow (codex auth)
        for var in _PROVIDER_SAMPLE:
            assert var in result

    def test_relay_triplet_in_always_strip(self):
        assert {
            "GATEWAY_RELAY_ID", "GATEWAY_RELAY_SECRET", "GATEWAY_RELAY_DELIVERY_KEY",
        } <= _ALWAYS_STRIP_KEYS

    def test_osc7577_token_scrubbed_from_subprocesses(self):
        assert "OSC7577_TOKEN" in _ALWAYS_STRIP_KEYS
        with patch.dict(os.environ, {**_SAFE_SAMPLE, "OSC7577_TOKEN": "dummy-token-replace-me"}, clear=True):
            assert "OSC7577_TOKEN" not in build_subprocess_env(scrub_secrets=True)
            assert "OSC7577_TOKEN" not in hermes_subprocess_env(inherit_credentials=True)

    def test_hermes_proxy_token_registered_and_scrubbed_from_subprocesses(self):
        from hermes_cli.config import OPTIONAL_ENV_VARS

        assert OPTIONAL_ENV_VARS.get("HERMES_PROXY_TOKEN", {}).get("password") is True
        assert "HERMES_PROXY_TOKEN" in _ALWAYS_STRIP_KEYS
        env = {**_SAFE_SAMPLE, "HERMES_PROXY_TOKEN": "pinned-proxy-secret"}
        assert "HERMES_PROXY_TOKEN" not in _sanitize_subprocess_env(dict(env))
        with patch.dict(os.environ, env, clear=True):
            assert "HERMES_PROXY_TOKEN" not in build_subprocess_env(scrub_secrets=True)
            assert "HERMES_PROXY_TOKEN" not in hermes_subprocess_env(inherit_credentials=True)
