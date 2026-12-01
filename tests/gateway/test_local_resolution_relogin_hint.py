"""A local turn (``hermes -z``, ``hermes chat -q``) that fails on a missing sign-in names the fix."""
from __future__ import annotations

import json

import pytest

from gateway.config import Platform
from hermes_constants import get_hermes_home


def test_a_local_turn_without_a_nous_login_says_how_to_sign_in():
    """The session route resolver raises the bare ``AuthError`` ("Hermes is not logged into Nous
    Portal."); the local reply must still carry the re-login command (#90584)."""
    from gateway.run_turn_runner import _resolution_failure_reply
    from hermes_cli.auth import AuthError
    from hermes_cli.runtime_provider import resolve_runtime_with_fallback

    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    config = {"model": {"provider": "nous", "default": "deepseek/deepseek-v4.1-flash-1017"}}
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(AuthError) as caught:
        resolve_runtime_with_fallback(config)
    text, reason, retryable = _resolution_failure_reply(caught.value, Platform.LOCAL)
    assert text.startswith("⚠️ Hermes is not logged into Nous Portal.")
    assert "model` to re-authenticate" in text
    assert (reason, retryable) == ("auth_permanent", False)
