"""image.generate binds the routed profile's secret scope on a multiplexed backend.

The Desktop avatar picker probes and calls ``image.generate`` directly. The handler was
registered unscoped, so once ``hermes serve`` hosted more than one profile the first scoped
credential read inside the configured image backend (``HERMES_CODEX_BASE_URL`` for
``openai-codex``) raised ``UnscopedSecretError``; the handler's availability guard swallowed
it and the picker reported "No image model available" while chat-side ``image_generate``
kept working. Same shape as #112061 (readiness) and #117544 (/review).
"""

from __future__ import annotations

from pathlib import Path

import pytest

import hermes_yaml as yaml
from tui_gateway import server


class _ScopedReadProvider:
    """Stands in for a plugin backend: availability performs the scoped read the openai-codex
    plugin hits through a pooled credential (``PooledCredential.runtime_base_url`` →
    ``get_secret_str("HERMES_CODEX_BASE_URL")``), so an unbound scope raises."""

    name = "openai-codex"

    def is_available(self) -> bool:
        from agent.secret_scope import get_secret_str

        get_secret_str("HERMES_CODEX_BASE_URL", "")
        return True


def _write_cfg(home: Path) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        yaml.safe_dump({"image_gen": {"provider": "openai-codex"}}), encoding="utf-8"
    )


@pytest.fixture
def hosted(tmp_path, monkeypatch):
    """Launch home + named profile ``bot``, both on openai-codex image gen, with multi-profile
    hosting active the way ``hermes serve`` activates it at boot."""
    import tools.image_generation_tool as image_tool
    import tui_gateway.launch_profile_policy as policy
    from agent.secret_scope import set_multiplex_active

    launch = tmp_path / ".hermes"
    bot = launch / "profiles" / "bot"
    _write_cfg(launch)
    _write_cfg(bot)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.delenv("HERMES_CODEX_BASE_URL", raising=False)
    monkeypatch.delenv("FAL_KEY", raising=False)
    monkeypatch.setattr(server, "_hermes_home", launch)
    monkeypatch.setattr(server, "_profile_home", lambda name: bot if (name or "").strip() == "bot" else None)
    monkeypatch.setattr(image_tool, "check_fal_api_key", lambda: False)
    monkeypatch.setattr(image_tool, "_get_plugin_provider", lambda name, force=False: _ScopedReadProvider())
    monkeypatch.setattr(policy, "_snapshot", None)
    policy.activate_multi_profile_hosting()
    try:
        yield launch, bot
    finally:
        set_multiplex_active(False)


def _probe(params: dict) -> dict:
    # Go through the JSON-RPC admission gate (param validation) like a real client does.
    resp = server.handle_request(
        {"id": "rid-probe", "method": "image.generate", "params": {"probe": True, **params}}
    )
    assert "error" not in resp, resp.get("error")
    return resp["result"]


@pytest.mark.parametrize("params", [{}, {"profile": "bot"}], ids=["launch-profile", "secondary-profile"])
def test_image_generate_probe_is_available_under_multiplex(hosted, params):
    assert _probe(params) == {"available": True}


def test_unscoped_backend_read_still_fails_closed(hosted):
    """Control: the same read outside any scope must keep raising (isolation is not weakened)."""
    from agent.secret_scope import UnscopedSecretError

    with pytest.raises(UnscopedSecretError):
        _ScopedReadProvider().is_available()


@pytest.mark.parametrize("params", [{"profile": "bot"}, {"session_id": "bot-sid"}], ids=["profile", "session"])
def test_image_is_generated_with_the_requested_profiles_key_and_home(hosted, monkeypatch, params):
    """The provider sees the credential and the home of the profile the request belongs to, so the
    picture is billed to and cached under that profile, not the launch one."""
    import threading

    import tools.image_generation_tool as image_tool
    from agent.secret_scope import get_secret
    from hermes_constants import get_hermes_home

    launch, bot = hosted
    (launch / ".env").write_text("IMAGE_ACCOUNT=launch\n", encoding="utf-8")
    (bot / ".env").write_text("IMAGE_ACCOUNT=bot\n", encoding="utf-8")
    seen: list[tuple] = []

    class Provider(_ScopedReadProvider):
        def generate(self, **_kwargs) -> dict:
            home = Path(get_hermes_home())
            seen.append((get_secret("IMAGE_ACCOUNT"), home))
            (home / "out.png").write_bytes(b"png")
            return {"success": True, "image": str(home / "out.png")}

    monkeypatch.setattr(image_tool, "_get_plugin_provider", lambda name, force=False: Provider())
    monkeypatch.setitem(server._sessions, "bot-sid", {"session_key": "k", "profile_home": str(bot)})
    frames: list[dict] = []
    done = threading.Event()

    class Client:
        def write(self, frame: dict) -> bool:
            frames.append(frame)
            done.set()
            return True

    request = {"jsonrpc": "2.0", "id": 1, "method": "image.generate", "params": {"prompt": "a robot", **params}}
    if (reply := server.dispatch(request, Client())) is None:  # a long handler answers from the pool
        assert done.wait(20)
        reply = frames[0]
    assert reply["result"]["success"] is True, reply
    assert seen == [("bot", bot)]
