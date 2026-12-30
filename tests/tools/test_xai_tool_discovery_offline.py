"""#178544: listing the tools of any chat never refreshes the xAI sign-in, which blocked every other chat."""
import base64
import json
import time

import pytest


def _jwt(claims):
    return ".".join(base64.urlsafe_b64encode(json.dumps(part).encode()).decode().rstrip("=")
                    for part in ({"alg": "none"}, claims, {}))


@pytest.mark.parametrize("toolset, tool", [
    ("x_search", "x_search"), ("video_gen", "video_generate"), ("image_gen", "image_generate"), ("tts", "text_to_speech"),
])
def test_an_expired_xai_sign_in_lists_the_tool_without_a_refresh(toolset, tool, tmp_path, monkeypatch):
    from hermes_cli import auth_xai
    from hermes_cli.plugins import discover_plugins
    from tools.schemas import get_tool_definitions

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    (tmp_path / "auth.json").write_text(json.dumps({"version": 1, "providers": {"xai-oauth": {"tokens": {
        "access_token": _jwt({"exp": int(time.time()) - 3600}), "refresh_token": "r"}}}}), encoding="utf-8")
    (tmp_path / "config.yaml").write_text(
        "".join(f"{name}:\n  provider: xai\n" for name in ("tts", "image_gen", "video_gen"))
        + "tools:\n  tool_search:\n    enabled: 'off'\n", encoding="utf-8")
    refreshes = []

    def refresh(*args, **kwargs):
        refreshes.append(args)
        raise RuntimeError("offline")

    monkeypatch.setattr(auth_xai, "refresh_xai_oauth_pure", refresh)
    discover_plugins()
    names = {d["function"]["name"] for d in get_tool_definitions(enabled_toolsets=[toolset], quiet_mode=True)}
    assert refreshes == []
    assert tool in names
