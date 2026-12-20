"""Generated image delivery is independent of terminal cache mounts."""

import json

import pytest

from tools.image_generation_tool import _postprocess_image_generate_result


@pytest.mark.parametrize("persistent", [False, True])
def test_docker_generated_image_path(monkeypatch, tmp_path, persistent):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", str(persistent))
    image = tmp_path / "cache/generated/example.png"
    image.parent.mkdir(parents=True, exist_ok=True)
    image.touch()
    raw = json.dumps({"success": True, "image": str(image)})
    result = json.loads(_postprocess_image_generate_result(raw, "example"))
    assert result["image"] == str(image)
    if persistent:
        assert result["agent_visible_image"] == "/root/.hermes/cache/generated/example.png"
    else:
        assert "agent_visible_image" not in result
