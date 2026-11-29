"""vision.attach_max_dimension: opt-in downscale of user-attached images (off = native bytes)."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import pytest

PIL = pytest.importorskip("PIL.Image")

from agent.image_routing import _file_to_data_url


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    for var in ("HOME", "USERPROFILE", "LOCALAPPDATA"):
        monkeypatch.setenv(var, str(home))
    monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
    img = tmp_path / "big.png"
    PIL.effect_noise((2232, 2484), 64).convert("RGB").save(img)
    return img


def _set_cap(monkeypatch, cap):
    import tools.vision_tools_history_budget as budget

    real = budget._cfg_vision
    monkeypatch.setattr(budget, "_cfg_vision",
                        lambda key, default=None: cap if key == "attach_max_dimension" else real(key, default))


def test_cap_downscales_attachment(sandbox: Path, monkeypatch):
    _set_cap(monkeypatch, 1568)
    original = sandbox.read_bytes()
    url = _file_to_data_url(sandbox)
    assert url.startswith("data:image/jpeg;base64,")
    with PIL.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as out:
        assert max(out.size) <= 1568
    assert sandbox.read_bytes() == original


def test_unset_keeps_native_bytes(sandbox: Path, monkeypatch):
    _set_cap(monkeypatch, 0)
    url = _file_to_data_url(sandbox)
    assert url == "data:image/png;base64," + base64.b64encode(sandbox.read_bytes()).decode("ascii")
