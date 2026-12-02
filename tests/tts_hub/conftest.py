"""tts_hub tests: every test runs against a throwaway TTS_HUB_HOME, never the real one."""

import os
from pathlib import Path

import pytest


@pytest.fixture
def hub_home(tmp_path, monkeypatch):
    """Point TTS_HUB_HOME at a temp dir so no test ever touches the real Hermes home.

    ``config.home()`` appends ``/tts-hub`` itself, so the env var must name the PARENT."""
    monkeypatch.setenv("TTS_HUB_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_HOME", raising=False)
    return tmp_path / "tts-hub"


@pytest.fixture
def sample_text():
    return (
        "# 作業報告\n\n"
        "ビルドが完了しました。テストは 12 件すべて成功しました。\n\n"
        "- 修正したファイル: `tts_hub/shaping.py`\n"
        "- 追加したテスト: 8 件\n\n"
        "```python\n"
        "print('secret code')\n"
        "```\n\n"
        "詳細は https://example.com/report/123 を見てください。\n"
    )
