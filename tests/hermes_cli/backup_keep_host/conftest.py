import json
from pathlib import Path

import pytest

import hermes_cli.gateway_setup_service as service_setup

from .helpers import DST_CONFIG, _db, _write


@pytest.fixture(autouse=True)
def _no_real_gateway_service(monkeypatch):
    import hermes_cli.gateway as gateway_mod
    monkeypatch.setattr(service_setup, "ensure_gateway_service", lambda **kw: False)
    monkeypatch.setattr(gateway_mod, "_is_service_running", lambda: False)


@pytest.fixture
def homes(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    src, dst = tmp_path / "src", tmp_path / "dst"
    _write(src, "config.yaml", "model:\n  provider: openrouter\n  default: x/y\ndisplay:\n  skin: ares\n"
                               "platforms:\n  telegram:\n    enabled: true\n")
    _write(src, ".env", "OPENROUTER_API_KEY=SRC-OR\nTELEGRAM_BOT_TOKEN=SRC-TG\nNOUS_API_KEY=SRC-NOUS\n")
    _write(src, "auth.json", json.dumps({"version": 1, "active_provider": "openrouter", "providers": {
        "nous": {"access_token": "SRC-NOUS", "refresh_token": "SRC-NOUS-RT"},
        "anthropic": {"access_token": "SRC-ANT"}}}))
    _write(src, "SOUL.md", "source persona\n")
    _write(src, "memories/MEMORY.md", "source memory\n")
    _write(src, "skills/mine/SKILL.md", "# mine\n")
    _write(src, "cron/jobs.json", json.dumps({"jobs": [{"id": "srcjob"}]}))
    _db(src / "state.db", ["src-chat"])

    _write(dst, "config.yaml", DST_CONFIG)
    _write(dst, ".env", "NOUS_API_KEY=DST-NOUS\nAPI_SERVER_KEY=DST-API\nOPENROUTER_API_KEY=DST-OR\n")
    _write(dst, "auth.json", json.dumps({"version": 1, "active_provider": "nous", "providers": {
        "nous": {"access_token": "DST-NOUS", "refresh_token": "DST-NOUS-RT"}}}))
    _write(dst, "SOUL.md", "cloud persona\n")
    _write(dst, "memories/MEMORY.md", "cloud memory\n")
    _write(dst, "skills/cloud-only/SKILL.md", "# cloud only\n")
    _db(dst / "state.db", ["cloud-chat"])
    return src, dst, tmp_path
