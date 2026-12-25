"""The Node sidecar (networked, third-party npm deps) gets its own settings, not Hermes' other credentials."""

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.photon import adapter as photon_adapter

_OTHER_CREDENTIALS = ("OPENAI_API_KEY", "TELEGRAM_BOT_TOKEN", "GH_TOKEN", "GATEWAY_RELAY_SECRET")
_SIDECAR_OPTIONS = {
    "PHOTON_TELEMETRY": "true", "PHOTON_READ_RECEIPTS": "false", "PHOTON_PROBE_SPACE_ID": "space",
    "PHOTON_MAX_INLINE_ATTACHMENT_BYTES": "1024", "PHOTON_STREAM_SILENCE_PROBE_MS": "5",
    "HTTPS_PROXY": "http://127.0.0.1:3128", "NODE_EXTRA_CA_CERTS": "/etc/ca.pem",
}


@pytest.mark.asyncio
async def test_sidecar_env_drops_other_credentials_and_keeps_its_own_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("PHOTON_PROJECT_ID", "project")
    monkeypatch.setenv("PHOTON_PROJECT_SECRET", "project-secret")
    for name in _OTHER_CREDENTIALS:
        monkeypatch.setenv(name, "tok-TEST")
    for name, value in _SIDECAR_OPTIONS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(photon_adapter, "find_node_executable", lambda _name: "/pm/node")
    monkeypatch.setattr(photon_adapter, "_check_sidecar_node", lambda *_args: None)
    adapter = photon_adapter.PhotonAdapter(PlatformConfig(enabled=True, token="", extra={}))

    async def skip(*_args):
        return None

    for step in ("_ensure_sidecar_deps", "_reap_stale_sidecar", "_apply_spectrum_patch"):
        monkeypatch.setattr(adapter, step, skip)
    spawned = {}

    def popen(_cmd, **kwargs):
        spawned.update(kwargs["env"])
        raise FileNotFoundError("stop after the spawn")

    monkeypatch.setattr(photon_adapter.subprocess, "Popen", popen)
    with pytest.raises(photon_adapter.PhotonSidecarStartupError):
        await adapter._start_sidecar()

    assert [name for name in _OTHER_CREDENTIALS if name in spawned] == []
    assert {name: spawned.get(name) for name in _SIDECAR_OPTIONS} == _SIDECAR_OPTIONS
    assert (spawned["PHOTON_PROJECT_ID"], spawned["PHOTON_PROJECT_SECRET"]) == ("project", "project-secret")
    assert spawned["PHOTON_SIDECAR_TOKEN"] == adapter._sidecar_token
    assert spawned["PATH"]
