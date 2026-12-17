"""A platform this boot will not start keeps no entry from an earlier gateway process (#99760)."""

import json

import pytest

from gateway import status
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.run import GatewayRunner

_OLD_ERROR = {
    "state": "retrying", "error_code": "email_imap_connect_error", "error_message": "IMAP connection failed",
    "updated_at": "2026-09-03T14:50:54+00:00", "writer_pid": 5085,
}


@pytest.fixture
def state_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "gateway_state.json"
    path.write_text(json.dumps({"platforms": {
        "telegram": {"state": "fatal", "error_code": "telegram_token_lock"},
        "email": _OLD_ERROR, "discord": _OLD_ERROR, "reviewer:slack": _OLD_ERROR,
    }}), encoding="utf-8")
    return path


def test_only_platforms_this_boot_starts_keep_their_entry(state_file):
    status.write_runtime_status(clear_profile_platforms=True, boot_platforms={"telegram"}, reload_existing=True)

    assert status.read_runtime_status()["platforms"] == {
        "telegram": {"state": "fatal", "error_code": "telegram_token_lock"}}


def test_a_later_update_does_not_bring_the_entry_back(state_file):
    status.write_runtime_status(clear_profile_platforms=True, boot_platforms={"telegram"}, reload_existing=True)
    status.write_runtime_status(platform="telegram", platform_state="connected")

    assert set(status.read_runtime_status()["platforms"]) == {"telegram"}


@pytest.mark.asyncio
async def test_gateway_start_drops_disabled_and_removed_platforms(state_file, monkeypatch):
    """The real startup write: email is switched off, discord is gone from the config."""
    class Started(BaseException):
        """Stops ``start()`` at its initial status write (``start()`` swallows ``Exception`` there)."""

    real = status.write_runtime_status

    def write(**fields):
        real(**fields)
        if fields.get("gateway_state") == "starting":
            raise Started

    # ``hermes gateway run`` records the multiplex decision before it builds the runner; that write is
    # what carries the previous process's entries into this one.
    status.write_runtime_status(multiplex_standalone_reason=None)
    monkeypatch.setattr(status, "write_runtime_status", write)
    runner = GatewayRunner(GatewayConfig(platforms={
        Platform.TELEGRAM: PlatformConfig(enabled=True, token="123:abc"),
        Platform.EMAIL: PlatformConfig(enabled=False),
    }))

    with pytest.raises(Started):
        await runner.start()

    assert set(status.read_runtime_status()["platforms"]) == {"telegram"}
