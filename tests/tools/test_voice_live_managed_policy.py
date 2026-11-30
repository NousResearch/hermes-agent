"""Offline billing-policy resolution; no credentials or transports are needed."""

import pytest

from hermes_cli.config import load_config
from tools import voice_live


@pytest.fixture
def managed(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("voice: {gpt_live: {auth: api}}")
    directory = tmp_path / "managed"
    directory.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(directory))
    return directory / "config.yaml"


@pytest.mark.parametrize("document", [b"voice: [", b"[]", b"false", b"\xff", None])
def test_bad_overlay_is_not_absent_for_voice(managed, document, monkeypatch):
    if document is None:
        managed.mkdir()  # deterministic read error even when running as root
    else:
        managed.write_bytes(document)
    # Ordinary config readers remain tolerant, and cannot prime a permissive voice cache.
    assert load_config()["voice"]["gpt_live"]["auth"] == "api"
    def unexpected(*args, **kwargs):
        pytest.fail("credential lookup before policy was resolved")

    monkeypatch.setattr(voice_live, "_resolve_credentials", unexpected)
    monkeypatch.setattr(voice_live, "_subscription_credentials", unexpected)
    for operation in (voice_live.resolve_gpt_live_status, lambda: voice_live.create_webrtc_session("offer")):
        with pytest.raises(ValueError, match="Cannot read GPT-Live billing configuration"):
            operation()


def test_absent_user_policy_is_distinct_from_broken_link(tmp_path, managed):
    user = tmp_path / "config.yaml"
    user.unlink()
    assert "audio" in voice_live.build_session_config()
    user.symlink_to(tmp_path / "missing-policy.yaml")
    with pytest.raises(ValueError, match="Cannot read GPT-Live billing configuration"):
        voice_live.build_session_config()


def test_absent_and_valid_overlay(managed):
    assert "audio" in voice_live.build_session_config()
    managed.write_text("voice: {gpt_live: {auth: subscription}}")
    assert "audio" not in voice_live.build_session_config()


def test_read_failure_after_success_is_not_cached(managed, monkeypatch):
    from pathlib import Path

    managed.write_text("voice: {gpt_live: {auth: subscription}}")
    assert load_config()["voice"]["gpt_live"]["auth"] == "subscription"
    assert "audio" not in voice_live.build_session_config()
    read_text = Path.read_text

    def unreadable(path, *args, **kwargs):
        if path == managed:
            raise PermissionError("private detail")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", unreadable)
    with pytest.raises(ValueError, match="^Cannot read GPT-Live billing configuration; no session was started$"):
        voice_live.build_session_config()
