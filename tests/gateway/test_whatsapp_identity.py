"""Tests for gateway.whatsapp_identity alias resolution path."""

import json

from gateway.authz_mixin import _principal_matches_allowlist
from gateway.config import Platform
from gateway.run import _profile_runtime_scope
from gateway.session import SessionSource
from gateway.whatsapp_identity import expand_whatsapp_aliases


def test_aliases_resolve_on_modern_platforms_layout(tmp_path, monkeypatch):
    tmp_home = tmp_path / "hermes-home"
    mapping_dir = tmp_home / "platforms" / "whatsapp" / "session"
    mapping_dir.mkdir(parents=True, exist_ok=True)
    (mapping_dir / "lid-mapping-999999999999999.json").write_text(
        json.dumps("15551234567@s.whatsapp.net"),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(tmp_home))

    assert expand_whatsapp_aliases("999999999999999@lid") == {
        "999999999999999",
        "15551234567",
    }


def test_routed_profile_authorizes_allowlisted_phone_sent_as_lid(tmp_path, monkeypatch):
    # Multiplexed host (#135139): the bridge writes lid-mapping files under the gateway's
    # launch home, while authorization runs inside the routed profile's real runtime scope,
    # whose own platforms/whatsapp/session dir does not exist.
    launch_home = tmp_path / "owner-home"
    mapping_dir = launch_home / "platforms" / "whatsapp" / "session"
    mapping_dir.mkdir(parents=True)
    (mapping_dir / "lid-mapping-999999999999999_reverse.json").write_text(
        json.dumps("15551234567@s.whatsapp.net"),
        encoding="utf-8",
    )
    profile_home = launch_home / "profiles" / "work"
    profile_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))

    def allowed(user_id: str) -> bool:
        source = SessionSource(platform=Platform.WHATSAPP, user_id=user_id, chat_id="g@g.us",
                               chat_type="group", profile="work")
        return _principal_matches_allowlist(source, user_id, {"15551234567"})

    with _profile_runtime_scope(profile_home, hydrate_secrets=False):
        assert allowed("999999999999999@lid") is True
        assert allowed("777777777777777@lid") is False  # unmapped sender stays denied


def test_aliases_still_resolve_when_only_the_scoped_dir_has_mappings(tmp_path, monkeypatch):
    # Both candidates are probed, not just the last one: a mapping living only in the scoped
    # dir must still resolve while the launch home has an empty session dir of its own.
    profile_home = tmp_path / "profile-home"
    mapping_dir = profile_home / "platforms" / "whatsapp" / "session"
    mapping_dir.mkdir(parents=True)
    (mapping_dir / "lid-mapping-999999999999999.json").write_text(
        json.dumps("15551234567@s.whatsapp.net"),
        encoding="utf-8",
    )
    launch_home = tmp_path / "owner-home"
    (launch_home / "platforms" / "whatsapp" / "session").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))

    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    token = set_hermes_home_override(str(profile_home))
    try:
        assert expand_whatsapp_aliases("999999999999999@lid") == {
            "999999999999999",
            "15551234567",
        }
    finally:
        reset_hermes_home_override(token)
