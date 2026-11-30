"""Tests for gateway.whatsapp_identity alias resolution path."""

import json

from gateway.authz_mixin import _principal_matches_allowlist
from gateway.config import Platform
from gateway.run import _profile_runtime_scope
from gateway.session import SessionSource
from gateway import whatsapp_identity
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


def test_routed_profile_resolves_lids_only_against_the_serving_bridges_session_dir(tmp_path, monkeypatch):
    # Stores that disagree about a LID must not union into extra authorization aliases: only the
    # dir of the bridge serving the message counts, including a custom session_path.
    monkeypatch.setattr(whatsapp_identity, "_BRIDGE_SESSION_DIRS", {})
    lid = "999999999999999"
    launch_home = tmp_path / "owner-home"
    profile_home = launch_home / "profiles" / "work"
    bridge_dir = tmp_path / "custom-wa-session"
    for session_dir, phone in (
        (launch_home / "platforms" / "whatsapp" / "session", "15550000001"),
        (profile_home / "platforms" / "whatsapp" / "session", "15550000002"),
        (bridge_dir, "15550000003"),
    ):
        session_dir.mkdir(parents=True)
        (session_dir / f"lid-mapping-{lid}_reverse.json").write_text(
            json.dumps(f"{phone}@s.whatsapp.net"), encoding="utf-8"
        )
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    whatsapp_identity.register_bridge_session_dir(launch_home, bridge_dir)

    def allowed(phone: str) -> bool:
        source = SessionSource(platform=Platform.WHATSAPP, user_id=f"{lid}@lid", chat_id="g@g.us",
                               chat_type="group", profile="work")
        return _principal_matches_allowlist(source, f"{lid}@lid", {phone})

    with _profile_runtime_scope(profile_home, hydrate_secrets=False):
        assert allowed("15550000003") is True
        assert allowed("15550000001") is False
        assert allowed("15550000002") is False
