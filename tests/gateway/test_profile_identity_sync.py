"""Unit tests for shared profile identity helpers."""
from __future__ import annotations

from pathlib import Path
import pytest

from gateway.profile_identity_sync import (
    default_state_path,
    extract_display_name,
    find_profile_avatar,
    is_profile_identity_sync_enabled,
    load_profile_identity,
    load_sync_state,
    plan_identity_sync,
    save_sync_state,
    sync_profile_identity_now,
)


def test_find_profile_avatar_prefers_configured_extension_order(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    assets.mkdir(parents=True)
    (assets / "avatar.webp").write_bytes(b"webp-data")
    (assets / "avatar.png").write_bytes(b"png-data")

    found = find_profile_avatar(tmp_path)
    assert found == assets / "avatar.png"


def test_extract_display_name_prefers_bot_mode_title_and_normalizes_whitespace() -> None:
    name = extract_display_name(
        {
            "display_name": "Fallback Name",
            "bot_mode": {"title": "  Hermes   Bot  "},
        }
    )
    assert name == "Hermes Bot"


def test_plan_identity_sync_skips_unchanged_and_supports_force(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    assets.mkdir(parents=True)
    (assets / "avatar.png").write_bytes(b"same-avatar")

    identity = load_profile_identity(
        tmp_path,
        profile_name="alpha",
        metadata={"display_name": "Alpha Bot"},
    )
    state_file = default_state_path(tmp_path)

    first_plan = plan_identity_sync(identity, {}, "telegram")
    assert first_plan.sync_display_name is True
    assert first_plan.sync_avatar is True

    save_sync_state(
        state_file,
        {
            "telegram": {
                "display_name_hash": first_plan.next_display_name_hash,
                "avatar_hash": first_plan.next_avatar_hash,
            }
        },
    )
    saved_state = load_sync_state(state_file)

    second_plan = plan_identity_sync(identity, saved_state, "telegram")
    assert second_plan.sync_display_name is False
    assert second_plan.sync_avatar is False

    forced_plan = plan_identity_sync(identity, saved_state, "telegram", force=True)
    assert forced_plan.sync_display_name is True
    assert forced_plan.sync_avatar is True


def test_profiles_keep_isolated_state_files(tmp_path: Path) -> None:
    p1 = tmp_path / "profiles" / "one"
    p2 = tmp_path / "profiles" / "two"
    p1.mkdir(parents=True)
    p2.mkdir(parents=True)

    assert default_state_path(p1) != default_state_path(p2)
    assert default_state_path(p1).parent == p1
    assert default_state_path(p2).parent == p2


@pytest.mark.asyncio
async def test_sync_now_respects_opt_in_and_isolates_platform_errors(tmp_path: Path) -> None:
    assert is_profile_identity_sync_enabled({}) is False
    assert is_profile_identity_sync_enabled({"gateway": {"sync_profile_identity": True}}) is True

    async def ok_handler(_profile_dir: Path, **_kwargs: object) -> dict[str, object]:
        return {"enabled": True, "display_name_synced": True, "avatar_synced": False, "errors": []}

    async def broken_handler(_profile_dir: Path, **_kwargs: object) -> dict[str, object]:
        raise RuntimeError("boom")

    disabled_res = await sync_profile_identity_now(
        tmp_path,
        {"telegram": ok_handler},
        config={},
    )
    assert disabled_res["telegram"]["enabled"] is False

    enabled_res = await sync_profile_identity_now(
        tmp_path,
        {"telegram": ok_handler, "matrix": broken_handler},
        config={"gateway": {"sync_profile_identity": True}},
    )
    assert enabled_res["telegram"]["display_name_synced"] is True
    assert "handler:RuntimeError" in enabled_res["matrix"]["errors"]
