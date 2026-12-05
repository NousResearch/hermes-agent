"""Unit tests for gateway.slash_access — per-platform slash command access control.

Tests the pure policy resolver (no gateway plumbing). Integration tests that
exercise the dispatch site live in test_slash_access_dispatch.py.
"""
from __future__ import annotations

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.session import SessionSource
from gateway.slash_access import (
    policy_for_source,
    policy_from_extra,
)


# ---------------------------------------------------------------------------
# policy_from_extra — input normalization + scope resolution
# ---------------------------------------------------------------------------


class TestPolicyFromExtra:

    def test_disabled_policy_treats_anyone_as_admin(self):
        # When gating is off, downstream code uses is_admin/can_run uniformly.
        # Both must short-circuit to True so existing behavior is preserved.
        p = policy_from_extra({}, "dm")
        assert p.is_admin("anyone") is True
        assert p.can_run("anyone", "stop") is True


    def test_id_coercion_ints_become_strings(self):
        # YAML often loads numeric IDs as ints; we stringify on ingest.
        p = policy_from_extra({"allow_admin_from": [12345, 67890]}, "dm")
        assert p.admin_user_ids == frozenset({"12345", "67890"})
        assert p.is_admin("12345") is True
        assert p.is_admin(12345) is True  # is_admin also stringifies


    def test_command_coercion_strips_leading_slash_and_lowercases(self):
        p = policy_from_extra(
            {
                "allow_admin_from": ["111"],
                "user_allowed_commands": ["/Status", "MODEL", "/help"],
            },
            "dm",
        )
        assert p.user_allowed_commands == frozenset({"status", "model", "help"})


    def test_dm_admin_does_not_imply_group_admin(self):
        # Admin lists are scope-specific. DM admin must not auto-promote in groups.
        extra = {"allow_admin_from": ["111"]}
        dm = policy_from_extra(extra, "dm")
        assert dm.is_admin("111") is True
        # Group has no admin list set → gating disabled in groups → "111"
        # gets unrestricted access, but that's the backward-compat fallback,
        # not implicit admin promotion. The distinction matters when the
        # group DOES have an admin list set:
        extra2 = {
            "allow_admin_from": ["111"],
            "group_allow_admin_from": ["222"],
        }
        gp2 = policy_from_extra(extra2, "group")
        assert gp2.is_admin("111") is False
        assert gp2.is_admin("222") is True


# ---------------------------------------------------------------------------
# policy_for_source — wires GatewayConfig + SessionSource together
# ---------------------------------------------------------------------------


class TestPolicyForSource:


    def test_dm_chat_type_resolves_to_dm_scope(self):
        cfg = GatewayConfig(
            platforms={
                Platform.DISCORD: PlatformConfig(
                    enabled=True,
                    extra={
                        "allow_admin_from": ["111"],
                        "user_allowed_commands": ["status"],
                        "group_allow_admin_from": ["222"],
                        "group_user_allowed_commands": ["help"],
                    },
                )
            }
        )
        dm_src = SessionSource(
            platform=Platform.DISCORD, chat_id="A", chat_type="dm", user_id="111"
        )
        p = policy_for_source(cfg, dm_src)
        assert p.is_admin("111") is True
        assert p.can_run("999", "status") is True
        assert p.can_run("999", "help") is True  # always-allowed floor
        assert p.can_run("999", "kanban") is False


    def test_no_admin_list_for_dm_means_unrestricted_in_dm(self):
        # Group has admin list, DM does not → DM gating disabled, group active.
        cfg = GatewayConfig(
            platforms={
                Platform.DISCORD: PlatformConfig(
                    enabled=True,
                    extra={"group_allow_admin_from": ["222"]},
                )
            }
        )
        dm_src = SessionSource(
            platform=Platform.DISCORD, chat_id="A", chat_type="dm", user_id="999"
        )
        grp_src = SessionSource(
            platform=Platform.DISCORD, chat_id="G", chat_type="group", user_id="999"
        )
        dm_p = policy_for_source(cfg, dm_src)
        grp_p = policy_for_source(cfg, grp_src)
        assert dm_p.enabled is False
        assert dm_p.can_run("999", "stop") is True  # backward compat
        assert grp_p.enabled is True
        assert grp_p.can_run("999", "stop") is False  # gated


@pytest.mark.parametrize(
    ("extra", "chat_type", "admin", "gated"),
    [
        # DM-only gated: blank used to fall into the ungated group scope (#116282).
        ({"allow_admin_from": ["111"]}, "", "111", True),
        ({"allow_admin_from": ["111"]}, None, "111", True),
        # Mirror image keeps the gated scope; ungated stays ungated.
        ({"group_allow_admin_from": ["222"]}, "", "222", True),
        ({}, "", None, False),
    ],
)
def test_blank_chat_type_resolves_to_the_gated_scope(extra, chat_type, admin, gated):
    """A blank/None chat_type (relay frames may carry ""/null, restored rows keep a
    stored empty value) must resolve to whichever scope is gated, never to an
    ungated allow-everything scope (#116282)."""
    cfg = GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(enabled=True, extra=extra)})
    src = SessionSource(platform=Platform.DISCORD, chat_id="A", chat_type=chat_type, user_id="999")
    p = policy_for_source(cfg, src)
    assert p.enabled is gated
    assert p.can_run("999", "stop") is (not gated)
    if admin is not None:
        assert p.is_admin(admin) is True


def test_blank_chat_type_both_scopes_gated_grants_only_the_intersection():
    """Both scopes gated + ambiguous source: a scope-specific admin or command list must not
    cross the scope boundary — the ambiguous source could be either scope."""
    extra = {
        "allow_admin_from": ["111", "dual"],
        "user_allowed_commands": ["dm-only", "shared"],
        "group_allow_admin_from": ["222", "dual"],
        "group_user_allowed_commands": ["group-only", "shared"],
    }
    cfg = GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(enabled=True, extra=extra)})
    src = SessionSource(platform=Platform.DISCORD, chat_id="A", chat_type=None, user_id="999")
    p = policy_for_source(cfg, src)
    assert p.enabled is True
    # Scope-specific admins lose admin on an ambiguous source; dual admins keep it.
    assert p.is_admin("111") is False
    assert p.is_admin("222") is False
    assert p.is_admin("dual") is True
    # Command access intersects too, beside the always-allowed floor.
    assert p.can_run("999", "dm-only") is False
    assert p.can_run("999", "group-only") is False
    assert p.can_run("999", "shared") is True
    assert p.can_run("999", "help") is True


def test_discard_is_in_the_floor_but_reset_is_not():
    """The lost-turn pause notice tells every chat user to send /discard; a gated non-admin can,
    while /new (/reset) and the rest stay admin-only unless listed."""
    p = policy_from_extra({"group_allow_admin_from": ["111"]}, "group")
    assert p.enabled
    assert p.can_run("999", "discard") is True
    assert p.can_run("999", "new") is False
    assert p.can_run("999", "stop") is False
