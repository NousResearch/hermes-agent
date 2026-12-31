"""``agent.vault_login_approval``: which sites ask before a login fills, and the time-limited grants an
"Always" answer leaves behind (keyed by vault handle + exact origin, expiring, revocable)."""

from __future__ import annotations

import stat
from datetime import UTC, datetime, timedelta

import pytest

from agent.vault_login_approval import (
    LoginApprovalConfigError,
    LoginApprovalPolicy,
    LoginGrants,
    parse_site,
)
from agent.vault_store import VaultStore

T0 = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)


def _policy(sites, days=30):
    return LoginApprovalPolicy.from_vault_config({"confirm_logins": sites, "login_grant_days": days})


@pytest.mark.parametrize(
    "sites, want",
    [
        (["bank.example"], True),
        (["https://bank.example"], True),
        (["https://bank.example/login?x=1"], True),
        (["http://bank.example:8443"], True),  # scheme and port do not narrow a listed site
        (["*"], True),
        (["mail.example", "*"], True),
        (["other.example"], False),
        (["ank.example"], False),  # a suffix that is not a whole label never matches
        (["www.bank.example"], False),  # a subdomain entry does not cover the parent
        ([], False),
    ],
)
def test_which_sites_need_approval(sites, want):
    assert _policy(sites).needs_approval(["https://bank.example"]) is want


def test_a_listed_parent_covers_subdomains_and_every_bound_origin():
    policy = _policy(["bank.example"])
    assert policy.needs_approval(["https://www.bank.example"])
    assert policy.needs_approval(["https://shop.example", "https://pay.bank.example"])


@pytest.mark.parametrize("section", [
    {"confirm_logins": "*", "login_grant_days": 30},  # a bare string, not a list
    {"confirm_logins": ["not a site"], "login_grant_days": 30},
    {"confirm_logins": ["https://"], "login_grant_days": 30},
    {"confirm_logins": [7], "login_grant_days": 30},
    {"confirm_logins": [], "login_grant_days": -1},
    {"confirm_logins": [], "login_grant_days": True},
    {"confirm_logins": [], "login_grant_days": "30"},
])
def test_unenforceable_config_raises_instead_of_silently_not_asking(section):
    with pytest.raises(LoginApprovalConfigError):
        LoginApprovalPolicy.from_vault_config(section)


def test_sites_are_normalized_to_origins_and_deduplicated():
    assert parse_site(" Bank.Example ") == "https://bank.example"
    assert _policy(["bank.example", "https://bank.example/x", "*"]).sites == ("https://bank.example", "*")


@pytest.fixture
def grants(tmp_path):
    return LoginGrants(VaultStore(base_dir=tmp_path / "vault"))


def test_a_grant_covers_its_handle_on_its_origin_until_it_expires(grants):
    grants.grant("vault_1", "https://bank.example", "Bank", days=30, now=T0)
    assert grants.is_granted("vault_1", "https://bank.example", now=T0 + timedelta(days=29))
    assert not grants.is_granted("vault_1", "https://bank.example", now=T0 + timedelta(days=30))
    assert not grants.is_granted("vault_1", "https://www.bank.example", now=T0)  # exact origin only
    assert not grants.is_granted("vault_2", "https://bank.example", now=T0)


def test_regranting_renews_and_writes_drop_expired_grants(grants):
    grants.grant("vault_1", "https://bank.example", "Bank", days=1, now=T0)
    grants.grant("vault_1", "https://bank.example", "Bank", days=30, now=T0 + timedelta(days=5))
    grants.grant("vault_2", "https://mail.example", "Mail", days=1, now=T0)
    grants.grant("vault_3", "https://shop.example", "Shop", days=1, now=T0 + timedelta(days=5))
    assert sorted(g.handle for g in grants.active(now=T0 + timedelta(days=5))) == ["vault_1", "vault_3"]
    assert '"vault_2"' not in (grants._path).read_text()


def test_revoke_by_site_covers_subdomains(grants):
    grants.grant("vault_1", "https://www.bank.example", "Bank", days=30)
    grants.grant("vault_2", "https://mail.example", "Mail", days=30)
    assert [g.handle for g in grants.revoke(site="bank.example")] == ["vault_1"]
    assert [g.handle for g in grants.active()] == ["vault_2"]
    assert [g.handle for g in grants.revoke()] == ["vault_2"]
    assert grants.active() == []


def test_zero_days_is_not_a_grant(grants):
    with pytest.raises(ValueError):
        grants.grant("vault_1", "https://bank.example", "Bank", days=0)


@pytest.mark.platforms("posix")
def test_grant_and_audit_files_are_private(grants):
    grants.grant("vault_1", "https://bank.example", "Bank", days=30)
    grants.audit("approved_always", handle="vault_1", origin="https://bank.example", label="Bank")
    for path in (grants._path, grants._audit_path):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
