"""Regression tests for website-policy cache scope and TTL."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import pytest

import hermes_yaml as yaml
from tools import website_policy
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


@contextmanager
def _profile(home: Path):
    token = set_hermes_home_override(home)
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def _write_policy(home: Path, *, enabled: bool, domains: list[str] | None = None, **extra) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "security": {
                    "website_blocklist": {
                        "enabled": enabled,
                        "domains": domains or [],
                        **extra,
                    }
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


@pytest.fixture(autouse=True)
def _reset_website_policy_cache():
    website_policy._cached_policy = None
    website_policy._cached_policy_path = None
    website_policy._cached_policy_time = 0.0
    website_policy._last_good_policies.clear()
    yield
    website_policy._cached_policy = None
    website_policy._cached_policy_path = None
    website_policy._cached_policy_time = 0.0
    website_policy._last_good_policies.clear()


@pytest.mark.parametrize("profile_config", [False, True])
def test_managed_blocklist_applies_with_or_without_profile_config(tmp_path, monkeypatch, profile_config):
    managed = tmp_path / "managed"
    _write_policy(managed, enabled=True, domains=["managed.test"])
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    home = tmp_path / "profile"
    home.mkdir()
    if profile_config:
        (home / "blocked.txt").write_text("shared.test\n", encoding="utf-8")
        _write_policy(home, enabled=False, domains=["profile.test"], shared_files=["blocked.txt"])

    with _profile(home):
        assert website_policy.check_website_access("https://managed.test") is not None
        assert website_policy.check_website_access("https://profile.test") is None
        if profile_config:
            assert website_policy.check_website_access("https://shared.test") is not None


def test_disabled_fast_path_does_not_cross_profile_boundary(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_policy(first, enabled=False)
    _write_policy(second, enabled=True, domains=["blocked.test"])

    with _profile(first):
        assert website_policy.check_website_access("https://blocked.test") is None

    with _profile(second):
        result = website_policy.check_website_access("https://blocked.test")

    assert result is not None
    assert result["rule"] == "blocked.test"


def test_disabled_fast_path_respects_cache_ttl(tmp_path):
    home = tmp_path / "profile"
    _write_policy(home, enabled=False)

    with _profile(home):
        assert website_policy.check_website_access("https://blocked.test") is None

        _write_policy(home, enabled=True, domains=["blocked.test"])
        website_policy._cached_policy_time -= website_policy._CACHE_TTL_SECONDS + 1

        result = website_policy.check_website_access("https://blocked.test")

    assert result is not None
    assert result["rule"] == "blocked.test"


def _expire_cache() -> None:
    website_policy._cached_policy_time -= website_policy._CACHE_TTL_SECONDS + 1


_BROKEN_CONFIGS = [
    pytest.param(b"security:\n  website_blocklist:\n    enabled: true\n    domains: blocked.test\n", id="section"),
    pytest.param(b"security: [unclosed\n", id="yaml"),
    pytest.param(b"security: \xff\xfe\n", id="encoding"),
]


@pytest.mark.parametrize("broken", _BROKEN_CONFIGS)
def test_unreadable_section_keeps_the_rules_read_last(tmp_path, broken):
    home = tmp_path / "profile"
    _write_policy(home, enabled=True, domains=["blocked.test"])

    with _profile(home):
        assert website_policy.check_website_access("https://blocked.test") is not None

        (home / "config.yaml").write_bytes(broken)
        _expire_cache()
        assert website_policy.check_website_access("https://blocked.test") is not None
        assert website_policy.check_website_access("https://other.test") is None

        _write_policy(home, enabled=True, domains=["other.test"])
        assert website_policy.check_website_access("https://blocked.test") is None
        assert website_policy.check_website_access("https://other.test") is not None


@pytest.mark.parametrize("broken", _BROKEN_CONFIGS)
def test_explicit_config_path_raises_instead_of_using_older_rules(tmp_path, broken):
    home = tmp_path / "profile"
    config = home / "config.yaml"
    _write_policy(home, enabled=True, domains=["blocked.test"])

    with _profile(home):
        assert website_policy.check_website_access("https://blocked.test") is not None
        config.write_bytes(broken)
        with pytest.raises((website_policy.WebsitePolicyError, UnicodeDecodeError)):
            website_policy.check_website_access("https://blocked.test", config_path=config)


@pytest.mark.parametrize("broken", _BROKEN_CONFIGS)
def test_unreadable_section_never_borrows_another_profiles_rules(tmp_path, broken):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_policy(first, enabled=True, domains=["blocked.test"])
    second.mkdir()
    (second / "config.yaml").write_bytes(broken)

    with _profile(first):
        assert website_policy.check_website_access("https://blocked.test") is not None
    with _profile(second):
        assert website_policy.check_website_access("https://blocked.test") is None

    # The other profile's check in between must not cost the first one its rules.
    _write_policy(second, enabled=False)
    with _profile(second):
        assert website_policy.check_website_access("https://blocked.test") is None
    (first / "config.yaml").write_bytes(broken)
    with _profile(first):
        assert website_policy.check_website_access("https://blocked.test") is not None
