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


def _write_policy(home: Path, *, enabled: object, domains: list[str] | None = None, **extra) -> None:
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
    website_policy._last_managed_layer = {}
    yield
    website_policy._cached_policy = None
    website_policy._cached_policy_path = None
    website_policy._cached_policy_time = 0.0
    website_policy._last_good_policies.clear()
    website_policy._last_managed_layer = {}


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


@pytest.mark.parametrize("broken", _BROKEN_CONFIGS[1:])
def test_broken_managed_config_keeps_the_managed_rules_and_follows_the_profile(tmp_path, monkeypatch, broken):
    managed, home = tmp_path / "managed", tmp_path / "profile"
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    _write_policy(managed, enabled=True, domains=["managed.test"])
    home.mkdir()
    (home / "list.txt").write_text("shared.test\n", encoding="utf-8")
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")

    def blocked(host: str) -> bool:
        _expire_cache()
        return website_policy.check_website_access(f"https://{host}") is not None

    with _profile(home):
        assert blocked("managed.test")

        (managed / "config.yaml").write_bytes(broken)
        assert blocked("managed.test")
        assert not blocked("shared.test")

        # The profile's own edits still count, and breaking its file too loses neither set of rules.
        _write_policy(home, enabled=True, shared_files=["list.txt"])
        assert blocked("shared.test") and blocked("managed.test")
        (home / "config.yaml").write_bytes(broken)
        assert blocked("shared.test") and blocked("managed.test")

        _write_policy(home, enabled=False)
        _write_policy(managed, enabled=True, domains=["other.test"])
        assert blocked("other.test") and not blocked("managed.test")

        # Rules the administrator took out do not come back with the next broken edit.
        (managed / "config.yaml").write_text("{}\n", encoding="utf-8")
        assert not blocked("other.test")
        (managed / "config.yaml").write_bytes(broken)
        assert not blocked("other.test")


@pytest.mark.parametrize("broken", [*_BROKEN_CONFIGS[1:], pytest.param(b"a: &a [*a]\n", id="self-reference")])
def test_managed_config_broken_from_the_start_leaves_the_profile_rules_on(tmp_path, monkeypatch, broken):
    managed, home = tmp_path / "managed", tmp_path / "profile"
    managed.mkdir()
    (managed / "config.yaml").write_bytes(broken)
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    _write_policy(home, enabled=True, domains=["blocked.test"])

    with _profile(home):
        assert website_policy.check_website_access("https://blocked.test") is not None


def test_managed_rules_removed_while_the_profile_config_is_broken_stay_removed(tmp_path, monkeypatch):
    managed, home = tmp_path / "managed", tmp_path / "profile"
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    _write_policy(managed, enabled=True, domains=["managed.test"])
    home.mkdir()

    with _profile(home):
        assert website_policy.check_website_access("https://managed.test") is not None
        for path, content in (
            (home, "security: [unclosed\n"), (managed, "{}\n"), (managed, "security: [unclosed\n"), (home, "{}\n"),
        ):
            (path / "config.yaml").write_text(content, encoding="utf-8")
            _expire_cache()
            result = website_policy.check_website_access("https://managed.test")
        assert result is None


def test_managed_section_of_a_wrong_type_is_not_kept(tmp_path, monkeypatch):
    managed, home = tmp_path / "managed", tmp_path / "profile"
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed.mkdir()
    (managed / "config.yaml").write_text("security: {website_blocklist: {domains: managed.test}}\n", encoding="utf-8")
    _write_policy(home, enabled=True, domains=["blocked.test"])

    with _profile(home):
        website_policy.check_website_access("https://blocked.test")
        (managed / "config.yaml").write_text("security: [unclosed\n", encoding="utf-8")
        assert website_policy.check_website_access("https://blocked.test") is not None


def test_kept_managed_rules_are_the_newest_for_every_profile(tmp_path, monkeypatch):
    managed = tmp_path / "managed"
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    _write_policy(managed, enabled=True, domains=["old.test"])

    def blocked(name: str, host: str) -> bool:
        _expire_cache()
        with _profile(tmp_path / name):
            return website_policy.check_website_access(f"https://{host}") is not None

    assert blocked("busy", "old.test") and blocked("idle", "old.test")
    _write_policy(managed, enabled=True, domains=["${POLICY_HOST}"])
    monkeypatch.setenv("POLICY_HOST", "busy.test")
    assert blocked("busy", "busy.test")

    # The idle profile never saw the edit itself; a reference takes the value it has for the profile that asks.
    (managed / "config.yaml").write_text("security: [unclosed\n", encoding="utf-8")
    monkeypatch.setenv("POLICY_HOST", "idle.test")
    assert blocked("idle", "idle.test")
    assert not blocked("idle", "old.test") and not blocked("idle", "busy.test")


@pytest.mark.parametrize(
    ("enabled", "still_blocked"),
    [("false", False), (" Off ", False), ("no", False), (0, False), ("maybe", True), ([], True)],
)
def test_enabled_written_as_another_false_value_turns_an_active_blocklist_off(tmp_path, enabled, still_blocked):
    home = tmp_path / "profile"
    _write_policy(home, enabled=True, domains=["blocked.test"])

    with _profile(home):
        assert website_policy.check_website_access("https://blocked.test") is not None
        _write_policy(home, enabled=enabled, domains=["blocked.test"])
        _expire_cache()
        assert (website_policy.check_website_access("https://blocked.test") is not None) is still_blocked
