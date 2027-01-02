"""Tests for the website blocklist: rule matching, shared files, broken policies and the cache."""

import pytest

import hermes_yaml as yaml
from tools import website_policy
from tools.website_policy import WebsitePolicyError, check_website_access, load_website_blocklist


@pytest.fixture(autouse=True)
def fresh_policy_cache(monkeypatch):
    monkeypatch.setattr(website_policy, "_cached_policy", None)
    monkeypatch.setattr(website_policy, "_cached_policy_path", None)
    monkeypatch.setattr(website_policy, "_cached_policy_time", 0.0)


@pytest.fixture
def make_home(tmp_path, monkeypatch):
    """Create a Hermes home with the given blocklist and make it the active one."""

    def _make(name="home", **blocklist):
        home = tmp_path / name
        home.mkdir()
        _write(home / "config.yaml", {"security": {"website_blocklist": blocklist}})
        monkeypatch.setenv("HERMES_HOME", str(home))
        return home

    return _make


def _write(path, payload):
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


@pytest.mark.parametrize("rule,url,blocked", [
    ("blocked.test", "https://blocked.test/page", True),
    ("blocked.test", "https://BLOCKED.test.:8443/page", True),
    ("blocked.test", "blocked.test/page", True),
    ("blocked.test", "https://deep.sub.blocked.test", True),
    ("blocked.test", "https://notblocked.test", False),
    ("https://www.Blocked.test/path", "https://blocked.test", True),
    ("blocked.test/path", "https://blocked.test/other", True),
    ("*.blocked.test", "https://sub.blocked.test", True),
    ("*.blocked.test", "https://blocked.test", False),
    ("# blocked.test", "https://blocked.test", False),
    ("blocked.test", "", False),
    ("blocked.test", "http://", False),
])
def test_rules_match_hosts(make_home, rule, url, blocked):
    make_home(enabled=True, domains=[rule, 42, None])
    assert (check_website_access(url) is not None) is blocked


def test_a_block_names_host_rule_and_source(make_home):
    make_home(enabled=True, domains=["blocked.test"])
    result = check_website_access("https://sub.blocked.test/page")
    assert result is not None
    assert "blocked.test" in result.pop("message")
    assert result == {
        "url": "https://sub.blocked.test/page", "host": "sub.blocked.test", "rule": "blocked.test", "source": "config"}


def test_shared_files_add_rules_and_keep_their_source(make_home, tmp_path):
    home = make_home(
        enabled=True, domains=["both.test"], shared_files=["lists/team.txt", str(tmp_path / "global.txt"), "", 42])
    (home / "lists").mkdir()
    team = home / "lists" / "team.txt"
    team.write_text("# team list\n\nboth.test\nwww.team.test\nteam.test\n", encoding="utf-8")
    (tmp_path / "global.txt").write_text("global.test\n", encoding="utf-8")

    assert load_website_blocklist() == {"enabled": True, "rules": [
        {"pattern": "both.test", "source": "config"},
        {"pattern": "both.test", "source": str(team.resolve())},
        {"pattern": "team.test", "source": str(team.resolve())},
        {"pattern": "global.test", "source": str(tmp_path / "global.txt")},
    ]}


def test_an_unusable_shared_file_is_skipped_with_a_warning(make_home, caplog):
    home = make_home(enabled=True, domains=["blocked.test"], shared_files=["absent.txt", "binary.txt"])
    (home / "binary.txt").write_bytes(b"\xff\xfe\x00")

    with caplog.at_level("WARNING", logger=website_policy.__name__):
        assert check_website_access("https://blocked.test") is not None

    warnings = "\n".join(record.getMessage() for record in caplog.records)
    assert "absent.txt" in warnings
    assert "binary.txt" in warnings


@pytest.mark.parametrize("payload", [None, {"security": None}, {"security": {"website_blocklist": None}}])
def test_an_empty_section_leaves_the_blocklist_off(tmp_path, payload):
    config = tmp_path / "config.yaml"
    _write(config, payload)
    assert load_website_blocklist(config) == {"enabled": False, "rules": []}


def test_a_missing_config_leaves_the_blocklist_off(tmp_path):
    assert load_website_blocklist(tmp_path / "absent.yaml") == {"enabled": False, "rules": []}


@pytest.mark.parametrize("payload,message", [
    (["root"], "config root must be a mapping"),
    ({"security": ["x"]}, "security must be a mapping"),
    ({"security": {"website_blocklist": ["x"]}}, "security.website_blocklist must be a mapping"),
    ({"security": {"website_blocklist": {"domains": {"a": 1}}}}, "domains must be a list"),
    ({"security": {"website_blocklist": {"shared_files": {"a": 1}}}}, "shared_files must be a list"),
    ({"security": {"website_blocklist": {"enabled": "yes"}}}, "enabled must be a boolean"),
])
def test_a_malformed_policy_names_the_wrong_key(tmp_path, payload, message):
    config = tmp_path / "config.yaml"
    _write(config, payload)
    with pytest.raises(WebsitePolicyError, match=message):
        load_website_blocklist(config)


def test_broken_yaml_raises_for_an_explicit_path_and_fails_open_for_the_user_config(make_home, caplog):
    config = make_home() / "config.yaml"
    config.write_text("security: [oops\n", encoding="utf-8")

    with pytest.raises(WebsitePolicyError, match="Invalid config YAML"):
        check_website_access("https://example.test", config_path=config)
    with caplog.at_level("WARNING", logger=website_policy.__name__):
        assert check_website_access("https://example.test") is None
    assert "failing open" in caplog.text


def test_a_cached_disabled_policy_skips_all_further_work(make_home, monkeypatch):
    make_home(enabled=False, domains=["blocked.test"])
    assert check_website_access("https://blocked.test") is None

    for name in ("_extract_host_from_urlish", "load_website_blocklist"):
        monkeypatch.setattr(website_policy, name, lambda *_args, name=name: pytest.fail(f"{name} ran"))
    assert check_website_access("https://blocked.test") is None


def test_an_enabled_policy_is_cached_per_profile(make_home, monkeypatch):
    first = make_home("first", enabled=True, domains=["first.test"])
    policy = load_website_blocklist()
    assert load_website_blocklist() is policy

    make_home("second", enabled=True, domains=["second.test"])
    assert check_website_access("https://first.test") is None
    assert check_website_access("https://second.test") is not None

    monkeypatch.setenv("HERMES_HOME", str(first))
    assert check_website_access("https://first.test") is not None
