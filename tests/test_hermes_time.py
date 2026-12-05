"""Contracts for Hermes' timezone-aware clock (hermes_time)."""

import logging
import os
import threading
import time
from datetime import UTC, datetime, timedelta, tzinfo
from zoneinfo import ZoneInfo

import pytest

import agent.secret_scope
import hermes_time


@pytest.fixture(autouse=True)
def _clean_clock_state(monkeypatch):
    """Every test starts from an empty cache, no env override, no multiplex gateway.

    ``_env_timezone`` consults the live multiplex state, so the default must be
    pinned off — otherwise an unrelated gateway state silently reroutes the
    env-path assertions into the config path.
    """
    monkeypatch.delenv("HERMES_TIMEZONE", raising=False)
    monkeypatch.setattr(agent.secret_scope, "is_multiplex_active", lambda: False)
    hermes_time.reset_cache()
    yield
    hermes_time.reset_cache()


# --- resolution order -------------------------------------------------------


def test_env_timezone_resolves_and_the_cache_keys_on_the_value(monkeypatch):
    monkeypatch.setenv("HERMES_TIMEZONE", "Europe/Amsterdam")
    assert hermes_time.get_timezone_name() == "Europe/Amsterdam"
    assert hermes_time.get_timezone() == ZoneInfo("Europe/Amsterdam")
    assert hermes_time._timezone_cache_identity() == (
        "environment", "Europe/Amsterdam")
    # The cache identity carries the env VALUE, not just its source: a changed
    # value is a new identity, so the next read re-resolves with no reset.
    monkeypatch.setenv("HERMES_TIMEZONE", "Asia/Tokyo")
    assert hermes_time.get_timezone_name() == "Asia/Tokyo"


def test_multiplex_gateway_ignores_the_default_profiles_env_var(
        tmp_path, monkeypatch):
    # The env var is bridged from the DEFAULT profile's config at startup, so under
    # an active multiplex every routed profile must read its own config.yaml.
    monkeypatch.setenv("HERMES_TIMEZONE", "Europe/Amsterdam")
    monkeypatch.setattr(agent.secret_scope, "is_multiplex_active", lambda: True)
    assert hermes_time._env_timezone() == ""
    assert hermes_time._timezone_cache_identity()[0] == "config"
    # With the env muted, the profile-scoped config.yaml speaks for the profile.
    cfg = tmp_path / "config.yaml"
    cfg.write_text("timezone: Asia/Tokyo\n", encoding="utf-8")
    monkeypatch.setattr(hermes_time, "get_config_path", lambda: cfg)
    hermes_time.reset_cache()
    assert hermes_time.get_timezone_name() == "Asia/Tokyo"
    assert hermes_time.get_timezone() == ZoneInfo("Asia/Tokyo")


def test_config_yaml_timezone_wins_when_env_is_absent(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("timezone: Asia/Tokyo\n", encoding="utf-8")
    monkeypatch.setattr(hermes_time, "get_config_path", lambda: cfg)
    hermes_time.reset_cache()
    assert hermes_time.get_timezone_name() == "Asia/Tokyo"
    assert hermes_time.get_timezone() == ZoneInfo("Asia/Tokyo")
    # The identity is the config PATH — one profile multiplexed by HERMES_HOME gets
    # its own cache entry rather than the first profile's zone.
    assert hermes_time._timezone_cache_identity() == ("config", str(cfg))


def test_in_place_config_change_is_stale_until_reset_cache(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("timezone: Asia/Tokyo\n", encoding="utf-8")
    monkeypatch.setattr(hermes_time, "get_config_path", lambda: cfg)
    hermes_time.reset_cache()
    assert hermes_time.get_timezone_name() == "Asia/Tokyo"
    # Identity is the path, not the content: an edited config keeps serving the old
    # zone until reset_cache() — that is why the docstring mandates the reset call.
    cfg.write_text("timezone: Europe/Berlin\n", encoding="utf-8")
    assert hermes_time.get_timezone_name() == "Asia/Tokyo"
    hermes_time.reset_cache()
    assert hermes_time.get_timezone_name() == "Europe/Berlin"


def test_config_without_or_with_malformed_timezone_falls_back_to_server_local(
        tmp_path, monkeypatch):
    monkeypatch.setattr(
        hermes_time, "get_config_path", lambda: tmp_path / "config.yaml")
    hermes_time.reset_cache()
    assert hermes_time.get_timezone_name() == ""
    assert hermes_time.get_timezone() is None

    cfg = tmp_path / "config.yaml"
    cfg.write_text("timezone: 123\n", encoding="utf-8")
    hermes_time.reset_cache()
    # A non-string value is not a timezone: the isinstance guard keeps it out
    # instead of letting ZoneInfo() raise on the int.
    assert hermes_time.get_timezone_name() == ""
    assert hermes_time.get_timezone() is None


def test_unreadable_config_falls_back_instead_of_raising(tmp_path, monkeypatch):
    # A config path that cannot be read (a directory) lands in the outer except:
    # "no configured timezone", never a crash from the first system-prompt build.
    monkeypatch.setattr(hermes_time, "get_config_path", lambda: tmp_path)
    hermes_time.reset_cache()
    assert hermes_time.get_timezone_name() == ""
    assert hermes_time.get_timezone() is None


def test_invalid_timezone_warns_and_falls_back_to_server_local(monkeypatch, caplog):
    monkeypatch.setenv("HERMES_TIMEZONE", "Not/A_Zone")
    with caplog.at_level(logging.WARNING, logger="hermes_time"):
        name = hermes_time.get_timezone_name()
        tz = hermes_time.get_timezone()
    # The configured (invalid) name is still reported as asked; only the ZONE
    # resolution falls back, and the fallback is loud.
    assert name == "Not/A_Zone"
    assert tz is None
    assert any("Invalid timezone" in r.getMessage() for r in caplog.records)


def test_now_is_always_timezone_aware_in_both_modes(tmp_path, monkeypatch):
    monkeypatch.setattr(hermes_time, "get_config_path", lambda: tmp_path / "x.yaml")
    hermes_time.reset_cache()
    # Server-local mode: astimezone() keeps the wall clock aware.
    before = datetime.now(UTC)
    local = hermes_time.now()
    after = datetime.now(UTC)
    assert local.tzinfo is not None and local.utcoffset() is not None
    assert before <= local <= after

    monkeypatch.setenv("HERMES_TIMEZONE", "Europe/Amsterdam")
    hermes_time.reset_cache()
    before = datetime.now(UTC)
    zoned = hermes_time.now()
    after = datetime.now(UTC)
    assert zoned.tzinfo == ZoneInfo("Europe/Amsterdam")
    assert before <= zoned <= after


# --- cache contract ----------------------------------------------------------


def test_one_resolution_per_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(hermes_time, "get_config_path", lambda: tmp_path / "c.yaml")
    calls = []
    real = hermes_time._resolve_timezone_name

    def counting():
        calls.append(1)
        return real()

    monkeypatch.setattr(hermes_time, "_resolve_timezone_name", counting)
    hermes_time.reset_cache()
    hermes_time.get_timezone_name()
    hermes_time.get_timezone()
    assert len(calls) == 1  # both accessors share one cached entry per identity
    monkeypatch.setenv("HERMES_TIMEZONE", "Europe/Amsterdam")
    hermes_time.get_timezone_name()
    assert len(calls) == 2  # a new identity resolves exactly once more
    hermes_time.reset_cache()
    hermes_time.get_timezone_name()
    assert len(calls) == 3  # reset_cache() forces the next re-resolution


def test_concurrent_resolvers_converge_on_one_entry(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("timezone: Asia/Tokyo\n", encoding="utf-8")
    monkeypatch.setattr(hermes_time, "get_config_path", lambda: cfg)
    real = hermes_time._resolve_timezone_name

    def slow():
        # Widen the window in which racing resolvers read the empty cache.
        time.sleep(0.02)
        return real()

    monkeypatch.setattr(hermes_time, "_resolve_timezone_name", slow)
    hermes_time.reset_cache()
    seen = []
    threads = [threading.Thread(
        target=lambda: seen.append(hermes_time.get_timezone_name()))
        for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # First writer wins: every racer observes the SAME published entry, never a
    # partially-resolved (name from one caller, zone from another) pair.
    assert seen == ["Asia/Tokyo"] * 8


# --- surrogate repair --------------------------------------------------------


def test_repair_surrogates_is_a_noop_on_text_without_surrogates():
    text = "heure d'été"
    assert hermes_time._repair_surrogates(text) is text  # same object, not a copy
    ascii_text = "plain-ascii"
    assert hermes_time._repair_surrogates(ascii_text) is ascii_text


def test_repair_surrogates_recovers_ansi_bytes_with_the_given_encoding():
    raw = "heure d'été".encode("cp1252")
    text = raw.decode("utf-8", "surrogateescape")
    assert "\\udce9" in repr(text)  # the escape shape, not the real code point
    assert hermes_time._repair_surrogates(text, "cp1252") == "heure d'été"


def test_repair_surrogates_replaces_each_surrogate_when_recovery_is_impossible():
    text = "heure d'été".encode("cp1252").decode("utf-8", "surrogateescape")
    # ascii cannot round-trip 0xE9, so the recovery bails and every surrogate
    # becomes U+FFFD instead of leaking into JSON/UTF-8 output.
    assert hermes_time._repair_surrogates(text, "ascii") == "heure d'\ufffdt\ufffd"


def test_repair_surrogates_does_not_recover_mixed_real_unicode():
    # One escaped byte AND one real 'é': the fullmatch on the escaped-byte shape
    # fails, so the conservative per-surrogate replacement wins over a lossy decode.
    text = "caf\udce9\u00e9"
    assert hermes_time._repair_surrogates(text, "cp1252") == "caf\ufffd\u00e9"


def test_repair_surrogates_never_recovers_a_high_surrogate():
    # surrogateescape only ever produces DC80-DCFF; a high surrogate is corruption,
    # not a recoverable byte.
    text = "a\ud800b"
    assert hermes_time._repair_surrogates(text, "cp1252") == "a\ufffdb"


# --- safe_strftime -----------------------------------------------------------


class _SurrogateZone(tzinfo):
    """A tzinfo whose tzname() carries the Windows ANSI-escape shape."""

    def utcoffset(self, dt):
        return timedelta(0)

    def dst(self, dt):
        return timedelta(0)

    def tzname(self, dt):
        return "Ev%il\udce9"


def test_safe_strftime_is_byte_identical_to_strftime_on_valid_zones():
    value = datetime(2026, 12, 4, 3, 4, 5, tzinfo=ZoneInfo("Europe/Amsterdam"))
    fmt = "%Y-%m-%d %H:%M:%S %Z"
    # The system prompt must stay cache-stable: no repair overhead, same bytes.
    assert hermes_time.safe_strftime(value, fmt) == value.strftime(fmt)
    assert hermes_time.safe_strftime(value, "%%") == "%"


def test_safe_strftime_repairs_a_surrogate_zone_name_over_the_try_path(monkeypatch):
    # Measured on this platform: datetime.strftime does NOT raise on a surrogate
    # tzname (the Windows #102910 crash shape) — it returns the raw string, so the
    # TRY path's repair is what keeps lone surrogates out of formatted output.
    import locale

    value = datetime(2026, 12, 4, 3, 4, 5, tzinfo=_SurrogateZone())
    assert value.strftime("%Z") == "Ev%il\udce9"
    monkeypatch.setattr(locale, "getencoding", lambda: "cp1252")
    assert hermes_time.safe_strftime(value, "%Z") == "Ev%ilé"


class _UnicodeEncodeValue:
    """A datetime-shaped value whose FIRST strftime raises the #102910 way.

    The Windows crash happens while splicing the surrogate zone name — before any
    string exists — so the retry (with ``%Z`` already substituted) must succeed;
    that is the only call the fallback path ever makes.
    """

    def __init__(self, zone):
        self._zone = zone
        self._inner = datetime(2026, 12, 4, 3, 4, 5, tzinfo=UTC)

    def strftime(self, fmt):
        # Raises on every format that still carries the %Z directive — the
        # pre-substitution shape — and succeeds on the fallback's rewritten fmt.
        if "%Z" in fmt:
            raise UnicodeEncodeError("utf-8", self._zone, 0, 1, "lone surrogate")
        return self._inner.strftime(fmt)

    def tzname(self):
        return self._zone


def test_safe_strftime_fallback_renders_percent_z_when_strftime_raises(monkeypatch):
    import locale

    # The Windows shape: the C splice of the surrogate zone name raises before any
    # string exists, so %Z must be rendered from the REPAIRED name with every '%'
    # in that name doubled (or the name would re-enter strftime as a directive).
    monkeypatch.setattr(locale, "getencoding", lambda: "cp1252")
    # The zone name carries a %Y directive: doubled it renders literally, un-doubled
    # strftime would splice the YEAR into the zone name.
    value = _UnicodeEncodeValue("A%YB\udce9")
    assert hermes_time.safe_strftime(value, "%Z") == "A%YBé"
    assert hermes_time.safe_strftime(value, "%%|%Z") == "%|A%YBé"