"""Tests for sensitive-domain exclusions in the real-profile snapshot.

Hermes scrubs excluded domains' cookies and saved logins out of the
hermes-owned snapshot copy before any launch. Real SQLite I/O throughout —
the DBs are genuine Chromium-shaped ``cookies`` / ``logins`` tables.
"""
import json
import os
import sqlite3

import pytest

import hermes_cli.browser_connect as bc
from hermes_cli.config import get_config_path


def _write_config(browser_cfg):
    """Through the real file and loader, as the launch reads it."""
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"browser": browser_cfg}), encoding="utf-8")


def _make_cookie_db(path, hosts):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE cookies (host_key TEXT, name TEXT, value TEXT)")
    con.executemany(
        "INSERT INTO cookies VALUES (?, ?, ?)",
        [(h, "sid", "v") for h in hosts],
    )
    con.commit()
    con.close()


def _make_login_db(path, origins):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE logins (id INTEGER PRIMARY KEY, origin_url TEXT, signon_realm TEXT)"
    )
    con.executemany(
        "INSERT INTO logins (origin_url, signon_realm) VALUES (?, ?)",
        [(o, o) for o in origins],
    )
    con.commit()
    con.close()


def _cookie_hosts(path):
    con = sqlite3.connect(path)
    try:
        return sorted(r[0] for r in con.execute("SELECT host_key FROM cookies"))
    finally:
        con.close()


def _login_origins(path):
    con = sqlite3.connect(path)
    try:
        return sorted(r[0] for r in con.execute("SELECT origin_url FROM logins"))
    finally:
        con.close()


class TestHostMatching:
    def test_exact_and_subdomain(self):
        pats = ("chase.com",)
        assert bc._host_matches_exclude("chase.com", pats)
        assert bc._host_matches_exclude("www.chase.com", pats)
        assert bc._host_matches_exclude(".chase.com", pats)  # Chromium host_key form
        assert bc._host_matches_exclude("SECURE.CHASE.COM", pats)

    def test_label_anchored_no_suffix_bleed(self):
        pats = ("chase.com",)
        assert not bc._host_matches_exclude("notchase.com", pats)
        assert not bc._host_matches_exclude("chase.com.evil.example", pats)

    def test_empty_host_or_patterns(self):
        assert not bc._host_matches_exclude("", ("a.com",))
        assert not bc._host_matches_exclude(None, ("a.com",))
        assert not bc._host_matches_exclude("a.com", ())


class TestPatternResolution:
    def test_defaults_are_empty(self):
        _write_config({})
        assert bc._cookie_exclude_patterns() == ()

    def test_curated_list_via_opt_in(self):
        _write_config({"real_profile_exclude_sensitive": True})
        assert {"chase.com", "accounts.google.com", "mail.google.com"} <= set(bc._cookie_exclude_patterns())

    def test_user_list_normalized_and_deduped(self):
        _write_config({"real_profile_cookie_excludes": [" .MyBank.example ", "mybank.example", "", None]})
        assert bc._cookie_exclude_patterns() == ("mybank.example",)

    @pytest.mark.parametrize("value", [
        "mybank.example", ["https://mybank.example/login?a=1"], ["*.mybank.example"], ["mybank.example:8443"],
        ["mybank.example/"], ["mybank.example?a=1"], ["mybank.example#frag"], ["mybank.example."]])
    def test_common_spellings_name_the_domain(self, value):
        _write_config({"real_profile_cookie_excludes": value})
        assert bc._cookie_exclude_patterns() == ("mybank.example",)
        assert bc._host_matches_exclude(".mybank.example.", bc._cookie_exclude_patterns())

    def test_international_name_matches_stored_form(self):
        _write_config({"real_profile_cookie_excludes": ["b\u00fccher.example"]})
        assert bc._cookie_exclude_patterns() == ("xn--bcher-kva.example",)

    @pytest.mark.parametrize("value", [
        ["my bank"], ["a.example, b.example"], [42], {"mybank.example": True}, ["https://"], ["https:mybank.example"],
        ["*"], ["stra\u00dfe.example"]])
    def test_entry_without_a_domain_is_refused_by_name(self, value):
        _write_config({"real_profile_cookie_excludes": value})
        with pytest.raises(bc.RealProfileSettingsUnreadable, match="not a domain"):
            bc._cookie_exclude_patterns()


class TestScrub:
    def test_scrubs_cookies_and_logins(self, tmp_path):
        dst = tmp_path / "copy"
        _make_cookie_db(str(dst / "Default" / "Cookies"),
                        [".chase.com", "www.chase.com", "github.com"])
        _make_cookie_db(str(dst / "Default" / "Network" / "Cookies"),
                        ["accounts.google.com", "example.org"])
        _make_login_db(str(dst / "Default" / "Login Data"),
                       ["https://www.chase.com/login", "https://github.com/login"])

        removed, err = bc.scrub_snapshot_auth(
            str(dst), ("chase.com", "accounts.google.com"))
        assert err is None
        assert removed == 4
        assert _cookie_hosts(str(dst / "Default" / "Cookies")) == ["github.com"]
        assert _cookie_hosts(str(dst / "Default" / "Network" / "Cookies")) == ["example.org"]
        assert _login_origins(str(dst / "Default" / "Login Data")) == ["https://github.com/login"]

    def test_no_patterns_is_noop(self, tmp_path):
        dst = tmp_path / "copy"
        _make_cookie_db(str(dst / "Default" / "Cookies"), [".chase.com"])
        removed, err = bc.scrub_snapshot_auth(str(dst), ())
        assert (removed, err) == (0, None)
        assert _cookie_hosts(str(dst / "Default" / "Cookies")) == [".chase.com"]

    def test_missing_dbs_are_fine(self, tmp_path):
        removed, err = bc.scrub_snapshot_auth(str(tmp_path / "empty"), ("chase.com",))
        assert (removed, err) == (0, None)

    def test_corrupt_db_reports_error(self, tmp_path):
        dst = tmp_path / "copy"
        p = dst / "Default" / "Cookies"
        p.parent.mkdir(parents=True)
        p.write_text("this is not sqlite")
        _removed, err = bc.scrub_snapshot_auth(str(dst), ("chase.com",))
        assert err is not None and "Cookies" in err


    @pytest.mark.parametrize("pattern, kept", [("google.com", 0), ("accounts.google.com", 0), ("chase.com", 1)])
    def test_google_exclusion_drops_browser_sign_in_tokens(self, tmp_path, pattern, kept):
        db = tmp_path / "Default" / "Web Data"
        db.parent.mkdir()
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE token_service (service TEXT PRIMARY KEY, encrypted_token BLOB)")
        con.execute("CREATE TABLE autofill (name TEXT)")
        con.execute("INSERT INTO token_service VALUES ('AccountId-1', 'refresh-token')")
        con.execute("INSERT INTO autofill VALUES ('city')")
        con.commit()
        con.close()
        assert bc.scrub_snapshot_auth(str(tmp_path), (pattern,)) == (1 - kept, None)
        con = sqlite3.connect(db)
        assert len(con.execute("SELECT * FROM token_service").fetchall()) == kept
        assert con.execute("SELECT name FROM autofill").fetchall() == [("city",)]
        con.close()

    def test_deleted_values_are_gone_from_the_file(self, tmp_path):
        default = tmp_path / "Default"
        default.mkdir()
        con = sqlite3.connect(default / "Login Data")
        con.execute("PRAGMA secure_delete = OFF")
        con.executescript("""
            CREATE TABLE logins (id INTEGER PRIMARY KEY, origin_url TEXT, signon_realm TEXT, password_value BLOB);
            CREATE TABLE password_notes (parent_id INTEGER REFERENCES logins ON DELETE CASCADE, value TEXT);
            CREATE TABLE stats (origin_domain TEXT, username_value TEXT);
            INSERT INTO logins VALUES (1, 'https://chase.com/', 'https://chase.com/', 'secret-pw');
            INSERT INTO logins VALUES (2, 'https://github.com/', 'https://github.com/', 'kept-pw');
            INSERT INTO password_notes VALUES (1, 'secret-note');
            INSERT INTO stats VALUES ('https://www.chase.com/', 'secret-user');
        """)
        con.close()
        assert bc.scrub_snapshot_auth(str(tmp_path), ("chase.com",)) == (2, None)
        raw = b"".join(p.read_bytes() for p in default.iterdir())
        assert b"secret" not in raw and b"kept-pw" in raw


class TestSnapshotIntegration:
    """End-to-end through snapshot_real_profile with a real profile tree."""

    def _make_profile(self, root):
        (root / "Default" / "Network").mkdir(parents=True)
        (root / "Local State").write_text('{"profile": {"last_used": "Default"}}')
        _make_cookie_db(str(root / "Default" / "Cookies"),
                        [".chase.com", "github.com"])
        _make_cookie_db(str(root / "Default" / "Network" / "Cookies"),
                        ["mail.google.com", "docs.python.org"])
        _make_login_db(str(root / "Default" / "Login Data"),
                       ["https://chase.com/", "https://github.com/"])
        (root / "Default" / "Preferences").write_text("{}")
        return root

    def _patch_config(self, monkeypatch, browser_cfg):
        _write_config(browser_cfg)

    def test_snapshot_scrubs_excluded_domains(self, tmp_path, monkeypatch):
        src = self._make_profile(tmp_path / "real")
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "hh")
        self._patch_config(monkeypatch, {
            "real_profile_exclude_sensitive": True,
            "real_profile_cookie_excludes": ["github.com"],
        })

        dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert err is None and dst is not None

        # Copy scrubbed: chase (curated), mail.google.com (curated), github (user).
        assert _cookie_hosts(os.path.join(dst, "Default", "Cookies")) == []
        assert _cookie_hosts(os.path.join(dst, "Default", "Network", "Cookies")) == ["docs.python.org"]
        assert _login_origins(os.path.join(dst, "Default", "Login Data")) == []

        # Source profile is NEVER modified.
        assert _cookie_hosts(str(src / "Default" / "Cookies")) == sorted([".chase.com", "github.com"])
        assert _login_origins(str(src / "Default" / "Login Data")) == sorted(
            ["https://chase.com/", "https://github.com/"])

    def test_refresh_resync_cannot_reintroduce_excluded(self, tmp_path, monkeypatch):
        src = self._make_profile(tmp_path / "real")
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "hh")
        self._patch_config(monkeypatch, {"real_profile_cookie_excludes": ["chase.com"]})

        dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert err is None and dst is not None
        # Second launch: the per-launch auth re-sync copies chase back in from
        # the live profile; the scrub must remove it again.
        dst2, err2 = bc.snapshot_real_profile("chrome", src=str(src))
        assert err2 is None and dst2 == dst
        assert _cookie_hosts(os.path.join(dst, "Default", "Cookies")) == ["github.com"]

    def test_no_exclusions_leaves_snapshot_untouched(self, tmp_path, monkeypatch):
        src = self._make_profile(tmp_path / "real")
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "hh")
        self._patch_config(monkeypatch, {})

        dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert err is None and dst is not None
        assert _cookie_hosts(os.path.join(dst, "Default", "Cookies")) == sorted(
            [".chase.com", "github.com"])

    def test_scrub_failure_fails_closed(self, tmp_path, monkeypatch):
        src = self._make_profile(tmp_path / "real")
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "hh")
        self._patch_config(monkeypatch, {"real_profile_cookie_excludes": ["chase.com"]})
        monkeypatch.setattr(bc, "scrub_snapshot_auth",
                            lambda dst, pats: (0, "boom"))

        dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert dst is None
        assert err is not None and "domain exclusions" in err

    def test_broken_config_never_falls_back_to_older_settings(self, tmp_path, monkeypatch):
        """Other reads recover the last good file, which may predate the exclusion."""
        src = self._make_profile(tmp_path / "real")
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "hh")
        self._patch_config(monkeypatch, {"use_real_profile": True})
        assert bc.real_profile_settings() == {"use_real_profile": True}
        get_config_path().write_text("browser:\n  real_profile_cookie_excludes: [chase.com\n", encoding="utf-8")
        assert bc.real_profile_settings() == {"use_real_profile": True}  # recovered

        dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert dst is None and "config.yaml could not be read" in err

    def test_locked_profile_reuse_drops_newly_excluded(self, tmp_path, monkeypatch):
        """A locked live profile serves the last copy, which may predate the exclusion."""
        src = self._make_profile(tmp_path / "real")
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "hh")
        self._patch_config(monkeypatch, {})
        dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert err is None and dst is not None

        self._patch_config(monkeypatch, {"real_profile_cookie_excludes": ["chase.com"]})
        monkeypatch.setattr(bc, "_profile_is_locked", lambda *a: True)
        assert bc.snapshot_real_profile("chrome", src=str(src)) == (dst, None)
        assert _cookie_hosts(os.path.join(dst, "Default", "Cookies")) == ["github.com"]
