"""The real-profile snapshot must not carry the user's extension registry.

Chromium keeps the extension REGISTRY (not the extension code) in ``Secure Preferences`` on macOS and
Windows but in ``Preferences`` on Linux, and the keyboard-shortcut bindings in ``Preferences``. The
snapshot's ignore list drops the ``Extensions/`` tree, so store extensions never arrive — but developer/unpacked extensions
(``location: 4``) live outside it and are registered by ABSOLUTE PATH into the user's real
filesystem, so a copied registry makes the snapshot browser load the user's own unpacked code
and inherit their global shortcuts (``global: true`` is broadcast per OS user, so a background
instance steals the keystroke from the visible browser).

These tests exercise the real strip function and the real snapshot flow against a synthetic
profile tree.
"""
import json
import os

import pytest


def _write_json(path, payload):
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)


def _read_json(path):
    with open(os.fspath(path), encoding="utf-8") as fh:
        return json.load(fh)


def _profile_with_extensions(root, registry_file="Secure Preferences"):
    """A user-data-dir whose profile registers a user extension and binds a global shortcut."""
    default = root / "Default"
    default.mkdir(parents=True)
    (root / "Local State").write_text('{"os_crypt": {}}', encoding="utf-8")
    _write_json(default / "Preferences", {
        "extensions": {
            "commands": {
                "mac:Ctrl+Q": {
                    "command_name": "autofill",
                    "extension": "kmcfomidfpdkfieipokbalgegidffkal",
                    "global": True,
                },
            },
            "theme": 1,
        },
        "profile": {"name": "Default"},
    })
    _write_json(default / "Secure Preferences", {
        "extensions": {
            "settings": {
                "kmcfomidfpdkfieipokbalgegidffkal": {
                    "location": 4,
                    "path": "/Users/someone/ext/enpass-ext",
                },
                "mhjfbmdgcfjbbp": {"location": 5, "path": "/opt/chrome/pdf"},
            },
            "ui": {"developer_mode": True},
        },
        "protection": {"macs": {"extensions": {"install": "hash"}}},
        "browser": {"stuff": True},
    })
    if registry_file == "Preferences":  # where Chromium on Linux keeps it
        secure = _read_json(default / "Secure Preferences")
        prefs = _read_json(default / "Preferences")
        prefs["extensions"]["settings"] = secure["extensions"].pop("settings")
        _write_json(default / "Secure Preferences", secure)
        _write_json(default / "Preferences", prefs)
    return root


def _extension_keys(user_data_dir):
    """What is left of the registry and the bindings in either preference file."""
    files = [_read_json(os.path.join(user_data_dir, "Default", name)) for name in ("Secure Preferences", "Preferences")]
    return {key for prefs in files for key in ("settings", "commands") if key in prefs["extensions"]}


class TestStripExtensionRegistry:

    def test_strips_registry_and_global_bindings(self, tmp_path):
        import hermes_cli.browser_connect as bc
        dst = tmp_path / "copy"
        _profile_with_extensions(dst)

        bc._strip_extension_registry(str(dst))

        secure = _read_json(dst / "Default" / "Secure Preferences")
        assert "settings" not in secure["extensions"]
        prefs = _read_json(dst / "Default" / "Preferences")
        assert "commands" not in prefs["extensions"]

    def test_preserves_everything_else(self, tmp_path):
        """Only the registry and the bindings go; the rest of both files must survive intact."""
        import hermes_cli.browser_connect as bc
        dst = tmp_path / "copy"
        _profile_with_extensions(dst)

        bc._strip_extension_registry(str(dst))

        secure = _read_json(dst / "Default" / "Secure Preferences")
        assert secure["protection"]["macs"]["extensions"]["install"] == "hash"
        assert secure["browser"]["stuff"] is True
        assert secure["extensions"]["ui"] == {"developer_mode": True}
        prefs = _read_json(dst / "Default" / "Preferences")
        assert prefs["extensions"]["theme"] == 1
        assert prefs["profile"]["name"] == "Default"

    def test_missing_files_are_not_an_error(self, tmp_path):
        import hermes_cli.browser_connect as bc
        dst = tmp_path / "copy"
        (dst / "Default").mkdir(parents=True)
        bc._strip_extension_registry(str(dst))  # must not raise

    def test_malformed_files_are_not_an_error(self, tmp_path):
        import hermes_cli.browser_connect as bc
        dst = tmp_path / "copy"
        (dst / "Default").mkdir(parents=True)
        (dst / "Default" / "Secure Preferences").write_text("{not json", encoding="utf-8")
        (dst / "Default" / "Preferences").write_text("[]", encoding="utf-8")
        bc._strip_extension_registry(str(dst))  # must not raise

    def test_idempotent(self, tmp_path):
        import hermes_cli.browser_connect as bc
        dst = tmp_path / "copy"
        _profile_with_extensions(dst)
        bc._strip_extension_registry(str(dst))
        first = (dst / "Default" / "Secure Preferences").read_bytes()
        bc._strip_extension_registry(str(dst))
        assert (dst / "Default" / "Secure Preferences").read_bytes() == first


class TestSnapshotCarriesNoExtensionRegistry:

    @pytest.mark.parametrize("registry_file", ["Secure Preferences", "Preferences"])
    def test_no_launch_registers_a_user_extension(self, tmp_path, monkeypatch, registry_file):
        """Neither the first copy nor a later one: Preferences is re-synced from the live profile on EVERY
        launch, so a one-shot strip would be undone by the next refresh."""
        import hermes_cli.browser_connect as bc
        src = _profile_with_extensions(tmp_path / "real", registry_file)
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "hermes-home")

        for launch in ("first", "second"):
            dst, err = bc.snapshot_real_profile("chrome", src=str(src))
            assert err is None
            assert _extension_keys(dst) == set(), launch
        assert _extension_keys(src) == {"settings", "commands"}  # the user's own profile is only read

    def test_locked_reuse_strips_older_snapshot_registry(self, tmp_path, monkeypatch):
        """A completed pre-fix snapshot must be scrubbed even when live profile is locked."""
        import hermes_cli.browser_connect as bc

        live = _profile_with_extensions(tmp_path / "live")
        home = tmp_path / "hermes-home"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)
        copy = home / "browser-profile" / "chrome"
        _profile_with_extensions(copy)
        (copy / bc._SNAPSHOT_DONE_MARKER).write_text("Default", encoding="utf-8")
        monkeypatch.setattr(bc, "_profile_is_locked", lambda _src, _profile: True)

        dst, err = bc.snapshot_real_profile("chrome", src=str(live))

        assert err is None
        assert dst == str(copy)
        secure = _read_json(copy / "Default" / "Secure Preferences")
        prefs = _read_json(copy / "Default" / "Preferences")
        assert "settings" not in secure["extensions"]
        assert "commands" not in prefs["extensions"]

    @pytest.mark.parametrize("locked", [False, True])
    def test_a_copy_that_still_names_extensions_is_not_served(self, tmp_path, monkeypatch, locked):
        """When the rewrite fails (disk full, a file held open on Windows), no browser starts on that copy."""
        import hermes_cli.browser_connect as bc
        live = _profile_with_extensions(tmp_path / "live")
        home = tmp_path / "hermes-home"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)
        copy = home / "browser-profile" / "chrome"
        _profile_with_extensions(copy)
        (copy / bc._SNAPSHOT_DONE_MARKER).write_text("Default", encoding="utf-8")
        monkeypatch.setattr(bc, "_profile_is_locked", lambda _src, _profile: locked)

        def full_disk(*_args, **_kwargs):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(bc, "atomic_json_write", full_disk)
        dst, err = bc.snapshot_real_profile("chrome", src=str(live))

        assert dst is None
        assert "No space left on device" in err

    def test_login_state_still_reaches_the_snapshot(self, tmp_path, monkeypatch):
        """The strip must not cost the consented login state: Cookies/Login Data still arrive."""
        import hermes_cli.browser_connect as bc
        import sqlite3
        from contextlib import closing

        src = _profile_with_extensions(tmp_path / "real")
        for name, value in (("Cookies", "sqlite-cookies"), ("Login Data", "sqlite-logins")):
            with closing(sqlite3.connect(src / "Default" / name)) as conn, conn:
                conn.execute("create table if not exists marker(value)")
                conn.execute("delete from marker")
                conn.execute("insert into marker values(?)", (value,))
        home = tmp_path / "hermes-home"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)

        dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert err is None
        assert dst is not None

        for name, value in (("Cookies", "sqlite-cookies"), ("Login Data", "sqlite-logins")):
            path = os.path.join(dst, "Default", name)
            assert os.path.exists(path), f"{name} missing from the snapshot"
            with closing(sqlite3.connect(path)) as conn:
                assert conn.execute("select value from marker").fetchone()[0] == value
