"""Unit and cross-reader parity tests for ``hermes_cli.dotenv_parser`` (CFG-06 / #166432)."""

from __future__ import annotations

import codecs
import os
from pathlib import Path

import pytest

from agent.secret_scope import build_profile_secret_scope
from gateway.config import Platform
from gateway.run_adapters import GatewayAdapterLifecycleMixin
from hermes_cli import dotenv_parser, env_loader
from hermes_cli.gateway_setup_service import _expand_choice_from_dotenv
from hermes_cli.profile_channels import _env_values, shared_channel_credentials
from hermes_cli.web_routers.backend_migration import _secret_values


class TestDotenvParserCore:
    def test_bare_key_after_assignment_preserves_prior_value(self):
        """A bare ``X`` after ``X=first`` must not erase ``X`` to None while ``Y=${X}`` sees ``first``."""
        assignments = dotenv_parser.parse_dotenv_text("X=first\nX\nY=${X}\n")
        resolved = dotenv_parser.resolve_dotenv_assignments(assignments, {}, override=True)
        assert resolved == {"X": "first", "Y": "first"}

    def test_bare_key_does_not_mask_lookup_env(self):
        """Regression for python-dotenv#728: bare ``FOO`` (value=None) must not hide lookup_env['FOO']."""
        assignments = dotenv_parser.parse_dotenv_text("FOO\nBAR=${FOO}\nBAZ=${FOO:-fallback}\n")
        resolved = dotenv_parser.resolve_dotenv_assignments(
            assignments, {"FOO": "from-env"}, override=True,
        )
        assert resolved["FOO"] is None
        assert resolved["BAR"] == "from-env"
        assert resolved["BAZ"] == "from-env"

    def test_empty_assignment_does_override_lookup_env(self):
        """``FOO=`` (explicit empty string) still overrides lookup_env under override=True."""
        assignments = dotenv_parser.parse_dotenv_text("FOO=\nBAR=${FOO}\n")
        resolved = dotenv_parser.resolve_dotenv_assignments(
            assignments, {"FOO": "from-env"}, override=True,
        )
        assert resolved["FOO"] == ""
        assert resolved["BAR"] == ""

    def test_load_dotenv_dict_requires_explicit_lookup_env(self, tmp_path):
        env_file = tmp_path / ".env"
        env_file.write_text("A=1\nB=${A}\n", encoding="utf-8")
        with pytest.raises(TypeError):
            dotenv_parser.load_dotenv_dict(env_file)  # type: ignore[call-arg]  # ty: ignore[missing-argument]

    def test_bom_latin1_multiline_and_same_size_rewrite(self, tmp_path):
        env_file = tmp_path / ".env"
        env_file.write_bytes(
            codecs.BOM_UTF8 + b'BASE=hello\nREF=${BASE}\nPEM="line1\nline2"\n',
        )
        first = dotenv_parser.load_dotenv_dict(env_file, lookup_env={})
        assert first == {"BASE": "hello", "REF": "hello", "PEM": "line1\nline2"}

        env_file.write_bytes(
            codecs.BOM_UTF8 + b'BASE=world\nREF=${BASE}\nPEM="line1\nline2"\n',
        )
        second = dotenv_parser.load_dotenv_dict(env_file, lookup_env={})
        assert second["REF"] == "world"

        # Invalid UTF-8 falls back to latin-1 cleanly.
        env_file.write_bytes(b"LATIN=caf\xe9\nCOPY=${LATIN}\n")
        third = dotenv_parser.load_dotenv_dict(env_file, lookup_env={})
        assert third == {"LATIN": "caf\xe9", "COPY": "caf\xe9"}

    def test_outside_env_reads_tracks_external_refs(self):
        assignments = dotenv_parser.parse_dotenv_text(
            "LOCAL=abc\nDERIVED=${LOCAL}\nBARE\nFROM_BARE=${BARE:-def}\nEXT=${OUTSIDE:-def}\nCHAIN=${EXT}\n"
        )
        reads = dotenv_parser.outside_env_reads(assignments)
        assert reads["LOCAL"] == set()
        assert reads["DERIVED"] == set()
        assert "BARE" not in reads
        assert reads["FROM_BARE"] == {"BARE"}
        assert reads["EXT"] == {"OUTSIDE"}
        assert reads["CHAIN"] == {"OUTSIDE"}


class TestLaunchAndRoutedParity:
    def test_all_readers_agree_on_self_ref_and_isolate_routed_profile(self, tmp_path, monkeypatch):
        """KEY=${OTHER} expands identically across launch and routed profiles; routed profiles
        never inherit launch-profile secrets from os.environ."""
        launch_home = tmp_path / "launch"
        routed_home = launch_home / "profiles" / "sat"
        launch_home.mkdir(parents=True)
        routed_home.mkdir(parents=True)

        # Launch profile has secrets in os.environ that must NOT leak into routed_home.
        monkeypatch.setenv("HERMES_HOME", str(launch_home))
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "launch-secret-token")
        monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD", "launch-dash-pass")
        monkeypatch.setenv("INSTALL_MODE", "launch-mode")

        (launch_home / ".env").write_text(
            "TOKEN_BASE=launch-tok\n"
            "TELEGRAM_BOT_TOKEN=${TOKEN_BASE}\n"
            "PASS_BASE=launch-pass-1234\n"
            "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD=${PASS_BASE}\n",
            encoding="utf-8",
        )
        (routed_home / ".env").write_bytes(
            codecs.BOM_UTF8
            + b"TOKEN_BASE=routed-tok\n"
            + b"TELEGRAM_BOT_TOKEN=${TOKEN_BASE}\n"
            + b"DISCORD_BOT_TOKEN=${TELEGRAM_BOT_TOKEN}\n"
            + b"ISOLATED=${INSTALL_MODE:-routed-default}\n"
            + b"PASS_BASE=routed-pass-5678\n"
            + b"HERMES_DASHBOARD_BASIC_AUTH_PASSWORD=${PASS_BASE}\n"
            + b"OWN_HOME=${HOME}\n"
        )

        # 1. Secret scope on routed profile
        scope = build_profile_secret_scope(routed_home)
        assert scope["TELEGRAM_BOT_TOKEN"] == "routed-tok"
        assert scope["DISCORD_BOT_TOKEN"] == "routed-tok"
        assert scope["ISOLATED"] == "routed-default"
        assert scope["OWN_HOME"] == os.environ["HOME"]

        # 2. profile_channels._env_values on routed profile
        ch_vals = _env_values(routed_home / ".env")
        assert ch_vals["TELEGRAM_BOT_TOKEN"] == "routed-tok"
        assert ch_vals["ISOLATED"] == "routed-default"

        # 3. shared_channel_credentials must NOT report a false collision from launch os.environ
        (routed_home / ".env").write_text(
            "TELEGRAM_BOT_TOKEN=${TELEGRAM_BOT_TOKEN:-unique-routed-tok}\n", encoding="utf-8",
        )
        assert shared_channel_credentials(routed_home, launch_home) == []

        # 4. backend_migration._secret_values expands routed profile's ${PASS_BASE} (including latin-1)
        (routed_home / ".env").write_bytes(
            b"PASS_BASE=caf\xe9-secret-9999\nHERMES_DASHBOARD_BASIC_AUTH_PASSWORD=${PASS_BASE}\n"
        )
        scrubbed = _secret_values(routed_home)
        assert "caf\xe9-secret-9999" in scrubbed

        # 5. gateway_setup_service._expand_choice_from_dotenv expands ${VAR} inside .env
        (launch_home / ".env").write_bytes(
            codecs.BOM_UTF8 + b"CHOICE_BASE=decline\nMY_CHOICE=${CHOICE_BASE}\n"
        )
        monkeypatch.delenv("MY_CHOICE", raising=False)
        expanded = _expand_choice_from_dotenv({"gateway": {"service_install_choice": "${MY_CHOICE}"}})
        assert expanded["gateway"]["service_install_choice"] == "decline"

        # 6. gateway/run_adapters._credential_claim_origin matches expanded ${VAR} token in .env
        (routed_home / ".env").write_text(
            "TOK_SRC=999:routed-expanded\nTELEGRAM_BOT_TOKEN=${TOK_SRC}\n", encoding="utf-8",
        )
        origin = GatewayAdapterLifecycleMixin._credential_claim_origin(
            "sat", routed_home, Platform.TELEGRAM, "999:routed-expanded",
        )
        assert origin == "profiles/sat/.env"

    def test_resolve_home_dotenv_respects_managed_flag(self, tmp_path, monkeypatch):
        launch_home = tmp_path / "launch"
        managed_dir = tmp_path / "managed"
        launch_home.mkdir()
        managed_dir.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(launch_home))
        monkeypatch.setattr("hermes_cli.managed_scope.get_managed_dir", lambda: managed_dir)

        (launch_home / ".env").write_text("TELEGRAM_BOT_TOKEN=user-tok\n", encoding="utf-8")
        (managed_dir / ".env").write_text("TELEGRAM_BOT_TOKEN=managed-tok\n", encoding="utf-8")

        assert env_loader.resolve_home_dotenv(launch_home, include_managed=False)["TELEGRAM_BOT_TOKEN"] == "user-tok"
        assert env_loader.resolve_home_dotenv(launch_home)["TELEGRAM_BOT_TOKEN"] == "managed-tok"

    def test_managed_only_service_choice_and_overridden_scrubbing(self, tmp_path, monkeypatch):
        """Managed-only choice expands even without a home .env; overridden home passwords still scrub."""
        home = tmp_path / "home"
        managed_dir = tmp_path / "managed"
        home.mkdir()
        managed_dir.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.delenv("MY_CHOICE", raising=False)
        monkeypatch.setattr("hermes_cli.managed_scope.get_managed_dir", lambda: managed_dir)

        (managed_dir / ".env").write_text(
            "MY_CHOICE=decline\nHERMES_DASHBOARD_BASIC_AUTH_PASSWORD=managed-pass-9999\n",
            encoding="utf-8",
        )
        # No home/.env yet: managed-only choice still resolves.
        expanded = _expand_choice_from_dotenv({"gateway": {"service_install_choice": "${MY_CHOICE}"}})
        assert expanded["gateway"]["service_install_choice"] == "decline"

        # Home/.env sets a different password that managed/.env overrides: BOTH must be scrubbed.
        (home / ".env").write_text(
            "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD=home-pass-1111\n", encoding="utf-8",
        )
        scrubbed = _secret_values(home)
        assert "home-pass-1111" in scrubbed
        assert "managed-pass-9999" in scrubbed

    def test_routed_hermes_home_parity_and_runs_elsewhere_managed_layer(self, tmp_path, monkeypatch):
        """Routed ${HERMES_HOME} resolves to the routed home in both readers; runs_elsewhere skips
        only the foreign home's .env while keeping managed .env for include_managed=True."""
        launch_home = tmp_path / "launch"
        routed_home = launch_home / "profiles" / "sat"
        managed_dir = tmp_path / "managed"
        routed_home.mkdir(parents=True)
        managed_dir.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(launch_home))
        monkeypatch.setattr("hermes_cli.managed_scope.get_managed_dir", lambda: managed_dir)

        (routed_home / ".env").write_text("DATA_DIR=${HERMES_HOME}/data\n", encoding="utf-8")
        assert build_profile_secret_scope(routed_home)["DATA_DIR"] == f"{routed_home}/data"
        assert env_loader.resolve_home_dotenv(routed_home, include_managed=False)["DATA_DIR"] == f"{routed_home}/data"

        (managed_dir / ".env").write_text("MANAGED_KEY=admin-val\n", encoding="utf-8")
        monkeypatch.setattr("hermes_cli.env_loader._home_runs_elsewhere", lambda _h: True)
        assert env_loader.resolve_home_dotenv(routed_home, include_managed=False) == {}
        assert env_loader.resolve_home_dotenv(routed_home) == {"MANAGED_KEY": "admin-val"}

    def test_a_served_homes_templates_never_read_the_launch_environment(self, tmp_path, monkeypatch):
        """A served profile's ``${VAR}`` falls back to process-global names only, by default: the launch
        profile's exported secret is not the served profile's value."""
        launch_home = tmp_path / "launch"
        routed_home = launch_home / "profiles" / "sat"
        routed_home.mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(launch_home))
        monkeypatch.setattr("hermes_cli.managed_scope.get_managed_dir", lambda: None)
        monkeypatch.setenv("LAUNCH_ONLY_TOKEN", "launch-secret")
        (routed_home / ".env").write_text("SAT_TOKEN=${LAUNCH_ONLY_TOKEN:-sat-default}\n", encoding="utf-8")
        (launch_home / ".env").write_text("OWN_TOKEN=${LAUNCH_ONLY_TOKEN:-launch-default}\n", encoding="utf-8")

        assert env_loader.resolve_home_dotenv(routed_home) == {"SAT_TOKEN": "sat-default"}
        assert build_profile_secret_scope(routed_home)["SAT_TOKEN"] == "sat-default"
        assert env_loader.resolve_home_dotenv(launch_home) == {"OWN_TOKEN": "launch-secret"}
        # A caller that owns the served home by its own rule (the plugin host's launcher) gets the live env.
        assert build_profile_secret_scope(routed_home, process_home=True)["SAT_TOKEN"] == "launch-secret"

    def test_utf16_dotenv_parity_across_routed_readers(self, tmp_path, monkeypatch):
        """UTF-16 BOM .env decodes identically in secret_scope and profile_channels."""
        launch_home = tmp_path / "launch"
        routed_home = launch_home / "profiles" / "sat"
        routed_home.mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(launch_home))

        (routed_home / ".env").write_bytes("TOK_BASE=utf16-tok\nTELEGRAM_BOT_TOKEN=${TOK_BASE}\n".encode("utf-16"))
        assert build_profile_secret_scope(routed_home)["TELEGRAM_BOT_TOKEN"] == "utf16-tok"
        assert _env_values(routed_home / ".env")["TELEGRAM_BOT_TOKEN"] == "utf16-tok"

    def test_launcher_template_blocker_handles_bare_sign_in_key(self, tmp_path):
        """Regression for Greptile/Argus blocker: bare sign-in keys must not raise KeyError."""
        from types import SimpleNamespace
        from hermes_cli.gateway_migrate_backends_plan import launcher_template_blocker

        home = tmp_path / "home"
        home.mkdir()
        host = SimpleNamespace(
            home=home,
            managed_env=dict,
            gateway_environment=lambda: ({"FOO": "new-val"}, None),
        )
        # Bare sign-in key alone: returns None, never KeyError.
        (home / ".env").write_text("HERMES_DASHBOARD_SESSION_TOKEN\n", encoding="utf-8")
        assert launcher_template_blocker(host, {"FOO": "old-val"}) is None

        # Bare FOO followed by sign-in password referencing ${FOO}: blocks when launcher != gateway env.
        (home / ".env").write_text(
            "FOO\nHERMES_DASHBOARD_BASIC_AUTH_PASSWORD=${FOO:-fallback}\n", encoding="utf-8",
        )
        msg = launcher_template_blocker(host, {"FOO": "old-val"})
        assert msg is not None and "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD" in msg
