"""`hermes doctor`: advisory for provider keys set only in the shell.

A provider key exported in the user's interactive shell is not seen by a gateway
started by launchd / systemd (those units do not inherit the shell env); the gateway
reads ~/.hermes/.env plus the project .env, the home's .op.env, the managed .env and
configured external secret sources. The check must not flag keys those layers supply,
and must stay advisory so an unused exported key never fails `hermes doctor`.
"""

import contextlib
import io
from argparse import Namespace

import pytest

from hermes_cli import doctor as doctor_mod
from hermes_cli import doctor_config


class TestShellEnvDotenvMismatches:
    """Shell-only provider keys are a doctor advisory; keys the gateway can load from its other
    dotenv layers (project .env, .op.env, managed .env, external secret sources) are not flagged."""

    @pytest.fixture(autouse=True)
    def _isolated_layers(self, monkeypatch, tmp_path):
        from hermes_cli import config as cfg_mod
        project = tmp_path / "project"
        project.mkdir()
        monkeypatch.setattr(cfg_mod, "get_project_root", lambda: project)
        monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)
        monkeypatch.delenv("OP_SERVICE_ACCOUNT_TOKEN", raising=False)
        for name in doctor_config._dotenv_required_provider_keys():
            monkeypatch.delenv(name, raising=False)
        return project

    def test_no_mismatch_when_nothing_set(self, monkeypatch, tmp_path):
        # No shell keys, no .env file → empty list.
        from hermes_cli import config as cfg_mod
        monkeypatch.setattr(cfg_mod, "get_env_path", lambda: tmp_path / ".env")
        assert doctor_config._shell_env_dotenv_mismatches() == []

    def test_no_mismatch_when_keys_match(self, monkeypatch, tmp_path):
        from hermes_cli import config as cfg_mod
        env_path = tmp_path / ".env"
        env_path.write_text("OPENCODE_GO_API_KEY=sk-abc\nOPENAI_API_KEY=sk-openai\n")
        monkeypatch.setattr(cfg_mod, "get_env_path", lambda: env_path)
        monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-abc")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
        assert doctor_config._shell_env_dotenv_mismatches() == []

    def test_mismatch_when_key_in_shell_only(self, monkeypatch, tmp_path):
        from hermes_cli import config as cfg_mod
        env_path = tmp_path / ".env"
        env_path.write_text("# empty .env\n")
        monkeypatch.setattr(cfg_mod, "get_env_path", lambda: env_path)
        monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-shell-only")
        result = doctor_config._shell_env_dotenv_mismatches()
        assert "OPENCODE_GO_API_KEY" in result
        assert "OPENAI_API_KEY" not in result

    def test_mismatch_when_dotenv_missing_but_keys_in_shell(self, monkeypatch, tmp_path):
        # Shell has the key and ~/.hermes/.env does not exist.
        from hermes_cli import config as cfg_mod
        monkeypatch.setattr(cfg_mod, "get_env_path", lambda: tmp_path / "nonexistent.env")
        monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-shell-only")
        result = doctor_config._shell_env_dotenv_mismatches()
        assert "OPENCODE_GO_API_KEY" in result

    def test_ignores_empty_values(self, monkeypatch, tmp_path):
        from hermes_cli import config as cfg_mod
        env_path = tmp_path / ".env"
        env_path.write_text("OPENCODE_GO_API_KEY=sk-abc\n")
        monkeypatch.setattr(cfg_mod, "get_env_path", lambda: env_path)
        # Empty string in shell is not a real key, should not be flagged.
        monkeypatch.setenv("OPENCODE_GO_API_KEY", "")
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        assert doctor_config._shell_env_dotenv_mismatches() == []

    def test_returns_empty_list_on_load_error(self, monkeypatch):
        from hermes_cli import config as cfg_mod
        def _boom():
            raise RuntimeError("corrupt .env")
        monkeypatch.setattr(cfg_mod, "load_env", _boom)
        monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-abc")
        assert doctor_config._shell_env_dotenv_mismatches() == []

    def test_covers_google_gemini_provider_keys(self, monkeypatch, tmp_path):
        # GOOGLE_API_KEY / GEMINI_API_KEY (Google AI Studio) must be covered;
        # a hardcoded list omitting them was the gap flagged in review. The
        # registry-derived set is unioned with the curated base that carries
        # them, so they are included.
        from hermes_cli import config as cfg_mod
        monkeypatch.setattr(cfg_mod, "get_env_path", lambda: tmp_path / "nonexistent.env")
        monkeypatch.setenv("GOOGLE_API_KEY", "sk-google-shell-only")
        assert "GOOGLE_API_KEY" in doctor_config._shell_env_dotenv_mismatches()

    def test_excludes_shared_git_oauth_tokens(self, monkeypatch, tmp_path):
        # Shared git/OAuth tokens (GITHUB_TOKEN, GH_TOKEN) are commonly exported
        # in the shell for non-provider reasons; deriving from the registry must
        # not flag them as provider mismatches (only *_API_KEY names are taken).
        from hermes_cli import config as cfg_mod
        monkeypatch.setattr(cfg_mod, "get_env_path", lambda: tmp_path / "nonexistent.env")
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_shellonly")
        monkeypatch.setenv("GH_TOKEN", "ghp_shellonly")
        result = doctor_config._shell_env_dotenv_mismatches()
        assert "GITHUB_TOKEN" not in result
        assert "GH_TOKEN" not in result

    def test_excludes_key_supplied_by_project_dotenv(self, monkeypatch, tmp_path, _isolated_layers):
        # The gateway loads the project .env at startup (gateway/run.py), so a key there is not
        # shell-only even when ~/.hermes/.env does not define it.
        from hermes_cli import config as cfg_mod
        (_isolated_layers / ".env").write_text("OPENCODE_GO_API_KEY=sk-project\n", encoding="utf-8")
        home = tmp_path / "home"
        home.mkdir()
        env_path = home / ".env"
        env_path.write_text("# empty .env\n", encoding="utf-8")
        monkeypatch.setattr(cfg_mod, "get_env_path", lambda: env_path)
        monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-shell")
        assert doctor_config._shell_env_dotenv_mismatches() == []

    def test_excludes_key_supplied_by_op_dotenv(self, monkeypatch, tmp_path):
        from hermes_cli import config as cfg_mod
        home = tmp_path / "home"
        home.mkdir()
        env_path = home / ".env"
        env_path.write_text("# empty .env\n", encoding="utf-8")
        (home / ".op.env").write_text("OPENCODE_GO_API_KEY=op://vault/item/key\n", encoding="utf-8")
        monkeypatch.setattr(cfg_mod, "get_env_path", lambda: env_path)
        monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-shell")
        assert doctor_config._shell_env_dotenv_mismatches() == []

    def test_excludes_key_supplied_by_managed_dotenv(self, monkeypatch, tmp_path):
        from hermes_cli import config as cfg_mod
        managed = tmp_path / "managed"
        managed.mkdir()
        (managed / ".env").write_text("OPENCODE_GO_API_KEY=sk-managed\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
        home = tmp_path / "home"
        home.mkdir()
        env_path = home / ".env"
        env_path.write_text("# empty .env\n", encoding="utf-8")
        monkeypatch.setattr(cfg_mod, "get_env_path", lambda: env_path)
        monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-shell")
        assert doctor_config._shell_env_dotenv_mismatches() == []

    def test_excludes_key_supplied_by_external_secret_source(self, monkeypatch, tmp_path):
        from hermes_cli import config as cfg_mod
        from hermes_cli import env_loader
        monkeypatch.setattr(env_loader, "source_supplied_names", lambda: ("OPENCODE_GO_API_KEY",))
        home = tmp_path / "home"
        home.mkdir()
        env_path = home / ".env"
        env_path.write_text("# empty .env\n", encoding="utf-8")
        monkeypatch.setattr(cfg_mod, "get_env_path", lambda: env_path)
        monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-shell")
        assert doctor_config._shell_env_dotenv_mismatches() == []

    def test_check_env_file_warns_without_recording_issue(self, monkeypatch, tmp_path):
        # Behaviour contract: a shell-only key for an unused provider surfaces as an advisory
        # row; it does not enter the issue list (which would make `hermes doctor` exit 1).
        home = tmp_path / ".hermes"
        home.mkdir()
        (home / "config.yaml").write_text(
            "model:\n  provider: openai\n  default: gpt-5\n", encoding="utf-8")
        env_path = home / ".env"
        env_path.write_text("OPENAI_API_KEY=sk-healthy\n", encoding="utf-8")
        monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
        monkeypatch.setattr(doctor_mod, "_DHH", str(home))
        from hermes_cli import config as cfg_mod
        monkeypatch.setattr(cfg_mod, "get_env_path", lambda: env_path)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-healthy")
        monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-unused")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            finding = doctor_config._check_env_file(False)
        out = buf.getvalue()
        assert "provider key(s) set in shell but missing from .env" in out
        assert "OPENCODE_GO_API_KEY" in out
        assert "the managed gateway may not see these keys" in out
        assert finding.issues == []

    def test_healthy_provider_with_unused_shell_key_keeps_exit_status_zero(self, monkeypatch, tmp_path):
        # An exported credential for an unused provider must not make `hermes doctor` fail
        # when the configured provider is healthy.
        home = tmp_path / ".hermes"
        home.mkdir()
        (home / "config.yaml").write_text(
            "model:\n  provider: openai\n  default: gpt-5\n", encoding="utf-8")
        env_path = home / ".env"
        env_path.write_text("OPENAI_API_KEY=sk-healthy\n", encoding="utf-8")
        monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
        monkeypatch.setattr(doctor_mod, "_DHH", str(home))
        from hermes_cli import config as cfg_mod
        monkeypatch.setattr(cfg_mod, "get_env_path", lambda: env_path)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-healthy")
        monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-unused")
        monkeypatch.setattr(doctor_mod, "DOCTOR_CHECKS", ((None, doctor_config._check_env_file),))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            status = doctor_mod.run_doctor(Namespace(fix=False, live=False))
        out = buf.getvalue()
        assert "OPENCODE_GO_API_KEY" in out
        assert status == 0
