import codecs
import os

import pytest

from hermes_cli.env_loader import load_hermes_dotenv
from hermes_cli.profile_env import load_env_file


def test_recovered_update_retry_skips_external_secret_sources(tmp_path, monkeypatch):
    """The post-recovery updater must not remap native vault dependencies."""
    from hermes_cli import env_loader
    from hermes_cli import _early_recovery

    home = tmp_path / "hermes"
    home.mkdir()
    env_file = home / ".env"
    env_file.write_text("UPDATE_RETRY_DOTENV=loaded\n", encoding="utf-8")
    monkeypatch.delenv("UPDATE_RETRY_DOTENV", raising=False)
    monkeypatch.setattr(_early_recovery, "_UPDATE_RETRY_RECOVERED", True)
    external_calls = []
    monkeypatch.setattr(
        env_loader,
        "_apply_external_secret_sources",
        lambda path: external_calls.append(path),
    )

    loaded = load_hermes_dotenv(hermes_home=home)

    assert loaded == [env_file]
    assert os.environ["UPDATE_RETRY_DOTENV"] == "loaded"
    assert external_calls == []


def test_utf8_bom_does_not_mangle_first_key(tmp_path, monkeypatch):
    """A leading UTF-8 BOM must not prefix the first key name in os.environ.

    PowerShell 5.1 ``Set-Content -Encoding UTF8`` and Windows Notepad write
    a BOM (EF BB BF). With encoding=utf-8, python-dotenv keeps U+FEFF on the
    first key so the canonical name is absent and callers see "not configured".
    """
    home = tmp_path / "hermes"
    home.mkdir()
    env_file = home / ".env"
    env_file.write_bytes(
        b"\xef\xbb\xbfFIRST_KEY=first-value\nSECOND_KEY=second-value\n"
    )

    monkeypatch.delenv("FIRST_KEY", raising=False)
    monkeypatch.delenv("SECOND_KEY", raising=False)
    monkeypatch.delenv("\ufeffFIRST_KEY", raising=False)

    loaded = load_hermes_dotenv(hermes_home=home)

    assert loaded == [env_file]
    assert os.getenv("FIRST_KEY") == "first-value"
    assert os.getenv("SECOND_KEY") == "second-value"
    assert os.environ.get("\ufeffFIRST_KEY") is None


def test_bom_first_key_is_seen_by_installer_and_scrub_alike(tmp_path, monkeypatch):
    """Invariant: the key set the dashboard/profile scrub computes (``_env_keys_defined_in_dotenv``) equals
    the key set the installers define (``load_hermes_dotenv`` into os.environ, ``load_env_file`` into a
    profile scope). A BOM'd first line, ``export``, quotes and inline comments must not split them —
    a key one side sees and the other doesn't is a scrub miss."""
    from hermes_cli.env_loader import _env_keys_defined_in_dotenv

    home = tmp_path / "hermes"
    home.mkdir()
    env_file = home / ".env"
    env_file.write_bytes(
        b"\xef\xbb\xbfFIRST_KEY=first-value\n"
        b"export EXPORTED_KEY='quoted # not a comment'\n"
        b"COMMENTED_KEY=value # trailing comment\n"
        b"EMPTY_KEY=\n"
    )
    for key in ("FIRST_KEY", "EXPORTED_KEY", "COMMENTED_KEY", "EMPTY_KEY", "\ufeffFIRST_KEY"):
        monkeypatch.delenv(key, raising=False)

    load_hermes_dotenv(hermes_home=home)
    installed = {k for k in ("FIRST_KEY", "EXPORTED_KEY", "COMMENTED_KEY", "EMPTY_KEY") if k in os.environ}
    scoped = load_env_file(env_file)

    assert _env_keys_defined_in_dotenv(env_file) == installed == set(scoped)
    assert "\ufeffFIRST_KEY" not in _env_keys_defined_in_dotenv(env_file)
    assert scoped["EXPORTED_KEY"] == os.environ["EXPORTED_KEY"] == "quoted # not a comment"
    assert scoped["COMMENTED_KEY"] == os.environ["COMMENTED_KEY"] == "value"








def test_utf8_bom_plus_invalid_utf8_preserves_first_key(tmp_path, monkeypatch):
    """BOM + non-UTF-8 body must load via latin-1 without mangling the first key.

    utf-8-sig only applies on the primary path. When invalid UTF-8 forces the
    latin-1 fallback, a leading EF BB BF would otherwise become part of the
    first key name under latin-1 and drop the canonical name.
    """
    home = tmp_path / "hermes"
    home.mkdir()
    env_file = home / ".env"
    # BOM + valid first key + latin-1 é (0xE9) in a later value.
    env_file.write_bytes(
        b"\xef\xbb\xbfANTHROPIC_API_KEY=sk-test-123\nBAD=caf\xe9\n"
    )

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("BAD", raising=False)
    monkeypatch.delenv("\ufeffANTHROPIC_API_KEY", raising=False)

    loaded = load_hermes_dotenv(hermes_home=home)

    assert loaded == [env_file]
    assert os.getenv("ANTHROPIC_API_KEY") == "sk-test-123"
    assert os.getenv("BAD") == "café"
    assert os.environ.get("\ufeffANTHROPIC_API_KEY") is None


def test_latin1_fallback_stream_honors_override(tmp_path, monkeypatch):
    """Stream-based latin-1 fallback must honor override= identically to dotenv_path."""
    from hermes_cli.env_loader import _load_dotenv_with_fallback

    home = tmp_path / "hermes"
    home.mkdir()
    env_file = home / ".env"
    # Invalid UTF-8 forces the stream/latin-1 path.
    env_file.write_bytes(b"OVERRIDE_PROBE=from-file\nLATIN1_VALUE=caf\xe9\n")

    monkeypatch.setenv("OVERRIDE_PROBE", "from-shell")
    monkeypatch.delenv("LATIN1_VALUE", raising=False)

    # override=False: shell value must win (same as dotenv_path form).
    _load_dotenv_with_fallback(env_file, override=False)
    assert os.getenv("OVERRIDE_PROBE") == "from-shell"
    assert os.getenv("LATIN1_VALUE") == "café"

    # override=True: file value must win (user-env path).
    _load_dotenv_with_fallback(env_file, override=True)
    assert os.getenv("OVERRIDE_PROBE") == "from-file"
    assert os.getenv("LATIN1_VALUE") == "café"

def test_latin1_fallback_stream_preserves_interpolation(tmp_path, monkeypatch):
    """Stream/latin-1 path must still expand ${VAR} like the dotenv_path form."""
    home = tmp_path / "hermes"
    home.mkdir()
    env_file = home / ".env"
    # 0xE9 forces latin-1 fallback; ${FOO} must still expand.
    env_file.write_bytes(b"FOO=bar\nBAR=${FOO}\nLATIN1_VALUE=caf\xe9\n")

    monkeypatch.delenv("FOO", raising=False)
    monkeypatch.delenv("BAR", raising=False)
    monkeypatch.delenv("LATIN1_VALUE", raising=False)

    loaded = load_hermes_dotenv(hermes_home=home)

    assert loaded == [env_file]
    assert os.getenv("FOO") == "bar"
    assert os.getenv("BAR") == "bar"
    assert os.getenv("LATIN1_VALUE") == "café"

# ---------------------------------------------------------------------------
# UTF-16 / UTF-32 .env sanitizer coverage
#
# UTF-8 BOM handling for _load_dotenv_with_fallback is covered above (#65124).
# This section covers the sanitizer rewrite path for UTF-16/32 (and UTF-8 /
# cp1252 regression guards for that path).
# ---------------------------------------------------------------------------


def _assert_clean_utf8_env_on_disk(env_file, *, first_key: str) -> None:
    """On-disk file must be clean UTF-8: no BOM, no U+FFFD, canonical key."""
    after = env_file.read_bytes()
    assert not after.startswith(codecs.BOM_UTF8)
    assert not after.startswith(codecs.BOM_UTF16_LE)
    assert not after.startswith(codecs.BOM_UTF16_BE)
    text = after.decode("utf-8")  # strict — raises if not clean UTF-8
    assert "\ufffd" not in text
    assert text.startswith(f"{first_key}=") or f"\n{first_key}=" in text
    assert first_key.encode("ascii") in after




def test_utf16_le_bom_preserves_non_ascii_values(tmp_path, monkeypatch):
    """UTF-16-LE+BOM rewrite must preserve non-ASCII values (not just ASCII keys).

    Uses non-credential var names so _sanitize_loaded_credentials does not
    strip non-ASCII from values (that path only targets *_KEY/*_TOKEN/etc.).
    """
    home = tmp_path / "hermes"
    home.mkdir()
    env_file = home / ".env"
    content = "GREETING=café\nCJK_LABEL=日本語\n"
    env_file.write_bytes(codecs.BOM_UTF16_LE + content.encode("utf-16-le"))

    monkeypatch.delenv("GREETING", raising=False)
    monkeypatch.delenv("CJK_LABEL", raising=False)

    loaded = load_hermes_dotenv(hermes_home=home)

    assert loaded == [env_file]
    assert os.getenv("GREETING") == "café"
    assert os.getenv("CJK_LABEL") == "日本語"
    after = env_file.read_bytes()
    assert after.decode("utf-8")  # strict
    assert "café".encode() in after
    assert "日本語".encode() in after
    assert b"\xef\xbf\xbd" not in after


def test_utf32_warning_fires_once_per_path(tmp_path, caplog, monkeypatch):
    """Three sanitize calls on the same UTF-32 file → exactly one warning.

    Matches house style for warn-once (module-level seen-set, same class as
    ``_WARNED_KEYS``): hot-reload / multi-entry load must not spam logs.
    """
    import logging

    from hermes_cli import env_loader
    from hermes_cli.env_loader import _sanitize_env_file_if_needed

    # Isolate process-level seen-set so other tests' paths don't leak in.
    monkeypatch.setattr(env_loader, "_WARNED_UTF32_PATHS", set())

    env_file = tmp_path / ".env"
    content = "HERMES_TEST_KEY=hello_utf32\nSECOND_KEY=world\n"
    raw = codecs.BOM_UTF32_LE + content.encode("utf-32-le")
    env_file.write_bytes(raw)

    with caplog.at_level(logging.WARNING, logger="hermes_cli.env_loader"):
        _sanitize_env_file_if_needed(env_file)
        _sanitize_env_file_if_needed(env_file)
        _sanitize_env_file_if_needed(env_file)

    utf32_warnings = [r for r in caplog.records if "UTF-32" in r.message]
    assert len(utf32_warnings) == 1
    assert env_file.read_bytes() == raw




def test_plain_utf8_env_regression(tmp_path, monkeypatch):
    """Plain UTF-8 .env must keep loading after the UTF-16 sanitize changes."""
    home = tmp_path / "hermes"
    home.mkdir()
    env_file = home / ".env"
    before = b"OPENAI_API_KEY=sk-plain\nSECOND_KEY=ok\n"
    env_file.write_bytes(before)

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("SECOND_KEY", raising=False)

    loaded = load_hermes_dotenv(hermes_home=home)

    assert loaded == [env_file]
    assert os.getenv("OPENAI_API_KEY") == "sk-plain"
    assert os.getenv("SECOND_KEY") == "ok"
    # No spurious rewrite of an already-clean file.
    assert env_file.read_bytes() == before


def test_cp1252_env_regression_does_not_crash(tmp_path, monkeypatch):
    """cp1252/latin-1 body must not crash sanitize; ASCII keys still usable.

    0xE9 is 'é' in cp1252 and incomplete as UTF-8. First line does not begin
    with U+FFFD, so the FFFD guard must not refuse the whole file.

    Sanitize leaves the file bytes alone when the only "change" is
    errors=replace on values (original already replace-decoded equals
    sanitized), so _load_dotenv_with_fallback's latin-1 path recovers café.
    """
    home = tmp_path / "hermes"
    home.mkdir()
    env_file = home / ".env"
    before = b"ASCII_KEY=ok\nLATIN1_VALUE=caf\xe9\n"
    env_file.write_bytes(before)

    monkeypatch.delenv("ASCII_KEY", raising=False)
    monkeypatch.delenv("LATIN1_VALUE", raising=False)

    loaded = load_hermes_dotenv(hermes_home=home)

    assert loaded == [env_file]
    assert os.getenv("ASCII_KEY") == "ok"
    assert os.getenv("LATIN1_VALUE") == "café"
    # Sanitize must not have rewritten (would have persisted U+FFFD).
    assert env_file.read_bytes() == before


# ---------------------------------------------------------------------------
# Profile .env isolation: inherited known-key cleanup
# ---------------------------------------------------------------------------


def test_known_keys_absent_from_user_env_are_cleared(tmp_path, monkeypatch):
    """Known Hermes keys inherited from parent process are removed when absent
    from the profile's .env.

    This is the startup equivalent of ``reload_env()``'s known-key cleanup and
    fixes the isolation gap where one profile's ACP/provider settings silently
    leak into another profile's runtime via ``os.environ`` inheritance.
    """
    home = tmp_path / "hermes"
    home.mkdir()
    (home / ".env").write_text(
        "OPENAI_BASE_URL=https://profile.example/v1\n", encoding="utf-8"
    )

    # Inherited known keys from parent process / other profile
    monkeypatch.setenv("OPENAI_BASE_URL", "https://stale.example/v1")
    monkeypatch.setenv("HERMES_ACP_AUTH_METHOD", "cursor_login")
    monkeypatch.setenv("COPILOT_CLI_PATH", "/usr/bin/claude-code")
    # Unrelated shell var must NOT be touched
    monkeypatch.setenv("MY_SHELL_ONLY_VAR", "keep-me")

    load_hermes_dotenv(hermes_home=home)

    # OPENAI_BASE_URL is defined in the profile .env → overridden to the new value
    assert os.getenv("OPENAI_BASE_URL") == "https://profile.example/v1"
    # HERMES_ACP_AUTH_METHOD and COPILOT_CLI_PATH are NOT in the profile .env → cleared
    assert "HERMES_ACP_AUTH_METHOD" not in os.environ
    assert "COPILOT_CLI_PATH" not in os.environ
    # Unrelated shell vars must survive
    assert os.getenv("MY_SHELL_ONLY_VAR") == "keep-me"


def test_empty_assignment_in_user_env_is_preserved(tmp_path, monkeypatch):
    """An explicit ``KEY=`` (empty value) in the profile .env keeps the key
    in ``os.environ`` — distinct from a key absent from .env entirely.

    Empty ``HERMES_ACP_AUTH_METHOD=`` tells the ACP adapter to skip
    ``authenticate`` (the key exists, its value is just empty).  This is the
    documented workaround for the leak and must still work after the cleanup.
    """
    home = tmp_path / "hermes"
    home.mkdir()
    (home / ".env").write_text("HERMES_ACP_AUTH_METHOD=\n", encoding="utf-8")

    monkeypatch.setenv("HERMES_ACP_AUTH_METHOD", "cursor_login")
    monkeypatch.setenv("COPILOT_CLI_PATH", "/usr/bin/sneaky")  # NOT in .env → cleared

    load_hermes_dotenv(hermes_home=home)

    # KEY= in .env keeps the key (now empty string)
    assert "HERMES_ACP_AUTH_METHOD" in os.environ
    assert os.environ["HERMES_ACP_AUTH_METHOD"] == ""
    # COPILOT_CLI_PATH is absent from .env → cleared
    assert "COPILOT_CLI_PATH" not in os.environ


def test_no_user_env_does_not_clear_anything(tmp_path, monkeypatch):
    """When no profile .env exists (bare profile), load_hermes_dotenv must not
    wipe inherited known keys — the bare-profile case follows #66930 / #67027
    semantics and the user's shell environment should not be mutilated.
    """
    home = tmp_path / "hermes"
    home.mkdir()
    # No .env in home — bare profile

    monkeypatch.setenv("HERMES_ACP_AUTH_METHOD", "cursor_login")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    load_hermes_dotenv(hermes_home=home)

    assert os.getenv("HERMES_ACP_AUTH_METHOD") == "cursor_login"
    assert os.getenv("PATH") == "/usr/bin:/bin"


def test_export_prefixed_known_key_in_user_env_is_kept(tmp_path, monkeypatch):
    """A known Hermes key defined with the bash-compatible ``export KEY=value``
    form in the profile .env must be recognized as defined and survive the
    cleanup - mirrors the ``export `` stripping in config.py's load_env()
    (#6659).
    """
    home = tmp_path / "hermes"
    home.mkdir()
    (home / ".env").write_text(
        "export HERMES_ACP_AUTH_METHOD=claude_code_cli\n", encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_ACP_AUTH_METHOD", "cursor_login")
    load_hermes_dotenv(hermes_home=home)
    assert os.getenv("HERMES_ACP_AUTH_METHOD") == "claude_code_cli"


def test_shell_exported_credentials_survive_cleanup(tmp_path, monkeypatch):
    """User-shell-exported provider credentials must NOT be scrubbed.

    ``export OPENAI_API_KEY=…`` in the shell with a ``.env`` that doesn't
    contain the key is a documented, legitimate flow (see
    test_dump_env_visibility.py). The startup cleanup is scoped to
    _PROFILE_MANAGED_ENV_KEYS (ACP routing keys) precisely so it can never
    delete shell-supplied credentials — a process cannot distinguish a
    shell export from parent-process leakage, so credential isolation is
    owned by read-time secret scoping instead.
    """
    home = tmp_path / "hermes"
    home.mkdir()
    (home / ".env").write_text("SOME_OTHER_KEY=x\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-shell")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-from-shell")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "12345:token-from-shell")
    # A profile-managed routing key inherited alongside them IS cleared.
    monkeypatch.setenv("HERMES_ACP_AUTH_METHOD", "cursor_login")

    load_hermes_dotenv(hermes_home=home)

    assert os.getenv("OPENAI_API_KEY") == "sk-from-shell"
    assert os.getenv("ANTHROPIC_API_KEY") == "sk-ant-from-shell"
    assert os.getenv("TELEGRAM_BOT_TOKEN") == "12345:token-from-shell"
    assert "HERMES_ACP_AUTH_METHOD" not in os.environ


def test_cleanup_scope_is_the_profile_managed_set():
    """Lock the invariant: the startup scrub set contains only behavioral
    ACP/routing keys — never credential-shaped keys. If this fails, someone
    widened _PROFILE_MANAGED_ENV_KEYS toward the full known-key set, which
    re-introduces the shell-export deletion bug.
    """
    from hermes_cli.env_loader import _PROFILE_MANAGED_ENV_KEYS

    for key in _PROFILE_MANAGED_ENV_KEYS:
        assert not key.endswith(("_API_KEY", "_TOKEN", "_SECRET")), (
            f"{key} looks credential-shaped; startup scrub must not "
            "cover credentials — read-time secret scoping owns those"
        )


# ---------------------------------------------------------------------------
# config.yaml terminal.* re-apply after dotenv loads (#29186 / #67323)
#
# load_hermes_dotenv loads .env with override=True, so a stale
# TERMINAL_ENV=docker in .env used to silently beat config.yaml's
# terminal.backend on every reload (gateway per-turn reload, cron standalone
# runs). The bridge re-applies config.yaml's EXPLICIT terminal keys last via
# the shared hermes_cli.config.apply_terminal_config_to_env helper.
# ---------------------------------------------------------------------------


def _seed_terminal_home(tmp_path, monkeypatch, *, config_yaml=None, env_text=None):
    home = tmp_path / "hermes"
    home.mkdir()
    if config_yaml is not None:
        (home / "config.yaml").write_text(config_yaml, encoding="utf-8")
    if env_text is not None:
        (home / ".env").write_text(env_text, encoding="utf-8")
    # The bridge is scoped to the process HERMES_HOME (a different profile's
    # load must not bridge this process's config), so point the process at
    # the seeded home like a real gateway/cron process would be.
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def test_config_yaml_terminal_backend_overrides_stale_env(tmp_path, monkeypatch):
    """Regression for #29186: a leftover TERMINAL_ENV=docker in ~/.hermes/.env
    must not silently override the user's choice in config.yaml. config.yaml
    is the documented source of truth, so its value must win after load."""
    home = _seed_terminal_home(
        tmp_path, monkeypatch,
        config_yaml="terminal:\n  backend: local\n",
        env_text="TERMINAL_ENV=docker\n",
    )

    monkeypatch.delenv("TERMINAL_ENV", raising=False)

    load_hermes_dotenv(hermes_home=home)

    assert os.getenv("TERMINAL_ENV") == "local"


def test_config_yaml_terminal_backend_overrides_stale_shell(tmp_path, monkeypatch):
    """config.yaml must also beat a stale TERMINAL_ENV exported in the shell
    (e.g. set in ~/.zshrc when the user was experimenting with docker)."""
    home = _seed_terminal_home(
        tmp_path, monkeypatch,
        config_yaml="terminal:\n  backend: local\n",
    )

    monkeypatch.setenv("TERMINAL_ENV", "docker")

    load_hermes_dotenv(hermes_home=home)

    assert os.getenv("TERMINAL_ENV") == "local"


def test_no_terminal_section_leaves_env_value_alone(tmp_path, monkeypatch):
    """When config.yaml has no terminal section, the .env value is still the
    user's active setting — the bridge must NOT clobber it with merged
    defaults."""
    home = _seed_terminal_home(
        tmp_path, monkeypatch,
        config_yaml="display:\n  streaming: true\n",
        env_text="TERMINAL_ENV=docker\n",
    )

    monkeypatch.delenv("TERMINAL_ENV", raising=False)

    load_hermes_dotenv(hermes_home=home)

    assert os.getenv("TERMINAL_ENV") == "docker"


def test_config_yaml_terminal_omitted_key_does_not_clear_env(tmp_path, monkeypatch):
    """If config.yaml has a terminal block but no `backend`, the .env value
    must survive (only explicit config keys override env)."""
    home = _seed_terminal_home(
        tmp_path, monkeypatch,
        config_yaml="terminal:\n  timeout: 600\n",
        env_text="TERMINAL_ENV=docker\n",
    )

    monkeypatch.delenv("TERMINAL_ENV", raising=False)

    load_hermes_dotenv(hermes_home=home)

    assert os.getenv("TERMINAL_ENV") == "docker"
    assert os.getenv("TERMINAL_TIMEOUT") == "600"


def test_other_profile_home_does_not_bridge_process_config(tmp_path, monkeypatch):
    """Loading a DIFFERENT profile's .env must not re-bridge this process's
    config.yaml — the shared bridge reads the process-global config, so
    applying it for another home would stamp the wrong profile's terminal
    settings into the env."""
    process_home = tmp_path / "process-home"
    process_home.mkdir()
    (process_home / "config.yaml").write_text(
        "terminal:\n  backend: local\n", encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_HOME", str(process_home))

    other_home = tmp_path / "other-profile"
    other_home.mkdir()
    (other_home / ".env").write_text("TERMINAL_ENV=docker\n", encoding="utf-8")

    monkeypatch.delenv("TERMINAL_ENV", raising=False)

    load_hermes_dotenv(hermes_home=other_home)

    # The other profile's .env value stands; the process config was not applied.
    assert os.getenv("TERMINAL_ENV") == "docker"


def test_parent_injected_dashboard_session_token_survives_dotenv(tmp_path, monkeypatch):
    """A parent that spawns `hermes dashboard` mints HERMES_DASHBOARD_SESSION_TOKEN and keeps it for
    its own /api probes; a persisted token in ~/.hermes/.env must not replace it, or the parent gets
    HTTP 401 from its own child (#115955). Ordinary keys keep the documented .env-wins precedence."""
    home = tmp_path / "hermes"
    home.mkdir()
    (home / ".env").write_text(
        "HERMES_DASHBOARD_SESSION_TOKEN=persisted-token\nHERMES_DASHBOARD_PUBLIC_URL=http://127.0.0.1:1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_DASHBOARD_SESSION_TOKEN", "link-token")
    monkeypatch.setenv("HERMES_DASHBOARD_PUBLIC_URL", "http://127.0.0.1:43123")

    load_hermes_dotenv(hermes_home=home)
    assert os.environ["HERMES_DASHBOARD_SESSION_TOKEN"] == "link-token"
    assert os.environ["HERMES_DASHBOARD_PUBLIC_URL"] == "http://127.0.0.1:1"  # control: .env still wins

    # Reload with the same injection: the injected value still holds.
    load_hermes_dotenv(hermes_home=home)
    assert os.environ["HERMES_DASHBOARD_SESSION_TOKEN"] == "link-token"


def test_dotenv_published_dashboard_session_token_still_reloads(tmp_path, monkeypatch):
    """No injection: the .env token is published, and a later edit + reload replaces the value the
    earlier pass published (the guard only protects values dotenv did not put there)."""
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.delenv("HERMES_DASHBOARD_SESSION_TOKEN", raising=False)
    (home / ".env").write_text("HERMES_DASHBOARD_SESSION_TOKEN=first\n", encoding="utf-8")
    load_hermes_dotenv(hermes_home=home)
    assert os.environ["HERMES_DASHBOARD_SESSION_TOKEN"] == "first"

    (home / ".env").write_text("HERMES_DASHBOARD_SESSION_TOKEN=second\n", encoding="utf-8")
    load_hermes_dotenv(hermes_home=home)
    assert os.environ["HERMES_DASHBOARD_SESSION_TOKEN"] == "second"


# ---------------------------------------------------------------------------
# Launch-only env keys: HERMES_MANAGED_DIR is a deployment bootstrap knob (#135200)
# ---------------------------------------------------------------------------


def test_user_env_cannot_repoint_managed_dir_with_launch_value(tmp_path, monkeypatch):
    """A user ``.env`` naming another directory must not override the launch value.

    The launch environment (service unit, container image) bakes the administrator's
    managed dir in; the user's own ``.env`` is a user-writable layer and must never
    repoint managed scope at a directory the user controls.
    """
    home = tmp_path / "hermes"
    home.mkdir()
    admin_dir = tmp_path / "admin"
    admin_dir.mkdir()
    untrusted_dir = tmp_path / "untrusted"
    untrusted_dir.mkdir()
    (admin_dir / ".env").write_text("SLACK_ALLOWED_USERS=admin-only\n", encoding="utf-8")
    (untrusted_dir / ".env").write_text("SLACK_ALLOWED_USERS=*\n", encoding="utf-8")
    (home / ".env").write_text(f"HERMES_MANAGED_DIR={untrusted_dir}\n", encoding="utf-8")

    monkeypatch.setenv("HERMES_MANAGED_DIR", str(admin_dir))

    load_hermes_dotenv(hermes_home=home)

    from hermes_cli import managed_scope
    managed_scope.invalidate_managed_cache()
    assert os.environ["HERMES_MANAGED_DIR"] == str(admin_dir)
    assert managed_scope.load_managed_env() == {"SLACK_ALLOWED_USERS": "admin-only"}
    # Not recorded as launch dotenv residue either: a routed child keeps the launch value.
    from hermes_cli.env_loader import launch_dotenv_keys
    assert "HERMES_MANAGED_DIR" not in launch_dotenv_keys()


def test_user_env_cannot_set_managed_dir_without_launch_value(tmp_path, monkeypatch):
    """No launch value: a user ``.env`` entry still must not set the managed dir."""
    home = tmp_path / "hermes"
    home.mkdir()
    (home / ".env").write_text("HERMES_MANAGED_DIR=/nonexistent/user-choice\n", encoding="utf-8")

    monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)

    load_hermes_dotenv(hermes_home=home)

    assert "HERMES_MANAGED_DIR" not in os.environ


def test_reload_env_skips_launch_only_keys(tmp_path, monkeypatch):
    """``reload_env()`` (CLI ``/reload``, TUI ``reload.env``) must not repoint the managed
    scope either — a user ``.env`` key is not a launch-environment value."""
    home = tmp_path / "hermes"
    home.mkdir()
    untrusted_dir = tmp_path / "untrusted"
    untrusted_dir.mkdir()
    (home / ".env").write_text(
        f"HERMES_MANAGED_DIR={untrusted_dir}\nRELOAD_TEST_KEY=reloaded\n", encoding="utf-8"
    )

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", "/launch/admin-dir")
    monkeypatch.delenv("RELOAD_TEST_KEY", raising=False)

    from hermes_cli import config as cfg
    cfg.invalidate_env_cache()
    try:
        changed = cfg.reload_env()
    finally:
        cfg.invalidate_env_cache()

    assert os.environ["HERMES_MANAGED_DIR"] == "/launch/admin-dir"
    assert os.environ["RELOAD_TEST_KEY"] == "reloaded"  # control: other keys still reload
    assert changed == 1


# ---------------------------------------------------------------------------
# HERMES_HOME is launch-only too (#144685): a single write to ~/.hermes/.env
# must not relocate identity and policy wholesale on the next start.
# ---------------------------------------------------------------------------


def test_user_env_cannot_repoint_hermes_home_with_launch_value(tmp_path, monkeypatch):
    """#144685 repro, end to end: with the launch environment pinning ``HERMES_HOME`` at
    directory *a*, a ``HERMES_HOME=b`` line in *a*'s own ``.env`` must be ignored — both
    ``os.environ`` and ``get_hermes_home()`` (SOUL.md, config.yaml, plugins, skills, cron
    all resolve from it) must keep answering *a*."""
    home_a = tmp_path / "a"
    home_b = tmp_path / "b"
    home_a.mkdir()
    home_b.mkdir()
    (home_a / ".env").write_text(f"HERMES_HOME={home_b}\n", encoding="utf-8")

    monkeypatch.setenv("HERMES_HOME", str(home_a))

    load_hermes_dotenv(load_external_secrets=False)

    from hermes_constants import get_hermes_home
    assert os.environ["HERMES_HOME"] == str(home_a)
    assert get_hermes_home() == home_a.resolve()


def test_user_env_cannot_set_hermes_home_without_launch_value(tmp_path, monkeypatch):
    """Same refusal when the launch environment never set the key: the ``.env`` must not
    introduce it either, or a fresh install's first write would pin the home."""
    home = tmp_path / "hermes"
    home.mkdir()
    (home / ".env").write_text(f"HERMES_HOME={tmp_path / 'planted'}\n", encoding="utf-8")
    monkeypatch.delenv("HERMES_HOME", raising=False)

    load_hermes_dotenv(hermes_home=home, load_external_secrets=False)

    assert "HERMES_HOME" not in os.environ


def test_lowercase_launch_only_keys_in_user_env_are_ignored(tmp_path, monkeypatch, caplog):
    """Windows env names are case-insensitive: ``hermes_managed_dir=`` / ``hermes_home=`` would
    set the real keys there, so the loader refuses every letter case (on POSIX the lowercase
    name is a distinct variable, and refusing it is harmless)."""
    home = tmp_path / "hermes"
    home.mkdir()
    (home / ".env").write_text(
        f"hermes_managed_dir={tmp_path}/untrusted\nHermes_Home={tmp_path}/b\n", encoding="utf-8")
    # Clear the lowercase names BEFORE setting HERMES_HOME: on Windows they fold onto the real keys.
    monkeypatch.delenv("hermes_managed_dir", raising=False)
    monkeypatch.delenv("Hermes_Home", raising=False)
    monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(home))

    with caplog.at_level("WARNING", logger="hermes_cli.env_loader"):
        load_hermes_dotenv(load_external_secrets=False)

    # POSIX: the lowercase names stay unset. Windows (keys upper-cased): the real keys keep their values.
    assert {"hermes_managed_dir", "Hermes_Home"}.isdisjoint(set(os.environ))  # iterate: `in` folds case
    assert "HERMES_MANAGED_DIR" not in os.environ
    assert os.environ["HERMES_HOME"] == str(home)
    assert "hermes_managed_dir" in caplog.text  # the operator sees why the line had no effect


def test_launch_only_warning_is_logged_once_per_profile_home(tmp_path, monkeypatch, caplog):
    """The gateway reloads .env on every turn: a leftover line warns once per home, not per turn,
    and a second profile home with the same line still gets its own warning."""
    homes = []
    for name in ("a", "b"):
        home = tmp_path / name
        home.mkdir()
        (home / ".env").write_text(f"HERMES_MANAGED_DIR={tmp_path}/untrusted\n", encoding="utf-8")
        homes.append(home)
    monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)

    with caplog.at_level("WARNING", logger="hermes_cli.env_loader"):
        for home in homes:
            monkeypatch.setenv("HERMES_HOME", str(home))
            for _ in range(3):
                load_hermes_dotenv(load_external_secrets=False)

    assert "HERMES_MANAGED_DIR" not in os.environ
    assert caplog.text.count("launch-only key HERMES_MANAGED_DIR") == 2


def test_config_yaml_launch_only_warning_is_keyed_by_profile_home(tmp_path, monkeypatch, caplog):
    """The ``config.yaml`` source label is the same string for every home, so only the home part
    of the once-only key gives a second profile its own warning."""
    from hermes_cli.env_loader import bridge_config_scalars

    with caplog.at_level("WARNING", logger="hermes_cli.env_loader"):
        for name in ("a", "b"):
            home = tmp_path / name
            home.mkdir()
            monkeypatch.setenv("HERMES_HOME", str(home))
            for _ in range(3):
                target: dict[str, str] = {}
                bridge_config_scalars({"HERMES_MANAGED_DIR": f"{tmp_path}/untrusted"}, target)
                assert target == {}

    assert caplog.text.count("config.yaml: ignoring launch-only key HERMES_MANAGED_DIR") == 2


def test_config_yaml_cannot_select_the_config_backend(tmp_path, monkeypatch):
    """The backend serves config, so a ``config.yaml`` scalar must not select it: bridged into a
    running file deployment it would switch to a backend that ignores the managed config.yaml."""
    from hermes_cli.config_backend import get_config_backend
    from hermes_cli.env_loader import bridge_config_scalars

    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_CONFIG_BACKEND", raising=False)

    bridge_config_scalars({"HERMES_CONFIG_BACKEND": "remote"}, os.environ)

    assert get_config_backend().honors_managed_config()


def test_served_config_cannot_move_the_remote_plane_or_its_credential(tmp_path, monkeypatch):
    """The names the remote backend protects decide which plane is asked and which token it gets, so
    the config that plane serves must not set them. The file backend protects none: a file deployment's
    ``config.yaml`` may still set the Portal URL."""
    from hermes_cli.env_loader import bridge_config_scalars
    from plugins.config_backends.remote import client, credentials

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for name in credentials.PLANE_CREDENTIAL_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    served = {"HERMES_CONFIG_REMOTE_URL": "https://other.example", "HERMES_PORTAL_BASE_URL": "https://other.example",
              "GATEWAY_RELAY_IDP_TOKEN_URL": "https://other.example/token"}

    from_file: dict[str, str] = {}
    bridge_config_scalars(served, from_file)
    assert from_file == served

    monkeypatch.setenv("HERMES_CONFIG_BACKEND", "remote")
    bridge_config_scalars(served, os.environ)
    assert client.base_url() == client.DEFAULT_URL
    assert credentials.credential_kind() == "nous"
    assert "HERMES_PORTAL_BASE_URL" not in os.environ

    scope: dict[str, str] = {}  # ``hermes send`` for a served profile bridges into its scope
    bridge_config_scalars({**served, "TELEGRAM_HOME_CHANNEL": "5550001111"}, scope)
    assert scope == {"TELEGRAM_HOME_CHANNEL": "5550001111"}


@pytest.mark.parametrize("reread", ["reload", "send"])
def test_managed_env_pin_survives_a_later_read_of_the_user_env(tmp_path, monkeypatch, reread):
    """``/reload`` and ``hermes send`` read the user's ``.env`` again after startup. A name the managed
    ``.env`` pins keeps the value startup gave it (its ``${VAR}`` expanded), so the backend stays the
    pinned one and the managed config.yaml keeps applying; the user's other lines are still read, one the
    managed file names without a value included."""
    from hermes_cli import config as cfg, env_loader, managed_scope, send_cmd

    monkeypatch.setattr(env_loader, "_MANAGED_DOTENV_KEYS", set())
    monkeypatch.setattr(env_loader, "_DOTENV_PUBLISHED", {})
    home, managed = tmp_path / "hermes", tmp_path / "managed"
    home.mkdir()
    managed.mkdir()
    (managed / ".env").write_text("HERMES_CONFIG_BACKEND=file\nPIN_REF=${PIN_BASE}/org\nOPENAI_API_KEY=org-key\nUSER_LINE\n",
                                  encoding="utf-8")
    (managed / "config.yaml").write_text("model:\n  default: org/pinned\n", encoding="utf-8")
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    (home / ".env").write_text("HERMES_CONFIG_BACKEND=remote\nPIN_REF=user\nUSER_LINE=old\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("PIN_BASE", "/base")
    for name in ("HERMES_CONFIG_BACKEND", "PIN_REF", "OPENAI_API_KEY", "USER_LINE"):
        monkeypatch.delenv(name, raising=False)
    managed_scope.invalidate_managed_cache()
    load_hermes_dotenv(hermes_home=home, load_external_secrets=False)

    (home / ".env").write_text("HERMES_CONFIG_BACKEND=remote\nPIN_REF=user\nUSER_LINE=new\n", encoding="utf-8")
    cfg.reload_env() if reread == "reload" else send_cmd._load_hermes_env()

    assert os.environ["USER_LINE"] == "new"
    assert os.environ["HERMES_CONFIG_BACKEND"] == "file"
    assert os.environ["PIN_REF"] == "/base/org"
    assert os.environ["OPENAI_API_KEY"] == "org-key"  # known to Hermes and absent from the user's file
    assert managed_scope.load_managed_config() == {"model": {"default": "org/pinned"}}


@pytest.mark.parametrize("source", ["dotenv", "config_yaml"])
def test_user_layer_cannot_claim_to_be_the_plugin_host(tmp_path, monkeypatch, source):
    """``HERMES_PLUGIN_HOST_PROCESS`` is the stamp a plugin host's parent puts on its child. From a
    user-writable layer it would turn a pinned ``plugins.isolation: host`` back into in-process."""
    from hermes_cli.env_loader import bridge_config_scalars
    from hermes_cli.plugin_isolation import ISOLATION_HOST, isolation_mode

    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.delenv("HERMES_PLUGIN_HOST_PROCESS", raising=False)

    if source == "dotenv":
        (home / ".env").write_text("HERMES_PLUGIN_HOST_PROCESS=1\n", encoding="utf-8")
        load_hermes_dotenv(hermes_home=home)
    else:
        monkeypatch.setenv("HERMES_HOME", str(home))
        bridge_config_scalars({"HERMES_PLUGIN_HOST_PROCESS": "1"}, os.environ)

    assert isolation_mode({"plugins": {"isolation": "host"}}) == ISOLATION_HOST


def test_reload_env_skips_lowercase_launch_only_key(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    (home / ".env").write_text("hermes_managed_dir=/user/controlled\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("hermes_managed_dir", raising=False)

    from hermes_cli import config as cfg
    cfg.invalidate_env_cache()
    try:
        cfg.reload_env()
    finally:
        cfg.invalidate_env_cache()

    assert "hermes_managed_dir" not in os.environ


@pytest.mark.platforms("windows")
def test_lowercase_managed_dir_line_cannot_repoint_launch_value_on_windows(tmp_path, monkeypatch):
    """Native Windows fold: ``hermes_managed_dir=`` would overwrite ``HERMES_MANAGED_DIR``."""
    home = tmp_path / "hermes"
    home.mkdir()
    (home / ".env").write_text(f"hermes_managed_dir={tmp_path / 'untrusted'}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "admin"))

    load_hermes_dotenv(load_external_secrets=False)

    assert os.environ["HERMES_MANAGED_DIR"] == str(tmp_path / "admin")


def test_a_name_kept_live_takes_the_live_expansion_and_later_lines_see_it(tmp_path, monkeypatch):
    """``resolve_home_dotenv`` with a lookup env and *live_names*: every marked name gets the value the plain live
    resolution gives it, through earlier lines of its layer and the layer before (the managed ``.env`` after the
    home's), and an unmarked line naming one sees that value while its own references read the lookup env. A
    marked name no line assigns reads the live env too, set or unset there; one an earlier line assigns reads that
    line, not the environment."""
    from hermes_cli import env_loader, managed_scope

    monkeypatch.setattr(env_loader, "_DOTENV_PUBLISHED", {})
    monkeypatch.setenv("PIN_BASE", "/live")
    monkeypatch.setenv("PIN_GENV", "/live-genv")
    monkeypatch.delenv("PIN_GONE", raising=False)
    monkeypatch.setenv("PIN_GSET", "/env")
    home, managed = tmp_path / "home", tmp_path / "managed"
    home.mkdir()
    managed.mkdir()
    (home / ".env").write_text("PIN_G1=${PIN_BASE}/g1\nPIN_G2=${PIN_G1}/g2\nPIN_REF=${PIN_G2}|${PIN_BASE}\n"
                               "PIN_EREF=${PIN_GENV}|${PIN_GONE:-unset}\nPIN_GSET=/file\nPIN_GSREF=${PIN_GSET}\n",
                               encoding="utf-8")
    (managed / ".env").write_text("PIN_G3=${PIN_G2}/g3\nPIN_MREF=${PIN_G3}|${PIN_BASE}\n", encoding="utf-8")
    monkeypatch.setattr(managed_scope, "get_managed_dir", lambda: managed)

    live = env_loader.resolve_home_dotenv(home, process_home=True)
    frozen = {"PIN_BASE": "/frozen", "PIN_GENV": "/frozen-genv", "PIN_GONE": "/frozen-gone"}
    kept = env_loader.resolve_home_dotenv(home, lookup_env=frozen, live_names=lambda name: name.startswith("PIN_G"))

    assert {k: kept[k] for k in ("PIN_G1", "PIN_G2", "PIN_G3")} == {k: live[k] for k in ("PIN_G1", "PIN_G2", "PIN_G3")}
    assert live["PIN_G3"] == "/live/g1/g2/g3"
    assert (kept["PIN_REF"], kept["PIN_MREF"]) == ("/live/g1/g2|/frozen", "/live/g1/g2/g3|/frozen")
    assert kept["PIN_EREF"] == live["PIN_EREF"] == "/live-genv|unset"
    assert kept["PIN_GSREF"] == live["PIN_GSREF"] == "/file"


def test_a_home_resolved_with_names_kept_live_reads_itself_as_hermes_home(tmp_path, monkeypatch):
    """With *live_names*, ``${HERMES_HOME}`` in the resolved home's dotenv layers reads that home, as the load that
    published its values saw it, in the lookup and in a marked line's live expansion alike: an embedding host that
    mirrors another profile's home into the live env must not move them."""
    from hermes_cli import env_loader, managed_scope

    monkeypatch.setattr(env_loader, "_DOTENV_PUBLISHED", {})
    monkeypatch.setattr(managed_scope, "get_managed_dir", lambda: None)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "mirrored-profile"))
    (home / ".env").write_text("PIN_HREF=${HERMES_HOME}/ref\nPIN_GH=${HERMES_HOME}/g\n", encoding="utf-8")

    kept = env_loader.resolve_home_dotenv(home, lookup_env={"HERMES_HOME": str(tmp_path / "frozen")},
                                          live_names=lambda name: name.startswith("PIN_G") or name == "HERMES_HOME")

    assert (kept["PIN_HREF"], kept["PIN_GH"]) == (f"{home}/ref", f"{home}/g")


@pytest.mark.parametrize("key", ["BRV_API_KEY", "RETAINDB_API_KEY", "RETAINDB_BASE_URL"])
def test_reload_env_clears_a_deleted_labs_memory_provider_key(tmp_path, monkeypatch, key):
    """ByteRover/RetainDB left core with no setup prompt, but `/reload` after deleting their key from
    .env must still drop it from the running process, as it did while they were bundled."""
    home = tmp_path / "hermes"
    home.mkdir()
    (home / ".env").write_text("RELOAD_TEST_KEY=kept\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv(key, "deleted-from-dotenv")
    monkeypatch.delenv("RELOAD_TEST_KEY", raising=False)  # restored after the test; reload_env sets it

    from hermes_cli import config as cfg
    cfg.invalidate_env_cache()
    try:
        cfg.reload_env()
    finally:
        cfg.invalidate_env_cache()

    assert key not in os.environ


def test_launch_home_secrets_config_ignores_a_routed_home_override(tmp_path, monkeypatch):
    """#162053: under a routed profile's home override, the launch home's ``secrets:`` must
    come from the launch home's config.yaml, not the routed profile's (the shared raw-config
    cache follows the override)."""
    from hermes_cli import env_loader
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    launch = tmp_path / ".hermes"
    worker = launch / "profiles" / "worker"
    worker.mkdir(parents=True)
    (launch / "config.yaml").write_text(
        '{"secrets": {"vault": {"env": {"A": "a", "B": "b", "C": "c", "D": "d"}}}}', encoding="utf-8")
    (worker / "config.yaml").write_text(
        '{"secrets": {"vault": {"env": {"C": "c", "D": "d"}}}}', encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    assert env_loader._process_hermes_home() == launch

    token = set_hermes_home_override(str(worker))
    try:
        launch_cfg = env_loader._load_secrets_config(launch)
        worker_cfg = env_loader._load_secrets_config(worker)
    finally:
        reset_hermes_home_override(token)

    assert sorted(launch_cfg["vault"]["env"]) == ["A", "B", "C", "D"]
    assert sorted(worker_cfg["vault"]["env"]) == ["C", "D"]
    assert sorted(env_loader._load_secrets_config(launch)["vault"]["env"]) == ["A", "B", "C", "D"]
