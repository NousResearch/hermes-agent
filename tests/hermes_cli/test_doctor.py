"""Tests for hermes_cli.doctor."""

import importlib.util
import os
import subprocess
import sys
import types
import io
import contextlib
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import doctor
import hermes_constants
from hermes_cli import config as config_mod
import hermes_cli.gateway as gateway_cli
from hermes_cli import doctor as doctor_mod
from hermes_cli.doctor_report import Finding
import shutil
from hermes_cli import doctor_tools
from hermes_cli import doctor_state
from hermes_cli import doctor_platform
from hermes_cli import doctor_config


@pytest.fixture(autouse=True)
def _no_browser_downloads(monkeypatch):
    """Unrelated doctor --fix tests must not start an installer worker.

    Browser acquisition/readback is exercised with real temporary PM facts in
    test_browser_pm; tests here may replace this boundary deliberately.
    """
    def refuse(*args, **kwargs):
        raise RuntimeError("PM downloads disabled in doctor unit tests")

    monkeypatch.setattr("pm.client._request", refuse)


def _tls_out_normalized(out: str) -> str:
    """Doctor print matcher for TLS rows: key on words, not spacing."""
    return " ".join(out.lower().split())


def test_check_certificates_exercises_real_tls_policy(monkeypatch, capsys):
    """install_truststore True: the check exercises the actual policy
    (agent.ssl_verify platform trust store), reports TLS as configured, and
    never presents context construction as certificate verification."""
    monkeypatch.setattr("agent.ssl_verify.install_truststore", lambda: True)

    doctor_platform.check_certificates()

    out = _tls_out_normalized(capsys.readouterr().out)
    assert "✓" in out
    assert "tls" in out
    assert "skipped" not in out
    assert "verification active" not in out  # configuration, not proof of validation
    assert "platform trust" in out or "configured" in out


def test_check_certificates_fallback_names_openssl_without_platform_trust_claim(monkeypatch, capsys):
    """install_truststore False + a constructible context is an OpenSSL fallback:
    the output names the actual fallback, stays available, and no ✓ row claims
    the platform trust store is active."""
    monkeypatch.setattr("agent.ssl_verify.install_truststore", lambda: False)

    doctor_platform.check_certificates()

    raw = capsys.readouterr().out
    out = _tls_out_normalized(raw)
    assert "⚠" in raw
    assert "trust store" in out
    assert "openssl" in out  # names the actual fallback
    assert "verification active" not in out  # construction proves nothing verified
    assert "available" in out  # status is context available, not verification proven
    assert not any(
        line.startswith("✓") and "platform trust" in line
        for line in raw.splitlines()
    )


class TestDoctorPlatformHints:
    def test_sqlite_upgrade_hint_recreates_docker_containers(self, monkeypatch):
        monkeypatch.setattr(config_mod, "detect_install_method", lambda _root: "docker")

        hint = doctor_platform._sqlite_upgrade_hint()

        assert "docker pull nousresearch/hermes-agent:latest" in hint
        assert "hermes update" not in hint


    def test_sqlite_upgrade_hint_apt_stamp_names_termux_external_update(self):
        # The "apt" install method is Termux APT by contract (config.py
        # _UPDATE_COMMAND_BY_METHOD). Deployment kinds are first-class: doctor
        # reports the correct external update command instead of routing an
        # out-of-place method through the in-place `hermes update` path.
        hint = doctor_platform._sqlite_upgrade_hint("apt")

        assert "run `pkg upgrade hermes-agent`" in hint
        assert "hermes update" not in hint

    def test_sqlite_upgrade_hint_preserves_nix_guidance_as_prose(self):
        from hermes_cli.config import recommended_update_command_for_method

        guidance = recommended_update_command_for_method("nix")
        hint = doctor_platform._sqlite_upgrade_hint("nix")

        assert guidance in hint
        assert f"run `{guidance}`" not in hint
        assert "hermes update" not in hint


class TestDoctorToolAvailabilitySummary:
    def test_missing_api_key_summary_ignores_disabled_toolsets(self, monkeypatch):
        unavailable = [
            {"name": "rl", "missing_vars": ["TINKER_API_KEY"]},
            {"name": "web", "missing_vars": ["EXA_API_KEY"]},
        ]
        monkeypatch.setattr(doctor_tools, "_enabled_cli_toolsets_for_doctor", lambda: {"web"})

        filtered = doctor_tools._missing_api_key_toolsets_for_summary(unavailable)

        assert [item["name"] for item in filtered] == ["web"]

    def test_image_gen_without_provider_reports_setup_hint_not_system_dependency(self, monkeypatch):
        """image_gen declares no single env var (FAL / managed Nous / plugin providers); an
        unconfigured backend is a setup problem and must say so, and it counts toward the
        'run hermes setup' summary like any missing key (#9516)."""
        unavailable = [{"name": "image_gen", "env_vars": [], "tools": ["image_generate"]},
                       {"name": "homeassistant", "env_vars": [], "tools": []}]
        monkeypatch.setattr(doctor_tools, "_enabled_cli_toolsets_for_doctor", lambda: {"image_gen"})
        monkeypatch.setattr(doctor_tools, "_apply_doctor_tool_availability_overrides", lambda a, u: (a, u))
        monkeypatch.setattr(doctor_tools, "_doctor_web_capability_rows", list)
        fake_model_tools = types.SimpleNamespace(
            check_tool_availability=lambda: ([], unavailable),
        )
        monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            f = doctor_tools._check_tool_availability(False)
        out = buf.getvalue()

        image_line = next(line for line in out.splitlines() if "image_gen" in line)
        assert "hermes tools" in image_line and "system dependency" not in image_line and "unavailable" in image_line
        assert "system dependency not met" in next(line for line in out.splitlines() if "homeassistant" in line)
        assert any("hermes setup" in issue for issue in f.issues)

    def test_web_capability_rows_warn_when_selected_provider_not_ready(self, monkeypatch):
        """#78412: selected firecrawl with is_available=False must warn."""
        class _Unavailable:
            name = "firecrawl"

            def is_available(self):
                return False

        unavailable = _Unavailable()
        monkeypatch.setattr(
            "agent.web_search_registry.get_active_search_provider",
            lambda: unavailable,
        )
        monkeypatch.setattr(
            "agent.web_search_registry.get_active_extract_provider",
            lambda: unavailable,
        )

        rows = doctor_tools._doctor_web_capability_rows()
        assert rows
        assert all(status == "warn" for status, _, _ in rows)

    def test_web_capability_rows_ok_when_provider_ready(self, monkeypatch):
        class _Ready:
            name = "ddgs"

            def is_available(self):
                return True

        ready = _Ready()
        monkeypatch.setattr(
            "agent.web_search_registry.get_active_search_provider",
            lambda: ready,
        )
        monkeypatch.setattr(
            "agent.web_search_registry.get_active_extract_provider",
            lambda: ready,
        )

        rows = doctor_tools._doctor_web_capability_rows()
        assert rows and all(status == "ok" for status, _, _ in rows)


class TestDoctorEnvFileEncoding:
    """Regression for #18637 (bug 3): `hermes doctor` crashed on Windows
    Chinese locale (GBK) because `.env` was read with Path.read_text(encoding="utf-8") which
    defaults to the system locale encoding, not UTF-8."""

    def test_doctor_reads_env_as_utf8_even_when_locale_is_not_utf8(
        self, monkeypatch, tmp_path
    ):
        import pathlib

        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        # Write a UTF-8 .env containing an em dash (U+2014 = e2 80 94). The
        # 0x94 byte is exactly the one the issue reporter hit: it's invalid
        # as a GBK trailing byte in this position, so locale-default reads
        # raise UnicodeDecodeError on Chinese Windows.
        env_path = hermes_home / ".env"
        env_path.write_text(
            "OPENAI_API_KEY=sk-test  # em-dash here — should not crash\n",
            encoding="utf-8",
        )

        monkeypatch.setattr(doctor_mod, "HERMES_HOME", hermes_home)

        orig_read_text = pathlib.Path.read_text

        def gbk_like_read_text(self, encoding=None, errors=None, **kwargs):
            # Simulate a GBK locale: refuse to decode this specific UTF-8
            # .env unless the caller pins a UTF-8 codec. utf-8-sig is the
            # sanctioned read encoding (Windows tools BOM-prefix files it
            # touches); it decodes BOM-less UTF-8 identically.
            if self == env_path and encoding not in ("utf-8", "utf-8-sig"):
                raise UnicodeDecodeError(
                    "gbk", b"\x94", 0, 1, "illegal multibyte sequence"
                )
            return orig_read_text(self, encoding=encoding, errors=errors, **kwargs)

        monkeypatch.setattr(pathlib.Path, "read_text", gbk_like_read_text)

        # Short-circuit the expensive tool-availability probe — we only
        # need doctor to reach the .env read without crashing.
        fake_model_tools = types.SimpleNamespace(
            check_tool_availability=lambda *a, **kw: (_ for _ in ()).throw(SystemExit(0)),
        )
        monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

        # Run doctor. If the .env read still uses locale encoding, this
        # raises UnicodeDecodeError and the test fails.
        with pytest.raises(SystemExit):
            doctor_mod.run_doctor(Namespace(fix=False))


    def test_doctor_reads_invalid_utf8_env_via_latin1_fallback(
        self, monkeypatch, tmp_path
    ):
        """cp1252/latin-1 .env with ASCII provider hints must not abort doctor."""
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        env_path = hermes_home / ".env"
        # 0xff is invalid UTF-8; latin-1 decodes it. Keep an ASCII provider key
        # so the scan still reports a configured endpoint/key.
        env_path.write_bytes(b"OPENAI_API_KEY=sk-test\xff\n")

        monkeypatch.setattr(doctor_mod, "HERMES_HOME", hermes_home)

        fake_model_tools = types.SimpleNamespace(
            check_tool_availability=lambda *a, **kw: (_ for _ in ()).throw(SystemExit(0)),
        )
        monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

        with pytest.raises(SystemExit):
            doctor_mod.run_doctor(Namespace(fix=False))


class TestDoctorToolAvailabilityOverrides:


    def test_marks_kanban_available_only_when_missing_worker_env_gate(self, monkeypatch):
        monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)

        available, unavailable = doctor_tools._apply_doctor_tool_availability_overrides(
            [],
            [{"name": "kanban", "env_vars": [], "tools": ["kanban_show"]}],
        )

        assert available == ["kanban"]
        assert unavailable == []

    def test_leaves_kanban_unavailable_when_worker_env_is_set(self, monkeypatch):
        monkeypatch.setenv("HERMES_KANBAN_TASK", "probe")
        kanban_entry = {"name": "kanban", "env_vars": [], "tools": ["kanban_show"]}

        available, unavailable = doctor_tools._apply_doctor_tool_availability_overrides(
            [],
            [kanban_entry],
        )

        assert available == []
        assert unavailable == [kanban_entry]




def test_doctor_reports_vercel_backend_diagnostics(monkeypatch, tmp_path):
    monkeypatch.setenv("TERMINAL_ENV", "vercel_sandbox")
    monkeypatch.setenv("TERMINAL_VERCEL_RUNTIME", "python3.13")
    monkeypatch.setenv("TERMINAL_CONTAINER_DISK", "2048")
    monkeypatch.setenv("VERCEL_TOKEN", "super-secret-value")
    monkeypatch.delenv("VERCEL_PROJECT_ID", raising=False)
    monkeypatch.setenv("VERCEL_TEAM_ID", "team")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "vercel" else None)

    fake_model_tools = types.SimpleNamespace(
        check_tool_availability=lambda *a, **kw: ([], []),
    )
    monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_mod.run_doctor(Namespace(fix=False))

    out = buf.getvalue()
    assert "VERCEL_PROJECT_ID" in out  # names the missing auth var
    assert "super-secret-value" not in out  # never echoes the token value


_VERCEL_TRIPLE = {"VERCEL_TOKEN": "token-secret-value", "VERCEL_PROJECT_ID": "prj_x", "VERCEL_TEAM_ID": "team_x"}
_VERCEL_TRIPLE_DOTENV = "".join(f"{k}={v}\n" for k, v in _VERCEL_TRIPLE.items())
_MUX = "gateway:\n  multiplex_profiles: true\n"


@pytest.mark.parametrize(("default_cfg", "profile_cfg", "dotenv", "env", "expect", "absent"), [
    # Single-profile: the SDK's own resolution, so OIDC is fine.
    ("{}\n", None, "", {"VERCEL_OIDC_TOKEN": "oidc-secret-value"}, ["OIDC token via VERCEL_OIDC_TOKEN"],
     ["Vercel auth refused"]),
    # The multiplexer routes every profile's sandboxes and never uses OIDC for them.
    (_MUX, None, "", {"VERCEL_OIDC_TOKEN": "oidc-secret-value"},
     ["Vercel auth refused by the multi-profile gateway", "VERCEL_PROJECT_ID"], ["oidc-secret-value"]),
    # OIDC beside the profile's own triple: the gateway uses the triple.
    (_MUX, "{}\n", _VERCEL_TRIPLE_DOTENV, {"VERCEL_OIDC_TOKEN": "oidc-secret-value", **_VERCEL_TRIPLE},
     ["the multi-profile gateway uses"], ["Vercel auth refused", "token-secret-value"]),
    # A shell-only triple never reaches a named profile's routed scope.
    (_MUX, "{}\n", "", {"VERCEL_OIDC_TOKEN": "oidc-secret-value", **_VERCEL_TRIPLE},
     ["Vercel auth refused by the multi-profile gateway", "missing VERCEL_TOKEN, VERCEL_PROJECT_ID"], []),
    # The default profile's gateway scope includes that gateway's own launch env, so an exported triple counts.
    (_MUX, None, "", {"VERCEL_OIDC_TOKEN": "oidc-secret-value", **_VERCEL_TRIPLE},
     ["the multi-profile gateway uses"], ["Vercel auth refused", "token-secret-value"]),
    # A quoted-blank token is stripped by the routed create, which refuses it (access-token branch too).
    (_MUX, "{}\n", 'VERCEL_TOKEN="  "\nVERCEL_PROJECT_ID=prj_x\nVERCEL_TEAM_ID=team_x\n',
     {**_VERCEL_TRIPLE, "VERCEL_TOKEN": "  "}, ["Vercel auth refused by the multi-profile gateway (",
                                               "missing VERCEL_TOKEN in"], []),
    # A standalone profile is not served by the multiplexer; its own gateway uses OIDC.
    (_MUX, "gateway:\n  standalone: true\n", "", {"VERCEL_OIDC_TOKEN": "oidc-secret-value"},
     ["OIDC token via VERCEL_OIDC_TOKEN"], ["Vercel auth refused"]),
    # An unparseable default config.yaml is reported, not a traceback.
    ("gateway: [multiplex_profiles: true\n", "{}\n", "", {"VERCEL_OIDC_TOKEN": "oidc-secret-value"},
     ["Vercel auth under the multi-profile gateway unknown", "ParserError"], []),
], ids=["single", "mux-oidc-only", "mux-oidc+triple", "mux-shell-triple", "mux-default-launch-env",
        "mux-blank-token", "standalone",
        "bad-default-config"])
def test_doctor_flags_an_oidc_only_profile_the_multi_profile_gateway_refuses(
        monkeypatch, default_cfg, profile_cfg, dotenv, env, expect, absent):
    """Doctor's Vercel verdict is the backend's own routed-credential verdict for this profile: the
    multiplexing gateway reads the profile's own secret scope (stripped) and never OIDC, a standalone
    profile keeps its own single-profile resolution, and a broken default config is reported.
    ``profile_cfg`` None runs as the default profile, else as named profile ``work``; ``env`` is the
    process env doctor sees (shell exports plus the profile's loaded ``.env``)."""
    out = _vercel_doctor_output(monkeypatch, default_cfg, profile_cfg, dotenv, env)
    for text in expect:
        assert text in out
    for text in absent:
        assert text not in out


@pytest.mark.parametrize("leave_out", ["parked", "run-elsewhere"])
def test_doctor_keeps_the_session_verdict_for_a_profile_the_multi_profile_gateway_leaves_out(monkeypatch, leave_out):
    """A parked profile, or one a plugin runs elsewhere, is not served by the multiplexer
    (``profiles_to_serve``), so its OIDC session verdict stands instead of a gateway refusal."""
    def mark(root, home):
        from hermes_cli.profiles import parked_marker_path
        from hermes_cli.profiles_run_elsewhere import mark_profile_run_elsewhere
        if leave_out == "parked":
            parked_marker_path(home).write_text("", encoding="utf-8")
        else:
            mark_profile_run_elsewhere("work", "elsewhere-plugin", root=root)

    out = _vercel_doctor_output(monkeypatch, _MUX, "{}\n", "", {"VERCEL_OIDC_TOKEN": "oidc-secret-value"}, mark=mark)
    assert "OIDC token via VERCEL_OIDC_TOKEN" in out
    assert "Vercel auth refused" not in out


@pytest.mark.parametrize("recorded, refused", [(["default", "other"], False), (["default", "work"], True)])
def test_doctor_follows_the_live_gateways_served_record(monkeypatch, recorded, refused):
    """When the default gateway is live, its recorded served set decides, not the roster it could serve: an
    eligible profile the gateway failed to serve (another gateway owns it, its store won't open) is not refused."""
    monkeypatch.setattr("hermes_cli.gateway_multiplex_served.recorded_served_profiles", lambda *a, **kw: recorded)
    monkeypatch.setattr("hermes_cli.vercel_auth.recorded_served_profiles", lambda *a, **kw: recorded)
    out = _vercel_doctor_output(monkeypatch, _MUX, "{}\n", "", {"VERCEL_OIDC_TOKEN": "oidc-secret-value"})
    assert ("Vercel auth refused by the multi-profile gateway" in out) is refused
    assert ("OIDC token via VERCEL_OIDC_TOKEN" in out) is not refused


def test_doctor_does_not_count_a_home_outside_the_profile_tree_as_the_default_profile(monkeypatch):
    """``profile_name_for_home`` is None for a home that is neither the default root nor a named profile of it;
    a live record naming ``default`` must not make that home look served."""
    monkeypatch.setattr("hermes_cli.vercel_auth.recorded_served_profiles", lambda *a, **kw: ["default"])
    monkeypatch.setattr("hermes_cli.vercel_auth.profile_name_for_home", lambda home: None)
    out = _vercel_doctor_output(monkeypatch, _MUX, "{}\n", "", {"VERCEL_OIDC_TOKEN": "oidc-secret-value"})
    assert "OIDC token via VERCEL_OIDC_TOKEN" in out
    assert "Vercel auth refused" not in out


@pytest.mark.platforms("any")  # skips itself on case-sensitive filesystems; the macOS/Windows lanes run it
def test_doctor_reads_the_default_home_under_any_spelling_the_same_way(monkeypatch):
    """A context-bound path to the default home that differs only by case (case-insensitive volume) is the
    default profile in all three places the verdict compares homes: the live record, the roster fallback and
    the credential resolver, which must be handed the default root, not the variant."""
    import hermes_cli.vercel_auth as va
    root = hermes_constants.get_default_hermes_root()
    root.mkdir(parents=True, exist_ok=True)
    variant = root.parent / root.name.swapcase()
    if variant == root or not variant.exists():
        pytest.skip("case-sensitive filesystem: a case variant is a different directory")
    seen = []
    monkeypatch.setattr(va, "get_hermes_home", lambda: variant)
    monkeypatch.setattr(va, "multiplexed_gateway_credentials", lambda home: seen.append(home) or {})
    monkeypatch.setattr(va, "default_gateway_multiplexes", lambda *a, **kw: True)
    monkeypatch.setattr(va, "profiles_to_serve", lambda multiplex: [("default", root)])
    for recorded in (["default"], None):
        monkeypatch.setattr(va, "recorded_served_profiles", lambda *a, _r=recorded, **kw: _r)
        seen.clear()
        assert va._gateway_missing_token_vars() == ()
        assert seen == [root]


def _vercel_doctor_output(monkeypatch, default_cfg, profile_cfg, dotenv, env, mark=None):
    """``hermes doctor`` output with the Vercel backend selected; ``mark(root, home)`` runs after the
    profile is written."""
    monkeypatch.setenv("TERMINAL_ENV", "vercel_sandbox")
    for name in ("VERCEL_OIDC_TOKEN", *_VERCEL_TRIPLE, "GATEWAY_MULTIPLEX_PROFILES"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "vercel" else None)
    monkeypatch.setitem(sys.modules, "tools.schemas", types.SimpleNamespace(check_tool_availability=lambda *a, **kw: ([], [])))
    root = hermes_constants.get_default_hermes_root()
    (root / "config.yaml").write_text(default_cfg, encoding="utf-8")
    home = root
    if profile_cfg is not None:
        home = root / "profiles" / "work"
        home.mkdir(parents=True)
        (home / "config.yaml").write_text(profile_cfg, encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(home))
    (home / ".env").write_text(dotenv, encoding="utf-8")
    if mark is not None:
        mark(root, home)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_mod.run_doctor(Namespace(fix=False))
    return buf.getvalue()


# ── Memory provider section (doctor should only check the *active* provider) ──


class TestDoctorMemoryProviderSection:
    """The ◆ Memory Provider section should respect memory.provider config."""

    def _make_hermes_home(self, tmp_path, provider="", memory_config=None):
        """Create a minimal HERMES_HOME with config.yaml."""
        home = tmp_path / ".hermes"
        home.mkdir(parents=True, exist_ok=True)
        import hermes_yaml as yaml
        config = dict(memory_config or {})
        if provider:
            config["provider"] = provider
        config = {"memory": config}
        (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        return home

    def _run_doctor_and_capture(
        self,
        monkeypatch,
        tmp_path,
        provider="",
        *,
        memory_config=None,
        stale_builtin_files=False,
    ):
        """Run doctor and capture stdout."""
        home = self._make_hermes_home(tmp_path, provider, memory_config)
        if stale_builtin_files:
            memories = home / "memories"
            memories.mkdir()
            (memories / "MEMORY.md").write_text("stale memory", encoding="utf-8")
            (memories / "USER.md").write_text("stale user", encoding="utf-8")
        monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
        monkeypatch.setattr(doctor_mod, "PROJECT_ROOT", tmp_path / "project")
        monkeypatch.setattr(doctor_mod, "_DHH", str(home))
        (tmp_path / "project").mkdir(exist_ok=True)

        # Stub tool availability (returns empty) so doctor runs past it
        fake_model_tools = types.SimpleNamespace(
            check_tool_availability=lambda *a, **kw: ([], []),
        )
        monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

        # Stub auth checks to avoid real API calls
        try:
            from hermes_cli import auth as _auth_mod
            monkeypatch.setattr(_auth_mod, "get_nous_auth_status_local", dict)
            monkeypatch.setattr(_auth_mod, "get_codex_auth_status", dict)
            monkeypatch.setattr(_auth_mod, "get_xai_oauth_auth_status", dict)
        except Exception:
            pass

        # Keep doctor from probing the AMBIENT gh CLI. A PATH lookup that
        # resolves (any dev box has gh) makes doctor shell out to
        # `gh auth status`, which both leaks the runner's real auth state
        # into the assertion surface and -- on Windows -- dies with WinError 5
        # when gh resolves to a Store/MSIX reparse-point shim. The gh-
        # specific doctor behaviors have their own dedicated tests below,
        # which mock gh explicitly.
        real_which = shutil.which
        monkeypatch.setattr(
            shutil,
            "which",
            lambda cmd: None if cmd == "gh" else real_which(cmd),
        )

        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            doctor_mod.run_doctor(Namespace(fix=False))
        return buf.getvalue()

    def test_no_provider_shows_builtin_ok(self, monkeypatch, tmp_path):
        out = self._run_doctor_and_capture(monkeypatch, tmp_path, provider="")
        assert "Memory Provider" in out
        assert "Built-in memory active" in out
        # Should NOT mention Honcho or Mem0 errors
        assert "Honcho API key" not in out
        assert "Mem0" not in out


    def test_catalog_provider_not_installed_names_install_command(self, monkeypatch, tmp_path):
        # mem0 left core for the plugin catalog: a home still configured for it gets the exact command.
        out = self._run_doctor_and_capture(monkeypatch, tmp_path, provider="mem0")
        section = out.split("Memory Provider", 1)[1][:600]
        assert "Built-in memory active" not in out
        assert "mem0 plugin not found" in section and "plugins install mem0" in section

    @pytest.mark.parametrize("memory_enabled", [False, True])
    def test_stale_builtin_files_reported_only_when_store_enabled(
        self, monkeypatch, tmp_path, memory_enabled
    ):
        # #100668: disabled built-in stores must not surface stale files as active.
        out = self._run_doctor_and_capture(
            monkeypatch,
            tmp_path,
            provider="mnemosyne",
            memory_config={
                "memory_enabled": memory_enabled,
                "user_profile_enabled": False,
            },
            stale_builtin_files=True,
        )

        assert ("MEMORY.md exists" in out) is memory_enabled
        assert "USER.md exists" not in out
        assert ("Built-in memory files disabled by config" in out) is not memory_enabled




def test_run_doctor_accepts_named_provider_from_providers_section(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)

    import hermes_yaml as yaml

    (home / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "model": {
                    "provider": "volcengine-plan",
                    "default": "doubao-seed-2.0-code",
                },
                "providers": {
                    "volcengine-plan": {
                        "name": "volcengine-plan",
                        "base_url": "https://ark.cn-beijing.volces.com/api/coding/v3",
                        "default_model": "doubao-seed-2.0-code",
                        "models": {"doubao-seed-2.0-code": {}},
                    }
                },
            }
        )
    , encoding="utf-8")

    monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
    monkeypatch.setattr(doctor_mod, "PROJECT_ROOT", tmp_path / "project")
    monkeypatch.setattr(doctor_mod, "_DHH", str(home))
    (tmp_path / "project").mkdir(exist_ok=True)

    fake_model_tools = types.SimpleNamespace(
        check_tool_availability=lambda *a, **kw: ([], []),
    )
    monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

    try:
        from hermes_cli import auth as _auth_mod
        monkeypatch.setattr(_auth_mod, "get_nous_auth_status_local", dict)
        monkeypatch.setattr(_auth_mod, "get_codex_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_xai_oauth_auth_status", dict)
    except Exception:
        pass

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_mod.run_doctor(Namespace(fix=False))

    out = buf.getvalue()
    assert "model.provider 'volcengine-plan' is not a recognised provider" not in out


def test_run_doctor_accepts_stable_key_when_provider_name_differs(
    monkeypatch, tmp_path
):
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "model:\n"
        "  provider: custom:local-127.0.0.1:11434\n"
        "  default: qwen3.5:9b\n"
        "providers:\n"
        "  local-127.0.0.1:11434:\n"
        "    name: Local Ollama\n"
        "    base_url: http://127.0.0.1:11434/v1\n"
        "    default_model: qwen3.5:9b\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
    monkeypatch.setattr(doctor_mod, "PROJECT_ROOT", tmp_path / "project")
    monkeypatch.setattr(doctor_mod, "_DHH", str(home))
    (tmp_path / "project").mkdir(exist_ok=True)

    fake_model_tools = types.SimpleNamespace(
        check_tool_availability=lambda *a, **kw: ([], []),
    )
    monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

    try:
        from hermes_cli import auth as _auth_mod
        monkeypatch.setattr(_auth_mod, "get_nous_auth_status_local", dict)
        monkeypatch.setattr(_auth_mod, "get_codex_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_xai_oauth_auth_status", dict)
    except Exception:
        pass

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_mod.run_doctor(Namespace(fix=False))

    out = buf.getvalue()
    assert (
        "model.provider 'custom:local-127.0.0.1:11434' is not a recognised provider"
        not in out
    )
    assert "model.provider 'custom:local-127.0.0.1:11434' is unknown" not in out


def test_run_doctor_accepts_bare_custom_provider(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "model:\n"
        "  provider: custom\n"
        "  default: local-model\n"
        "  base_url: http://localhost:8000/v1\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
    monkeypatch.setattr(doctor_mod, "PROJECT_ROOT", tmp_path / "project")
    monkeypatch.setattr(doctor_mod, "_DHH", str(home))
    (tmp_path / "project").mkdir(exist_ok=True)

    fake_model_tools = types.SimpleNamespace(
        check_tool_availability=lambda *a, **kw: ([], []),
    )
    monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

    try:
        from hermes_cli import auth as _auth_mod
        monkeypatch.setattr(_auth_mod, "get_nous_auth_status_local", dict)
        monkeypatch.setattr(_auth_mod, "get_codex_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_xai_oauth_auth_status", dict)
    except Exception:
        pass

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_mod.run_doctor(Namespace(fix=False))

    out = buf.getvalue()
    assert "model.provider 'custom' is not a recognised provider" not in out


def test_run_doctor_flags_missing_credentials_for_active_openrouter_provider(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "model:\n"
        "  provider: openrouter\n"
        "  default: openai/gpt-4.1-mini\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
    monkeypatch.setattr(doctor_mod, "PROJECT_ROOT", tmp_path / "project")
    monkeypatch.setattr(doctor_mod, "_DHH", str(home))
    (tmp_path / "project").mkdir(exist_ok=True)

    fake_model_tools = types.SimpleNamespace(
        check_tool_availability=lambda *a, **kw: ([], []),
    )
    monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    try:
        from hermes_cli import auth as _auth_mod

        monkeypatch.setattr(_auth_mod, "get_nous_auth_status_local", dict)
        monkeypatch.setattr(_auth_mod, "get_codex_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_minimax_oauth_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_gemini_oauth_auth_status", dict)
    except Exception:
        pass

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_mod.run_doctor(Namespace(fix=False))

    out = buf.getvalue()
    assert "model.provider 'openrouter' is set but no API key is configured" in out


@pytest.mark.parametrize(
    ("provider", "default_model"),
    [
        ("ai-gateway", "anthropic/claude-sonnet-4.6"),
        ("opencode-zen", "anthropic/claude-sonnet-4.6"),
        ("kilocode", "anthropic/claude-sonnet-4.6"),
        ("kimi-coding", "kimi-k2"),
        ("nvidia", "qwen/qwen3.5-122b-a10b"),
        ("moa", "anthropic/claude-sonnet-4.6"),
    ],
)
def test_run_doctor_accepts_hermes_provider_ids_that_catalog_aliases(
    monkeypatch, tmp_path, provider, default_model
):
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "model:\n"
        f"  provider: {provider}\n"
        f"  default: {default_model}\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
    monkeypatch.setattr(doctor_mod, "PROJECT_ROOT", tmp_path / "project")
    monkeypatch.setattr(doctor_mod, "_DHH", str(home))
    (tmp_path / "project").mkdir(exist_ok=True)

    fake_model_tools = types.SimpleNamespace(
        check_tool_availability=lambda *a, **kw: ([], []),
    )
    monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

    try:
        from hermes_cli import auth as _auth_mod
        monkeypatch.setattr(_auth_mod, "get_nous_auth_status_local", dict)
        monkeypatch.setattr(_auth_mod, "get_codex_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_xai_oauth_auth_status", dict)
    except Exception:
        pass

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_mod.run_doctor(Namespace(fix=False))

    out = buf.getvalue()
    assert f"model.provider '{provider}' is not a recognised provider" not in out
    assert f"model.provider '{provider}' is unknown" not in out
    if provider in {"ai-gateway", "opencode-zen", "kilocode", "nvidia"}:
        assert (
            f"model.default '{default_model}' uses a vendor/model slug but provider is '{provider}'"
            not in out
        )


def test_run_doctor_accepts_vendor_slugs_for_named_custom_provider(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "model:\n"
        "  provider: custom:hpc-ai\n"
        "  default: deepseek/deepseek-v4-flash\n"
        "custom_providers:\n"
        "  - name: hpc-ai\n"
        "    base_url: https://hpc-ai.example/v1\n"
        "    api_key: test-key\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
    monkeypatch.setattr(doctor_mod, "PROJECT_ROOT", tmp_path / "project")
    monkeypatch.setattr(doctor_mod, "_DHH", str(home))
    (tmp_path / "project").mkdir(exist_ok=True)

    fake_model_tools = types.SimpleNamespace(
        check_tool_availability=lambda *a, **kw: ([], []),
    )
    monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

    try:
        from hermes_cli import auth as _auth_mod
        monkeypatch.setattr(_auth_mod, "get_nous_auth_status_local", dict)
        monkeypatch.setattr(_auth_mod, "get_codex_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_xai_oauth_auth_status", dict)
    except Exception:
        pass

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_mod.run_doctor(Namespace(fix=False))

    out = buf.getvalue()
    assert "model.provider 'custom:hpc-ai' is not a recognised provider" not in out
    assert "model.provider 'custom:hpc-ai' is unknown" not in out
    assert (
        "model.default 'deepseek/deepseek-v4-flash' uses a vendor/model slug but provider is "
        "'custom:hpc-ai'"
        not in out
    )
    assert "Either set model.provider to 'openrouter', or drop the vendor prefix." not in out


@pytest.mark.parametrize(
    ("base_url", "expects_warning"),
    [
        ("http://localhost:20128/v1", False),
        ("https://api.openai.com/v1", True),
    ],
)
def test_run_doctor_vendor_slug_policy_for_openai_api_endpoint(
    monkeypatch, tmp_path, base_url, expects_warning
):
    """openai-api behind a custom router owns a vendor/model namespace (#69912); the real
    OpenAI endpoint keeps the warning."""
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "model:\n"
        "  provider: openai-api\n"
        "  default: nvidia/z-ai/glm-5.2\n"
        f"  base_url: {base_url}\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
    monkeypatch.setattr(doctor_mod, "PROJECT_ROOT", tmp_path / "project")
    monkeypatch.setattr(doctor_mod, "_DHH", str(home))
    (tmp_path / "project").mkdir(exist_ok=True)

    fake_model_tools = types.SimpleNamespace(
        check_tool_availability=lambda *a, **kw: ([], []),
    )
    monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

    try:
        from hermes_cli import auth as _auth_mod
        monkeypatch.setattr(_auth_mod, "get_nous_auth_status_local", dict)
        monkeypatch.setattr(_auth_mod, "get_codex_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_xai_oauth_auth_status", dict)
    except Exception:
        pass

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_mod.run_doctor(Namespace(fix=False))

    warning = (
        "model.default 'nvidia/z-ai/glm-5.2' uses a vendor/model slug "
        "but provider is 'openai-api'"
    )
    assert (warning in buf.getvalue()) is expects_warning




def test_run_doctor_accepts_kimi_coding_cn_provider(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / ".env").write_text("KIMI_CN_API_KEY=***\n", encoding="utf-8")
    (home / "config.yaml").write_text(
        "model:\n"
        "  provider: kimi-coding-cn\n"
        "  default: kimi-k2.6\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
    monkeypatch.setattr(doctor_mod, "PROJECT_ROOT", tmp_path / "project")
    monkeypatch.setattr(doctor_mod, "_DHH", str(home))
    (tmp_path / "project").mkdir(exist_ok=True)

    fake_model_tools = types.SimpleNamespace(
        check_tool_availability=lambda *a, **kw: ([], []),
    )
    monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

    try:
        from hermes_cli import auth as _auth_mod
        monkeypatch.setattr(_auth_mod, "get_nous_auth_status_local", dict)
        monkeypatch.setattr(_auth_mod, "get_codex_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_auth_status", lambda provider: {"logged_in": True})
        monkeypatch.setattr(_auth_mod, "get_xai_oauth_auth_status", dict)
    except Exception:
        pass

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_mod.run_doctor(Namespace(fix=False))

    out = buf.getvalue()
    assert "model.provider 'kimi-coding-cn' is not a recognised provider" not in out


def _doctor_env_for_browser(monkeypatch, tmp_path):
    """Shared fixture setup for the Node + Chromium rows of run_doctor."""
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("memory: {}\n", encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)

    monkeypatch.setenv("PREFIX", "/usr")
    monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
    monkeypatch.setattr(doctor_mod, "PROJECT_ROOT", project)
    monkeypatch.setattr(doctor_mod, "_DHH", str(home))
    monkeypatch.setattr(
        shutil,
        "which",
        lambda cmd: "/usr/bin/node" if cmd in {"node", "npm"} else None,
    )

    fake_model_tools = types.SimpleNamespace(
        check_tool_availability=lambda *a, **kw: ([], []),
    )
    monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

    try:
        from hermes_cli import auth as _auth_mod
        monkeypatch.setattr(_auth_mod, "get_nous_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_codex_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_xai_oauth_auth_status", dict)
    except Exception:
        pass


def test_run_doctor_reports_installed_chromium(monkeypatch, tmp_path):
    _doctor_env_for_browser(monkeypatch, tmp_path)

    monkeypatch.setattr("hermes_cli.browser_runtime.chromium_executable", lambda **_kw: "/pm/chromium/chrome")

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_mod.run_doctor(Namespace(fix=False))
    out = buf.getvalue()

    assert "Chromium" in out
    assert "/pm/chromium/chrome" in out
    assert "Chromium not installed" not in out


def test_doctor_fix_does_not_claim_success_without_published_binary(monkeypatch, tmp_path):
    from hermes_cli import doctor_tools
    _doctor_env_for_browser(monkeypatch, tmp_path)

    monkeypatch.setattr("hermes_cli.browser_runtime.chromium_executable", lambda **_kw: None)
    monkeypatch.setattr("hermes_cli.doctor_tools._is_termux", lambda: False)
    monkeypatch.setattr("pm.ensure", lambda *a, **kw: None)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_tools._check_chromium(True)
    out = buf.getvalue()

    assert "Chromium not installed" in out
    assert "hermes pm install chromium" in out


def test_doctor_fix_reports_pm_install_failure(monkeypatch, tmp_path):
    from hermes_cli import doctor_tools
    import pm
    _doctor_env_for_browser(monkeypatch, tmp_path)

    def refuse(*args, **kwargs):
        raise pm.InstallError("chromium", "offline")

    monkeypatch.setattr("hermes_cli.browser_runtime.chromium_executable", lambda **_kw: None)
    monkeypatch.setattr("hermes_cli.doctor_tools._is_termux", lambda: False)
    monkeypatch.setattr(pm, "ensure", refuse)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_tools._check_chromium(True)
    out = buf.getvalue()

    assert "Chromium install failed" in out
    assert "offline" in out


@pytest.mark.parametrize("browser_yaml,reason", [
    ("browser:\n  cdp_url: http://127.0.0.1:9222\n", "CDP override"),
    ("browser:\n  engine: lightpanda\n", "lightpanda"),
    ("browser:\n  cloud_provider: browserbase\n", "browserbase"),
])
def test_missing_chromium_is_info_when_config_needs_none(monkeypatch, tmp_path, browser_yaml, reason):
    """A CDP override, Lightpanda or a cloud provider runs no local Chromium: no warning row."""
    from hermes_cli import doctor_tools
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(browser_yaml, encoding="utf-8")
    monkeypatch.delenv("BROWSER_CDP_URL", raising=False)
    monkeypatch.setattr("hermes_cli.browser_runtime.chromium_executable", lambda **_kw: None)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_tools._check_chromium(False)
    out = buf.getvalue()

    assert "not needed" in out and reason in out
    assert "hermes pm install chromium" not in out


def test_run_doctor_kimi_cn_env_is_detected_and_probe_is_null_safe(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("memory: {}\n", encoding="utf-8")
    (home / ".env").write_text("KIMI_CN_API_KEY=sk-test\n", encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)

    monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
    monkeypatch.setattr(doctor_mod, "PROJECT_ROOT", project)
    monkeypatch.setattr(doctor_mod, "_DHH", str(home))
    monkeypatch.setenv("KIMI_CN_API_KEY", "sk-test")

    fake_model_tools = types.SimpleNamespace(
        check_tool_availability=lambda *a, **kw: ([], []),
    )
    monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

    try:
        from hermes_cli import auth as _auth_mod
        monkeypatch.setattr(_auth_mod, "get_nous_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_codex_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_xai_oauth_auth_status", dict)
    except Exception:
        pass

    calls = []

    def fake_get(url, headers=None, timeout=None):
        calls.append((url, headers, timeout))
        return types.SimpleNamespace(status_code=200)

    import httpx
    monkeypatch.setattr(httpx, "get", fake_get)

    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_mod.run_doctor(Namespace(fix=False))
    out = buf.getvalue()

    assert "API key or custom endpoint configured" in out
    assert "Kimi / Moonshot (China)" in out
    assert "str expected, not NoneType" not in out
    assert any(url == "https://api.moonshot.cn/v1/models" for url, _, _ in calls)


def test_run_doctor_dashscope_retries_china_endpoint_after_intl_unauthorized(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("memory: {}\n", encoding="utf-8")
    (home / ".env").write_text("DASHSCOPE_API_KEY=sk-test\n", encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)

    monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
    monkeypatch.setattr(doctor_mod, "PROJECT_ROOT", project)
    monkeypatch.setattr(doctor_mod, "_DHH", str(home))
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")
    monkeypatch.delenv("DASHSCOPE_BASE_URL", raising=False)

    fake_model_tools = types.SimpleNamespace(
        check_tool_availability=lambda *a, **kw: ([], []),
    )
    monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

    try:
        from hermes_cli import auth as _auth_mod
        monkeypatch.setattr(_auth_mod, "get_nous_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_codex_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_xai_oauth_auth_status", dict)
    except ImportError:
        pass

    calls = []

    def fake_get(url, headers=None, timeout=None):
        calls.append((url, headers, timeout))
        status = 200 if "dashscope.aliyuncs.com" in url else 401
        return types.SimpleNamespace(status_code=status)

    import httpx
    monkeypatch.setattr(httpx, "get", fake_get)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_mod.run_doctor(Namespace(fix=False))
    out = buf.getvalue()

    assert "Alibaba/DashScope" in out
    assert "invalid API key" not in out
    assert any(
        url == "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/models"
        for url, _, _ in calls
    )
    assert any(
        url == "https://dashscope.aliyuncs.com/compatible-mode/v1/models"
        for url, _, _ in calls
    )


@pytest.mark.parametrize("base_url", [None, "https://opencode.ai/zen/go/v1"])
def test_run_doctor_opencode_go_skips_invalid_models_probe(monkeypatch, tmp_path, base_url):
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("memory: {}\n", encoding="utf-8")
    (home / ".env").write_text("OPENCODE_GO_API_KEY=***\n", encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)

    monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
    monkeypatch.setattr(doctor_mod, "PROJECT_ROOT", project)
    monkeypatch.setattr(doctor_mod, "_DHH", str(home))
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-test")
    if base_url:
        monkeypatch.setenv("OPENCODE_GO_BASE_URL", base_url)
    else:
        monkeypatch.delenv("OPENCODE_GO_BASE_URL", raising=False)

    fake_model_tools = types.SimpleNamespace(
        check_tool_availability=lambda *a, **kw: ([], []),
    )
    monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

    try:
        from hermes_cli import auth as _auth_mod
        monkeypatch.setattr(_auth_mod, "get_nous_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_codex_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_xai_oauth_auth_status", dict)
    except ImportError:
        pass

    calls = []

    def fake_get(url, headers=None, timeout=None):
        calls.append((url, headers, timeout))
        return types.SimpleNamespace(status_code=200)

    import httpx
    monkeypatch.setattr(httpx, "get", fake_get)

    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_mod.run_doctor(Namespace(fix=False))
    out = buf.getvalue()

    assert any(
        "OpenCode Go" in line and "(key configured)" in line
        for line in out.splitlines()
    )
    assert not any(url == "https://opencode.ai/zen/go/v1/models" for url, _, _ in calls)
    assert not any("opencode" in url.lower() and "models" in url.lower() for url, _, _ in calls)


class TestGitHubTokenCheck:
    """Tests for GitHub token / gh auth detection in doctor."""






    def test_gh_authenticated_on_gh_without_authenticated_json_field(self, monkeypatch):
        """gh 2.98+ dropped the `authenticated` field from `gh auth status --json`,
        so that invocation exits 1 even for a logged-in user. A logged-in user on
        such a gh must still be reported as authenticated."""
        from hermes_cli import doctor_state

        def gh_2_98(cmd, **kwargs):
            assert cmd[:3] == ["gh", "auth", "status"], cmd
            if "--json" in cmd and "authenticated" in cmd:
                return types.SimpleNamespace(returncode=1, stdout=b"", stderr=b"unknown JSON field")
            return types.SimpleNamespace(returncode=0, stdout=b"", stderr=b"Logged in to github.com")

        monkeypatch.setattr(subprocess, "run", gh_2_98)
        assert doctor_state._gh_authenticated() is True


def _run_doctor_with_healthy_oauth_fallback(
    monkeypatch,
    tmp_path,
    *,
    env_key: str,
    bad_key: str,
    failing_host: str,
    minimax_oauth_status: dict,
    xai_oauth_status: dict | None = None,
) -> str:
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "model:\n"
        "  provider: nous\n"
        "  default: moonshotai/kimi-k2.6\n",
        encoding="utf-8",
    )
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)

    monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
    monkeypatch.setattr(doctor_mod, "PROJECT_ROOT", project)
    monkeypatch.setattr(doctor_mod, "_DHH", str(home))
    monkeypatch.setenv(env_key, bad_key)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    monkeypatch.delenv("MINIMAX_CN_API_KEY", raising=False)
    monkeypatch.setenv(env_key, bad_key)

    fake_model_tools = types.SimpleNamespace(
        check_tool_availability=lambda *a, **kw: ([], []),
    )
    monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

    from hermes_cli import auth as _auth_mod

    monkeypatch.setattr(_auth_mod, "get_nous_auth_status_local", lambda: {"logged_in": True})
    monkeypatch.setattr(_auth_mod, "get_codex_auth_status", dict)
    monkeypatch.setattr(_auth_mod, "get_minimax_oauth_auth_status", lambda: minimax_oauth_status)
    _xai_status = xai_oauth_status if xai_oauth_status is not None else {}
    monkeypatch.setattr(_auth_mod, "get_xai_oauth_auth_status", lambda: _xai_status)

    def fake_get(url, headers=None, timeout=None):
        status = 401 if failing_host in url else 200
        return types.SimpleNamespace(status_code=status)

    import httpx

    monkeypatch.setattr(httpx, "get", fake_get)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_mod.run_doctor(Namespace(fix=False))
    return buf.getvalue()


@pytest.mark.parametrize(
    ("env_key", "bad_key", "failing_host", "minimax_oauth_status", "xai_oauth_status", "unexpected_issue"),
    [
        (
            "MINIMAX_API_KEY",
            "bad-minimax-key",
            "minimax.io",
            {"logged_in": True, "region": "global"},
            None,
            "Check MINIMAX_API_KEY in .env",
        ),
        (
            "XAI_API_KEY",
            "bad-xai-key",
            "api.x.ai",
            {},
            {"logged_in": True, "auth_mode": "oauth_pkce"},
            "Check XAI_API_KEY in .env",
        ),
    ],
)
def test_run_doctor_ignores_invalid_direct_keys_when_oauth_fallback_is_healthy(
    monkeypatch,
    tmp_path,
    env_key,
    bad_key,
    failing_host,
    minimax_oauth_status,
    xai_oauth_status,
    unexpected_issue,
):
    out = _run_doctor_with_healthy_oauth_fallback(
        monkeypatch,
        tmp_path,
        env_key=env_key,
        bad_key=bad_key,
        failing_host=failing_host,
        minimax_oauth_status=minimax_oauth_status,
        xai_oauth_status=xai_oauth_status,
    )

    assert "invalid API key" in out
    assert unexpected_issue not in out






# ---------------------------------------------------------------------------
# ◆ Auth Providers — xAI OAuth display in run_doctor()
# ---------------------------------------------------------------------------


class TestDoctorXaiOAuthStatus:
    """The ◆ Auth Providers section must show xAI OAuth login state.

    xAI OAuth is checked in a *separate* try/except block so that an import
    failure (or runtime exception) cannot silence the Nous / Codex / Gemini /
    MiniMax rows that were already printed above it.
    """

    def _run(self, monkeypatch, tmp_path, *, xai_auth_fn) -> str:
        """Run doctor with a controlled xAI auth callable; return stdout."""
        home = tmp_path / ".hermes"
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("memory: {}\n", encoding="utf-8")
        project = tmp_path / "project"
        project.mkdir(exist_ok=True)

        monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
        monkeypatch.setattr(doctor_mod, "PROJECT_ROOT", project)
        monkeypatch.setattr(doctor_mod, "_DHH", str(home))

        fake_model_tools = types.SimpleNamespace(
            check_tool_availability=lambda *a, **kw: ([], []),
        )
        monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

        from hermes_cli import auth as _auth_mod
        monkeypatch.setattr(_auth_mod, "get_nous_auth_status_local", lambda: {"logged_in": False})
        monkeypatch.setattr(_auth_mod, "get_codex_auth_status", lambda: {"logged_in": False})
        monkeypatch.setattr(_auth_mod, "get_minimax_oauth_auth_status", lambda: {"logged_in": False})
        monkeypatch.setattr(_auth_mod, "get_xai_oauth_auth_status", xai_auth_fn)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            doctor_mod.run_doctor(Namespace(fix=False))
        return buf.getvalue()


    def test_logged_in_does_not_emit_not_logged_in_on_xai_line(self, monkeypatch, tmp_path):
        out = self._run(
            monkeypatch, tmp_path,
            xai_auth_fn=lambda: {"logged_in": True},
        )
        assert "xAI OAuth" in out
        # The xAI OAuth line itself must say "(logged in)", not "(not logged in)".
        xai_line = next(l for l in out.splitlines() if "xAI OAuth" in l)
        assert "(logged in)" in xai_line
        assert "(not logged in)" not in xai_line


    def test_import_failure_does_not_affect_other_providers(self, monkeypatch, tmp_path):
        """Nous / Codex / Gemini / MiniMax rows must survive an xAI import failure."""
        home = tmp_path / ".hermes"
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("memory: {}\n", encoding="utf-8")
        project = tmp_path / "project"
        project.mkdir(exist_ok=True)

        monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
        monkeypatch.setattr(doctor_mod, "PROJECT_ROOT", project)
        monkeypatch.setattr(doctor_mod, "_DHH", str(home))

        fake_model_tools = types.SimpleNamespace(
            check_tool_availability=lambda *a, **kw: ([], []),
        )
        monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

        from hermes_cli import auth as _auth_mod
        monkeypatch.setattr(_auth_mod, "get_nous_auth_status_local", lambda: {"logged_in": True})
        monkeypatch.setattr(_auth_mod, "get_codex_auth_status", lambda: {"logged_in": False})
        monkeypatch.setattr(_auth_mod, "get_minimax_oauth_auth_status", lambda: {"logged_in": False})
        monkeypatch.delattr(_auth_mod, "get_xai_oauth_auth_status", raising=False)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            doctor_mod.run_doctor(Namespace(fix=False))
        out = buf.getvalue()
        assert "Nous Portal auth" in out
        assert "logged in" in out

    def test_function_raises_does_not_crash_doctor(self, monkeypatch, tmp_path):
        """A runtime exception from get_xai_oauth_auth_status must be swallowed."""
        def _raise():
            raise RuntimeError("simulated xAI status failure")

        out = self._run(monkeypatch, tmp_path, xai_auth_fn=_raise)
        assert "Hermes Doctor" in out  # exception swallowed; doctor still ran to completion


# ---------------------------------------------------------------------------
# ◆ Auth Providers — OAuth rows only for configured/stored/error providers
# ---------------------------------------------------------------------------


class TestDoctorOAuthProviderRelevance:
    def _home(self, tmp_path, monkeypatch, *, config_text="memory: {}\n", auth=None, env=None, dotenv=None):
        home = tmp_path / ".hermes"
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text(config_text, encoding="utf-8")
        if auth is not None:
            import json

            (home / "auth.json").write_text(json.dumps(auth), encoding="utf-8")
        if dotenv:
            (home / ".env").write_text(
                "".join(f"{name}={value}\n" for name, value in dotenv.items()), encoding="utf-8"
            )
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
        monkeypatch.setattr(doctor_mod, "_DHH", str(home))
        for name, value in (env or {}).items():
            monkeypatch.setenv(name, value)
        return home

    def _run_auth_check(
        self, monkeypatch, tmp_path, capsys, *, config_text="memory: {}\n", auth=None, env=None, dotenv=None
    ):
        self._home(tmp_path, monkeypatch, config_text=config_text, auth=auth, env=env, dotenv=dotenv)
        monkeypatch.setattr(
            doctor_mod, "_safe_which", lambda cmd: "/usr/bin/codex" if cmd == "codex" else None
        )
        doctor_mod._check_auth_providers(False)
        return capsys.readouterr().out

    def test_reporter_layout_emits_no_unconfigured_oauth_warnings(self, monkeypatch, tmp_path, capsys):
        """gemini API key + stored Codex + anonymous Nous: only Codex renders, no ⚠ rows."""
        home = self._home(
            tmp_path,
            monkeypatch,
            config_text="model:\n  provider: gemini\n  default: gemini-2.5-flash\n",
            auth={
                "version": 1,
                "providers": {
                    "nous": {
                        "auth_method": "anonymous",
                        "account_tier": "anonymous",
                        "anon_token": "anon_x",
                    },
                    "openai-codex": {
                        "auth_mode": "chatgpt",
                        "tokens": {
                            "access_token": "eyJhbGciOiJub25lIn0.eyJleHAiOjQxMDI0NDQ4MDB9.sig",
                            "refresh_token": "rf",
                        },
                    },
                },
            },
            env={"GOOGLE_API_KEY": "test-google-key"},
        )
        assert home.is_dir()
        monkeypatch.setattr(
            doctor_mod, "DOCTOR_CHECKS", ((None, doctor_mod._check_auth_providers),)
        )
        monkeypatch.setattr(
            doctor_mod, "_safe_which", lambda cmd: "/usr/bin/codex" if cmd == "codex" else None
        )

        rc = doctor_mod.run_doctor(Namespace(fix=False, ack=None, live=False))
        out = capsys.readouterr().out

        assert rc == 0
        assert "All checks passed!" in out
        codex_line = next(line for line in out.splitlines() if "OpenAI Codex auth" in line)
        assert "✓" in codex_line and "(logged in)" in codex_line
        for label in ("Nous Portal auth", "MiniMax OAuth", "xAI OAuth"):
            assert label not in out
        assert "⚠" not in out

    def test_anonymous_nous_entry_alone_does_not_make_nous_relevant(self, monkeypatch, tmp_path, capsys):
        out = self._run_auth_check(
            monkeypatch,
            tmp_path,
            capsys,
            config_text="model:\n  provider: gemini\n",
            auth={
                "version": 1,
                "providers": {
                    "nous": {
                        "auth_method": "anonymous",
                        "account_tier": "anonymous",
                        "anon_token": "anon_x",
                    }
                },
            },
        )
        assert "Auth Providers" not in out  # section collapses with its rows
        assert "Nous Portal auth" not in out
        assert "⚠" not in out

    def test_run_doctor_omits_auth_section_header_when_all_rows_hidden(
        self, monkeypatch, tmp_path, capsys
    ):
        self._home(tmp_path, monkeypatch, config_text="model:\n  provider: gemini\n")
        monkeypatch.setattr(
            doctor_mod, "DOCTOR_CHECKS", ((None, doctor_mod._check_auth_providers),)
        )
        monkeypatch.setattr(
            doctor_mod, "_safe_which", lambda cmd: "/usr/bin/codex" if cmd == "codex" else None
        )

        rc = doctor_mod.run_doctor(Namespace(fix=False, ack=None, live=False))
        out = capsys.readouterr().out

        assert rc == 0
        assert "All checks passed!" in out
        assert "◆ Auth Providers" not in out
        assert "not logged in" not in out

    def test_minimax_api_key_provider_does_not_warn_about_minimax_oauth(self, monkeypatch, tmp_path, capsys):
        out = self._run_auth_check(
            monkeypatch,
            tmp_path,
            capsys,
            config_text="model:\n  provider: minimax\n  default: MiniMax-M2\n",
            auth={
                "version": 1,
                "credential_pool": {
                    "minimax": [
                        {
                            "id": "mm1",
                            "label": "MINIMAX_API_KEY",
                            "auth_type": "api_key",
                            "priority": 0,
                            "source": "env",
                            "access_token": "sk-minimax-test",
                        }
                    ]
                },
            },
            env={"MINIMAX_API_KEY": "sk-minimax-test"},
        )
        assert "MiniMax OAuth" not in out
        assert "⚠" not in out

    @pytest.mark.parametrize(
        ("config_text", "expected_label"),
        [
            ("model:\n  provider: xai-oauth\n", "xAI OAuth"),
            ("model:\n  provider: grok-oauth\n", "xAI OAuth"),
            ("model:\n  provider: codex\n", "OpenAI Codex auth"),
            ("model:\n  provider: openai_codex\n", "OpenAI Codex auth"),
            ("fallback_providers:\n  - provider: minimax-oauth\n    model: MiniMax-M2\n", "MiniMax OAuth"),
            ("auxiliary:\n  vision:\n    provider: openai-codex\n", "OpenAI Codex auth"),
            (
                "auxiliary:\n  compression:\n    provider: auto\n    fallback_chain:\n"
                "      - provider: xai-oauth\n        model: grok-4\n",
                "xAI OAuth",
            ),
            ("delegation:\n  provider: nous\n", "Nous Portal auth"),
            ("delegation:\n  provider: codex\n", "OpenAI Codex auth"),
            ("delegation:\n  fallback_providers:\n    - provider: xai-oauth\n      model: grok-4\n", "xAI OAuth"),
            (
                "delegation:\n"
                "  backend: model_map\n"
                "  backends:\n"
                "    model_map:\n"
                "      options:\n"
                "        - name: deep\n"
                "          provider: minimax-oauth\n"
                "          model: MiniMax-M2\n",
                "MiniMax OAuth",
            ),
            ("cron:\n  model_provider: minimax-oauth\n", "MiniMax OAuth"),
            (
                "moa:\n"
                "  presets:\n"
                "    mine:\n"
                "      reference_models:\n"
                "        - provider: xai-oauth\n"
                "          model: grok-4\n"
                "      aggregator:\n"
                "        provider: openrouter\n"
                "        model: test/model\n",
                "xAI OAuth",
            ),
        ],
        ids=[
            "model", "model-grok-alias", "model-codex-alias", "model-openai-codex-alias", "fallback",
            "auxiliary", "auxiliary-fallback-chain", "delegation", "delegation-alias",
            "delegation-fallback", "delegation-backend", "cron", "moa",
        ],
    )
    def test_routing_selected_oauth_provider_shows_not_logged_in_row(
        self, monkeypatch, tmp_path, capsys, config_text, expected_label
    ):
        out = self._run_auth_check(monkeypatch, tmp_path, capsys, config_text=config_text)
        line = next(line for line in out.splitlines() if expected_label in line)
        assert "⚠" in line and "(not logged in)" in line

    @pytest.mark.parametrize(
        ("env", "dotenv", "expected_label"),
        [
            ({"HERMES_INFERENCE_PROVIDER": "xai-oauth"}, None, "xAI OAuth"),
            ({}, {"HERMES_INFERENCE_PROVIDER": "minimax-oauth"}, "MiniMax OAuth"),
        ],
        ids=["process-env", "dotenv"],
    )
    def test_env_selected_oauth_provider_shows_not_logged_in_row(
        self, monkeypatch, tmp_path, capsys, env, dotenv, expected_label
    ):
        monkeypatch.delenv("HERMES_INFERENCE_PROVIDER", raising=False)
        out = self._run_auth_check(
            monkeypatch, tmp_path, capsys, config_text="model:\n  provider: gemini\n",
            env=env, dotenv=dotenv,
        )
        line = next(line for line in out.splitlines() if expected_label in line)
        assert "⚠" in line and "(not logged in)" in line

    def test_routing_aliases_map_to_canonical_oauth_providers(self, tmp_path, monkeypatch):
        from hermes_cli.doctor_auth import configured_oauth_providers

        monkeypatch.delenv("HERMES_INFERENCE_PROVIDER", raising=False)

        def configured(name: str, config_text: str) -> set[str]:
            home = tmp_path / name
            home.mkdir()
            (home / "config.yaml").write_text(config_text, encoding="utf-8")
            return configured_oauth_providers(home)

        # The synthesized default MoA preset (reference_models: openai-codex) is not a user route.
        assert configured("no_moa", "model:\n  provider: gemini\n") == set()
        assert configured("chatgpt", "model:\n  provider: chatgpt\n") == {"openai-codex"}
        assert configured("codex", "model:\n  provider: codex\n") == {"openai-codex"}
        assert configured("openai_codex", "model:\n  provider: openai_codex\n") == {"openai-codex"}
        assert configured("minimax", "model:\n  provider: minimax-portal\n") == {"minimax-oauth"}
        assert configured("xai", "model:\n  provider: grok-oauth\n") == {"xai-oauth"}
        # API-key siblings are distinct providers, never their OAuth counterparts.
        assert configured(
            "siblings",
            "model:\n  provider: minimax\n"
            "auxiliary:\n  vision:\n    provider: xai\n"
            "delegation:\n  provider: openai\n",
        ) == set()

    def test_stored_expired_oauth_credential_shows_not_logged_in_row(self, monkeypatch, tmp_path, capsys):
        out = self._run_auth_check(
            monkeypatch,
            tmp_path,
            capsys,
            config_text="model:\n  provider: gemini\n",
            auth={
                "version": 1,
                "providers": {
                    "minimax-oauth": {
                        "access_token": "mm-oauth-token",
                        "expires_at": "2000-01-01T00:00:00+00:00",
                        "region": "global",
                    }
                },
            },
        )
        line = next(line for line in out.splitlines() if "MiniMax OAuth" in line)
        assert "⚠" in line and "(not logged in)" in line

    def test_stored_xai_oauth_credential_shows_logged_in_row(self, monkeypatch, tmp_path, capsys):
        out = self._run_auth_check(
            monkeypatch,
            tmp_path,
            capsys,
            config_text="model:\n  provider: gemini\n",
            auth={
                "version": 1,
                "providers": {
                    "xai-oauth": {
                        "auth_mode": "oauth_device_code",
                        "tokens": {
                            "access_token": "eyJhbGciOiJub25lIn0.eyJleHAiOjQxMDI0NDQ4MDB9.sig",
                            "refresh_token": "rf",
                        },
                    }
                },
            },
        )
        line = next(line for line in out.splitlines() if "xAI OAuth" in line)
        assert "✓" in line and "(logged in)" in line

    def test_stored_xai_auth_error_still_shows_row_and_error_hint(self, monkeypatch, tmp_path, capsys):
        out = self._run_auth_check(
            monkeypatch,
            tmp_path,
            capsys,
            config_text="model:\n  provider: gemini\n",
            auth={
                "version": 1,
                "providers": {
                    "xai-oauth": {
                        "tokens": {},
                        "last_auth_error": {
                            "code": "invalid_grant",
                            "message": "refresh token revoked",
                            "relogin_required": True,
                        },
                    }
                },
            },
        )
        line = next(line for line in out.splitlines() if "xAI OAuth" in line)
        assert "⚠" in line and "(not logged in)" in line
        assert "is missing access_token" in out

    def test_unconfigured_generic_no_credentials_error_does_not_show_row(self):
        """The status getters report a generic error when nothing is stored; that is not relevance."""
        from hermes_cli.doctor_auth import oauth_provider_should_show

        for provider, status in (
            (
                "openai-codex",
                {"logged_in": False, "error": "No Codex credentials stored. Run `hermes auth add openai-codex --type oauth`."},
            ),
            (
                "xai-oauth",
                {"logged_in": False, "error": "No xAI OAuth credentials stored."},
            ),
        ):
            assert oauth_provider_should_show(provider, status, configured=set()) is False


# ---------------------------------------------------------------------------
# ◆ Auth Providers — codex CLI import hint placement (issue #27975)
# ---------------------------------------------------------------------------




class TestDoctorStaleMaxIterationsDrift:
    """Regression for #17534: a stale HERMES_MAX_ITERATIONS in .env shadows
    agent.max_turns in config.yaml. The repro symptom is config.yaml saying
    400 while the gateway activity line reads N/90. Doctor must detect the
    drift, and `--fix` must remove the .env ghost (config.yaml wins).

    The detector reads the .env FILE directly, NOT os.environ — the gateway
    startup bridge can already have overridden os.environ to the config value,
    so the ghost is only visible in the file.
    """

    def _run_config_section(self, monkeypatch, tmp_path, *, fix, ghost, cfg_turns,
                            os_environ_value=None):
        import contextlib
        import io
        from argparse import Namespace

        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir(parents=True)
        (hermes_home / "config.yaml").write_text(
            f"agent:\n  max_turns: {cfg_turns}\n", encoding="utf-8"
        )
        env_lines = ["OPENAI_API_KEY=sk-test\n"]
        if ghost is not None:
            env_lines.append(f"HERMES_MAX_ITERATIONS={ghost}\n")
        (hermes_home / ".env").write_text("".join(env_lines), encoding="utf-8")

        monkeypatch.setattr(doctor_mod, "HERMES_HOME", hermes_home)
        monkeypatch.setattr(doctor_mod, "get_hermes_home", lambda: hermes_home)
        # Point the config helpers at the temp home.
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        if os_environ_value is not None:
            # Simulate the gateway bridge having already overridden os.environ.
            monkeypatch.setenv("HERMES_MAX_ITERATIONS", str(os_environ_value))
        else:
            monkeypatch.delenv("HERMES_MAX_ITERATIONS", raising=False)

        # Short-circuit at the Tool Availability stage — the drift check runs
        # well before it in the Configuration Files section.
        fake_model_tools = types.SimpleNamespace(
            check_tool_availability=lambda *a, **kw: (_ for _ in ()).throw(SystemExit(0)),
        )
        monkeypatch.setitem(sys.modules, "tools.schemas", fake_model_tools)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), pytest.raises(SystemExit):
            doctor_mod.run_doctor(Namespace(fix=fix))
        return buf.getvalue(), hermes_home

    def test_detects_drift_warn_only(self, monkeypatch, tmp_path):
        out, hermes_home = self._run_config_section(
            monkeypatch, tmp_path, fix=False, ghost=90, cfg_turns=400,
            os_environ_value=400,  # bridge contaminated os.environ
        )
        assert "HERMES_MAX_ITERATIONS=90" in out
        assert "shadows" in out
        # Warn-only must NOT mutate .env.
        assert "HERMES_MAX_ITERATIONS=90" in (hermes_home / ".env").read_text(encoding="utf-8")

    def test_fix_removes_ghost(self, monkeypatch, tmp_path):
        out, hermes_home = self._run_config_section(
            monkeypatch, tmp_path, fix=True, ghost=90, cfg_turns=400,
            os_environ_value=400,
        )
        assert "Removed stale HERMES_MAX_ITERATIONS" in out
        env_after = (hermes_home / ".env").read_text(encoding="utf-8")
        assert "HERMES_MAX_ITERATIONS" not in env_after
        assert "OPENAI_API_KEY=sk-test" in env_after  # other keys preserved


    def test_no_drift_when_ghost_absent(self, monkeypatch, tmp_path):
        out, _ = self._run_config_section(
            monkeypatch, tmp_path, fix=False, ghost=None, cfg_turns=400,
        )
        assert "shadows" not in out


class TestDoctorLegacyCustomProvidersResidue:
    """A legacy ``custom_providers`` list entry without a ``providers:`` twin lives on in the retired list
    store; doctor must name it and point at the move. Twins (URL modulo trailing slash /
    case) and non-list values are not this step's business."""

    def _run(self, tmp_path, yaml_text):
        cfg = tmp_path / "config.yaml"
        cfg.write_text(yaml_text, encoding="utf-8")
        finding = doctor_config.Finding()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            doctor_config._drift_legacy_custom_providers(finding, False, cfg)
        return buf.getvalue(), finding

    def test_orphan_entry_is_flagged_with_repair_instruction(self, tmp_path):
        out, finding = self._run(tmp_path, (
            "custom_providers:\n  - name: Local (8283)\n    base_url: http://127.0.0.1:8283/v1\n"
            "providers:\n  other:\n    api: http://127.0.0.1:8290/v1\n"))
        assert "Local (8283)" in out
        assert finding.manual_issues and "providers.<key>.api: http://127.0.0.1:8283/v1" in finding.manual_issues[0]
        assert finding.fixed == 0 and finding.issues == []  # warn-only: no --fix rewrite of config.yaml

    def test_twin_and_scalar_are_silent(self, tmp_path):
        out, finding = self._run(tmp_path, (
            "custom_providers:\n  - name: Local\n    base_url: http://127.0.0.1:8283/V1/\n"
            "providers:\n  local:\n    api: http://127.0.0.1:8283/v1\n"))
        assert out == "" and finding.manual_issues == []
        out, finding = self._run(tmp_path, "custom_providers: oops\n")
        assert out == "" and finding.manual_issues == []



class TestDoctorDeprecatedConfigAndEnv:
    """Doctor must surface deprecated/legacy config keys and env vars with
    modern replacements as non-failing warnings — without auto-migrating.
    """



    def test_collect_deprecated_env_vars_ignores_empty(self):
        assert doctor_config.collect_deprecated_env_vars({"TERMINAL_CWD": "  "}) == []
        assert doctor_config.collect_deprecated_env_vars({}) == []
        assert doctor_config.collect_deprecated_env_vars(None) == []




class TestStagedRuntimeVenv:
    """doctor_platform._check_python_environment distinguishes staged
    dependencies (pm's Venv().venv_dir() resolved state) from the active
    interpreter: under no-boot-through-venv bundled installs
    sys.prefix == sys.base_prefix by design, so "not active" must not read
    as "missing dependencies" when pm has staged the runtime venv."""

    @staticmethod
    def _stub_venv(monkeypatch, venv_dir):
        class _StubVenv:
            def venv_dir(self):
                return venv_dir

        monkeypatch.setattr("pm.packages.Venv", _StubVenv)

    # --- _staged_venv_dir: pm authority + provisioned-venv marker ---


    def test_resolved_path_without_venv_marker_is_not_staged(self, tmp_path, monkeypatch):
        empty = tmp_path / "venv"
        empty.mkdir()
        self._stub_venv(monkeypatch, empty)

        assert doctor_platform._staged_venv_dir() is None

    def test_unreadable_pm_degrades_to_none(self, monkeypatch):
        class _BrokenVenv:
            def venv_dir(self):
                raise RuntimeError("pm unavailable")

        monkeypatch.setattr("pm.packages.Venv", _BrokenVenv)

        assert doctor_platform._staged_venv_dir() is None

    # --- the check's staged-vs-active rows ---


    def test_nothing_staged_keeps_legacy_interpreter_probe(self, monkeypatch, capsys):
        monkeypatch.setattr(doctor_platform, "_staged_venv_dir", lambda: None)
        monkeypatch.setattr(doctor_platform.sys, "prefix", "/usr")
        monkeypatch.setattr(doctor_platform.sys, "base_prefix", "/usr")

        doctor_platform._check_python_environment(False)

        out = capsys.readouterr().out
        assert "Runtime venv staged" not in out
        assert "Not in virtual environment" in out

def test_run_doctor_reports_shadowed_lightpanda_engine(monkeypatch, tmp_path):
    helper = TestDoctorMemoryProviderSection()

    monkeypatch.setattr("browser.lightpanda.using_lightpanda_engine", lambda: True, raising=False)
    monkeypatch.setattr(
        "browser.lightpanda.lightpanda_engine_status",
        lambda: (False, "cloud provider Browserbase is selected"), raising=False,
    )
    out = helper._run_doctor_and_capture(monkeypatch, tmp_path)
    assert "browser.engine=lightpanda is shadowed" in out
    assert "Browserbase" in out




def test_run_doctor_warns_when_lightpanda_binary_missing(monkeypatch, tmp_path):
    helper = TestDoctorMemoryProviderSection()

    monkeypatch.setattr("browser.lightpanda.using_lightpanda_engine", lambda: True, raising=False)
    monkeypatch.setattr("browser.lightpanda.lightpanda_engine_status",
                        lambda: (True, "Hermes spawns `lightpanda serve`"), raising=False)
    monkeypatch.setattr("browser.lightpanda.find_lightpanda_binary", lambda: None)
    out = helper._run_doctor_and_capture(monkeypatch, tmp_path)
    assert "Lightpanda selected but binary not found" in out


def test_docker_daemon_probe_uses_version_not_info(monkeypatch):
    """`docker info` needs the /info endpoint, which socket proxies commonly block, so doctor reported
    "daemon not running" against a working DOCKER_HOST (#72927). `docker version` (/version) is what the
    backend itself probes with."""
    from hermes_cli import doctor_tools

    calls: list = []
    monkeypatch.setattr(doctor_tools, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(doctor_tools, "_run_ok", lambda cmd, timeout, **kw: calls.append(cmd) or True)
    monkeypatch.setattr(doctor_tools, "_require", lambda *a, **k: None)

    doctor_tools._check_docker_backend("docker", False, [])

    assert calls == [["/usr/bin/docker", "version"]]


def test_doctor_reports_auxiliary_blocks_that_do_not_resolve(tmp_path, monkeypatch):
    """A routed auxiliary.<task> block that the runtime resolver rejects is a doctor finding, not a
    silent fall-back to the main model (#116055); a resolvable one is not flagged."""
    import hermes_yaml as yaml
    from hermes_cli import doctor_config

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump({"auxiliary": {
        "background_review": {"provider": "no-such-provider", "model": "m"},
        "compression": {"provider": "openai", "model": "gpt-x", "base_url": "https://gateway.example/v1", "api_key": "gw"},
    }}))
    issues = []
    doctor_config._validate_auxiliary_config(cfg_file, issues)
    assert len(issues) == 1 and "auxiliary.background_review" in issues[0] and "no-such-provider" in issues[0]


@pytest.mark.platforms("macos")
class TestMacOSTCCGrants:
    """macOS TCC grant persistence check (#86385): a cdhash-pinned DR (pre-#73681
    local builds) silently resets Screen Recording/Accessibility grants on every
    rebuild while the Settings toggle stays ON."""

    @staticmethod
    def _darwin_bundle(monkeypatch, tmp_path, dr):
        monkeypatch.setattr(doctor_platform, "_desktop_app_bundle", lambda: tmp_path / "Hermes.app")
        if dr is not ...:
            monkeypatch.setattr(doctor_platform, "_macos_desktop_dr", lambda app: dr)

    def test_silent_without_desktop_bundle(self, monkeypatch, capsys):
        monkeypatch.setattr(doctor_platform, "_desktop_app_bundle", lambda: None)
        doctor_platform.check_macos_tcc_grants()
        assert capsys.readouterr().out == ""

    def test_warns_on_cdhash_pinned_dr(self, monkeypatch, capsys, tmp_path):
        self._darwin_bundle(
            monkeypatch, tmp_path,
            'designated => identifier "com.nousresearch.hermes" and cdhash H"97e692f3890f781fa0ad5ad6cb9d769cfaf42628"',
        )
        doctor_platform.check_macos_tcc_grants()
        out = capsys.readouterr().out
        assert "TCC grants will reset after every update" in out
        assert "hermes update" in out
        assert "signing identity is stable" not in out

    def test_identifier_dr_is_stable_with_upgrade_hint_and_repair_info(self, monkeypatch, capsys, tmp_path):
        self._darwin_bundle(monkeypatch, tmp_path, 'designated => identifier "com.nousresearch.hermes"')
        doctor_platform.check_macos_tcc_grants()
        out = capsys.readouterr().out
        assert "TCC signing identity is stable" in out
        assert "--setup-tcc-identity" in out
        assert "tccutil reset ScreenCapture com.nousresearch.hermes" in out

    def test_certificate_anchored_dr_is_stable_without_upgrade_hint(self, monkeypatch, capsys, tmp_path):
        self._darwin_bundle(
            monkeypatch, tmp_path,
            'designated => identifier "com.nousresearch.hermes" and certificate root = H"aabbcc"',
        )
        doctor_platform.check_macos_tcc_grants()
        out = capsys.readouterr().out
        assert "TCC signing identity is stable" in out
        assert "--setup-tcc-identity" not in out
        assert "tccutil reset ScreenCapture com.nousresearch.hermes" in out

    @pytest.mark.parametrize("failure", ["none", "empty", "timeout", "no_codesign"])
    def test_unreadable_dr_warns_and_never_claims_stable(self, monkeypatch, capsys, tmp_path, failure):
        """codesign failing, hanging, missing or printing nothing degrades to a
        warning; an empty DR must not false-positive as a stable identity."""
        if failure in ("none", "empty"):
            self._darwin_bundle(monkeypatch, tmp_path, None if failure == "none" else "")
        else:
            self._darwin_bundle(monkeypatch, tmp_path, ...)
            if failure == "timeout":
                monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/codesign")

                def _timeout(*args, **kwargs):
                    raise subprocess.TimeoutExpired(cmd=["codesign"], timeout=15)

                monkeypatch.setattr(subprocess, "run", _timeout)
            else:
                monkeypatch.setattr(shutil, "which", lambda _name: None)
        doctor_platform.check_macos_tcc_grants()
        out = capsys.readouterr().out
        assert "could not read code-signing requirement" in out
        assert "stable" not in out


@pytest.mark.parametrize("probe_error,free,root,expected,issues", [
    (None, 50 << 30, False, "store is writable", []),
    (OSError(28, "No space left on device"), 50 << 30, False, "NOT writable (ENOSPC", ["is not writable"]),
    (None, 10 << 20, False, "free — cron jobs stop when it fills", ["Free disk space"]),
    # root may fill the reserved blocks: 0 B for disk_usage, but statvfs f_bfree says 4 GB
    pytest.param(None, 0, True, "store is writable", [], id="root-reserved-blocks",
                 marks=pytest.mark.skipif(not hasattr(os, "geteuid"), reason="no os.geteuid")),
])
def test_cron_store_check_reports_writability_and_low_space(
        monkeypatch, tmp_path, capsys, probe_error, free, root, expected, issues):
    from cron import store_health

    (tmp_path / "cron").mkdir()
    monkeypatch.setattr(doctor, "HERMES_HOME", tmp_path)
    monkeypatch.setattr(store_health, "probe_store", lambda _d: probe_error)
    monkeypatch.setattr(store_health.shutil, "disk_usage", lambda _d: SimpleNamespace(free=free))
    if hasattr(os, "geteuid"):  # rows run as the user they name, whoever runs the suite
        monkeypatch.setattr(os, "geteuid", lambda: 0 if root else 1000)
        monkeypatch.setattr(os, "statvfs", lambda _d: SimpleNamespace(f_bfree=1 << 20, f_frsize=4096))
    finding = doctor_state._check_cron_store(False)
    assert expected in capsys.readouterr().out
    assert len(finding.issues) == len(issues) and all(any(s in i for i in finding.issues) for s in issues)


@pytest.mark.platforms("any")  # the wrapper name differs per host (.bat on Windows)
def test_profile_alias_status_follows_the_wrapper_the_profile_really_has(monkeypatch, tmp_path):
    """#131753: doctor said "no alias" for every Windows profile (``.bat`` wrapper) and for any
    profile reachable only through a custom alias name; a bare (pre-``.bat`` on Windows) wrapper counts."""
    import hermes_cli.gateway_migrate as gm
    from hermes_cli import profiles

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    monkeypatch.setattr(gm, "duplicate_credential_findings", list)
    for name in ("dev", "ops", "work", "old"):
        (tmp_path / ".hermes" / "profiles" / name).mkdir(parents=True)
        (tmp_path / ".hermes" / "profiles" / name / "config.yaml").write_text("model: m\n", encoding="utf-8")
    profiles.create_wrapper_script("dev")
    profiles.create_wrapper_script("w", target="work")
    (tmp_path / ".local" / "bin" / "old").write_text('#!/bin/sh\nexec hermes -p old "$@"\n', encoding="utf-8")
    for foreign in ("ops.bat", "old.bat"):  # same-named non-Hermes commands
        (tmp_path / ".local" / "bin" / foreign).write_text("@echo off\r\nnotepad %*\r\n", encoding="utf-8")

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        doctor_state._check_profiles(False)
    lines = out.getvalue().splitlines()
    status = {name: next(ln for ln in lines if f" {name}:" in ln) for name in ("dev", "ops", "work", "old")}

    assert not any("no alias" in status[n] for n in ("dev", "work", "old"))
    assert "no alias" in status["ops"]  # a foreign ops.bat is not ops's alias
    old = next(p for p in profiles.list_profiles() if p.name == "old")
    assert old.alias_path == tmp_path / ".local" / "bin" / "old"  # never the foreign old.bat (uninstall unlinks it)


# ---------------------------------------------------------------------------
# Named custom providers: key_env must actually be set
# ---------------------------------------------------------------------------

def _doctor_output_for_config(monkeypatch, tmp_path, config_text: str) -> str:
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(config_text, encoding="utf-8")
    monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
    monkeypatch.setattr(doctor_mod, "PROJECT_ROOT", tmp_path / "project")
    monkeypatch.setattr(doctor_mod, "_DHH", str(home))
    (tmp_path / "project").mkdir(exist_ok=True)
    fake_model_tools = types.SimpleNamespace(
        check_tool_availability=lambda *a, **kw: ([], []),
        TOOLSET_REQUIREMENTS={},
    )
    monkeypatch.setitem(sys.modules, "model_tools", fake_model_tools)
    try:
        from hermes_cli import auth as _auth_mod
        monkeypatch.setattr(_auth_mod, "get_nous_auth_status_local", dict)
        monkeypatch.setattr(_auth_mod, "get_codex_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_minimax_oauth_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_gemini_oauth_auth_status", dict)
        monkeypatch.setattr(_auth_mod, "get_xai_oauth_auth_status", dict)
    except Exception:
        pass
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_mod.run_doctor(Namespace(fix=False))
    return buf.getvalue()


_KEY_ENV_CONFIG = (
    "model:\n"
    "  provider: mylocal\n"
    "  default: gemma-4-e4b-it-mlx\n"
    "providers:\n"
    "  mylocal:\n"
    "    base_url: http://127.0.0.1:1234/v1\n"
    "    key_env: MYLOCAL_API_KEY\n"
)
_KEY_ENV_MESSAGE = "model.provider 'mylocal' reads its API key from MYLOCAL_API_KEY, which is not set"


_LEGACY_KEY_ENV_CONFIG = (
    "model:\n"
    "  provider: mylocal\n"
    "  default: gemma-4-e4b-it-mlx\n"
    "custom_providers:\n"
    "  - name: mylocal\n"
    "    base_url: http://127.0.0.1:1234/v1\n"
    "    key_env: MYLOCAL_API_KEY\n"
)


@pytest.mark.parametrize(
    ("config_text", "env_value", "flagged"),
    [
        (_KEY_ENV_CONFIG, None, True),
        (_LEGACY_KEY_ENV_CONFIG, None, True),
        (_KEY_ENV_CONFIG, "lm-secret", False),
        (_KEY_ENV_CONFIG + "    api_key: inline-secret\n", None, False),
        (_KEY_ENV_CONFIG + "    key_cmd: print-my-token\n", None, False),
        (_KEY_ENV_CONFIG.replace("provider: mylocal", "provider: nous"), None, False),
    ],
    ids=["unset", "legacy-list", "variable-set", "inline-api-key", "key-cmd", "not-the-active-provider"],
)
def test_run_doctor_flags_an_unset_key_env_only_when_nothing_else_supplies_the_key(
    monkeypatch, tmp_path, config_text, env_value, flagged,
):
    """The registry credential check skips named custom providers, and the runtime resolves their
    key as key_env, then inline api_key, then key_cmd: an unset key_env with neither fallback passed
    doctor and failed every request with an auth error."""
    if env_value is None:
        monkeypatch.delenv("MYLOCAL_API_KEY", raising=False)
    else:
        monkeypatch.setenv("MYLOCAL_API_KEY", env_value)

    out = _doctor_output_for_config(monkeypatch, tmp_path, config_text)

    assert ("MYLOCAL_API_KEY, which is not set" in out) is flagged
    if flagged:
        assert _KEY_ENV_MESSAGE in out and "declares key_env: MYLOCAL_API_KEY" in out


_TEMPLATE_ENV = "# OPENROUTER_API_KEY=\nSTT_OPENAI_BASE_URL=https://stt.example/v1\nTERMINAL_TIMEOUT=60\n"
_INLINE_KEY_CONFIG = (
    '{"model": {"provider": "custom:mylocal", "default": "m1"},'
    ' "providers": {"mylocal": {"base_url": "https://my.example/v1", "api_key": "inline-secret"}}}'
)


@pytest.mark.parametrize(
    ("config_text", "env_text", "nous_logged_in", "configured"),
    [
        ('{"model": {"provider": "auto", "base_url": "https://openrouter.ai/api/v1"}}', _TEMPLATE_ENV, False, False),
        (_INLINE_KEY_CONFIG, "TERMINAL_TIMEOUT=60\n", False, True),
        ('{"model": {"provider": "nous"}}', "TELEGRAM_BOT_TOKEN=1:a\n", True, True),
        ('{"model": {"provider": "openrouter"}}', "OPENROUTER_API_KEY=sk-or-x\n", False, True),
        ('{"model": {"provider": "xai"}}', "XAI_API_KEY=xai-real\n", False, True),
        ('{"model": {"provider": "xai"}}', "OPENROUTER_API_KEY=sk-or-x\n", False, False),
        ('{"model": {"provider": "openrouter"}}', _TEMPLATE_ENV, False, "pool"),
        ('{"model": {"provider": "custom", "base_url": "http://localhost:11434/v1"}}', _TEMPLATE_ENV, False, True),
        ('{"model": {"provider": "ollama", "base_url": "http://localhost:11434/v1"}}', _TEMPLATE_ENV, False, True),
        ('{"model": {"provider": "lmstudio", "base_url": "http://127.0.0.1:1234/v1"}}', _TEMPLATE_ENV, False, True),
        ('{"model": {"provider": "openai", "default": "gpt-5"}}', "OPENAI_API_KEY=sk-test-x\n", False, True),
        ('{"model": {"provider": "openai", "default": "gpt-5"}}', "OPENROUTER_API_KEY=sk-or-x\n", False, False),
    ],
    ids=["commented-template-and-base-url-only", "inline-config-key", "oauth-login", "env-key",
         "registry-key-outside-the-old-name-list", "another-providers-key", "pool-only-key", "keyless-local-endpoint",
         "keyless-local-server-alias", "keyless-lmstudio", "direct-openai-alias", "direct-openai-alias-other-key"],
)
def test_env_check_reports_a_credential_exactly_where_a_turn_finds_one(
    monkeypatch, tmp_path, config_text, env_text, nous_logged_in, configured,
):
    """The credential row substring-scanned the .env text: commented template keys passed it, while
    a key in config.yaml or an OAuth login was reported missing and sent to 'hermes setup'. The
    row asks the runtime's resolution, so a key for any registry provider, a `hermes auth add`
    pool key and a keyless local endpoint all count, and another provider's key does not."""
    import json
    from hermes_cli import auth as auth_mod

    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(config_text, encoding="utf-8")
    (home / ".env").write_text(env_text, encoding="utf-8")
    if configured == "pool":
        (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"openrouter": [
            {"id": "a1", "label": "k", "auth_type": "api_key", "priority": 0, "source": "manual",
             "access_token": "sk-or-v1-" + "a" * 40}]}}), encoding="utf-8")
        configured = True
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL", "XAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for line in env_text.splitlines():  # `hermes doctor` loads the .env into the process at import
        if line and not line.startswith("#"):
            monkeypatch.setenv(*line.split("=", 1))
    monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
    for getter in ("get_codex_auth_status", "get_minimax_oauth_auth_status", "get_xai_oauth_auth_status"):
        monkeypatch.setattr(auth_mod, getter, dict)
    monkeypatch.setattr(auth_mod, "get_nous_auth_status_local", lambda: {"logged_in": nous_logged_in})
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        finding = doctor_config._check_env_file(False)

    assert ("API key or custom endpoint configured" in buf.getvalue()) is configured
    assert ("Run 'hermes setup' to configure API keys" in finding.issues) is not configured
