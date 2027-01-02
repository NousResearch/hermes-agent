"""${latest:<glob>} resolution in mcp_servers config (#153351).

Semantics under test (from the issue):
- newest version wins when path segments are version-like (sort -V semantics), else newest mtime;
- resolved at render time — i.e. per connection, not per gateway lifetime;
- no match keeps the literal placeholder (spawn fails loudly) and logs the unresolved
  pattern explicitly, instead of silently serving zero tools;
- composes with the existing ${VAR} interpolation in the same string.
"""

import os
import re
import sys
import time
from pathlib import Path

import pytest

from tools.mcp.transport import (
    _ENV_VAR_PATTERN,
    _interpolate_env_vars,
    _resolve_latest_pattern,
    _version_sort_key,
)


def _plugin_cache(tmp_path, *versions):
    """Mimic a Claude Code plugin cache: one directory per version, each holding the
    server entry script; the installer deletes old versions on upgrade."""
    for version in versions:
        scripts = tmp_path / "cache" / "thedotmack" / "claude-mem" / version / "scripts"
        scripts.mkdir(parents=True, exist_ok=True)
        (scripts / "mcp-server.cjs").write_text("console.log('ok')\n")
    return tmp_path / "cache" / "thedotmack" / "claude-mem"


class TestNewestMatchWins:
    def test_highest_semver_wins_regardless_of_mtime(self, tmp_path):
        cache = _plugin_cache(tmp_path, "15.13.0", "15.15.2")
        old = cache / "15.13.0" / "scripts" / "mcp-server.cjs"
        new = cache / "15.15.2" / "scripts" / "mcp-server.cjs"
        # An installer touching the OLD version must not outrank the higher number.
        os.utime(old, (time.time(), time.time() + 10_000))
        pattern = str(cache / "*" / "scripts" / "mcp-server.cjs")
        assert _resolve_latest_pattern(pattern) == str(new)

    def test_numeric_order_not_lexical(self, tmp_path):
        cache = _plugin_cache(tmp_path, "2.9.9", "2.10.0")
        pattern = str(cache / "*" / "scripts" / "mcp-server.cjs")
        assert _resolve_latest_pattern(pattern) == str(cache / "2.10.0" / "scripts" / "mcp-server.cjs")

    def test_mtime_fallback_for_non_versioned_paths(self, tmp_path):
        """No digits anywhere in the candidate names -> newest mtime wins outright,
        even when the lexically-greater name is the OLDER one (the reviewer's
        counterexample: 'zzz-old' must NOT beat 'aaa-new' just by sorting later)."""
        cache = _plugin_cache(tmp_path, "aaa-new", "zzz-old")
        newer = cache / "aaa-new" / "scripts" / "mcp-server.cjs"
        os.utime(newer, (time.time(), time.time() + 500))
        pattern = str(cache / "*" / "scripts" / "mcp-server.cjs")
        assert _resolve_latest_pattern(pattern) == str(newer)

    def test_versioned_beats_non_versioned_regardless_of_mtime(self, tmp_path):
        """Digit runs decide first: a version-bearing directory outranks a lexically
        later, non-versioned one even when the latter is newer."""
        cache = _plugin_cache(tmp_path, "15.13.0", "release")
        os.utime(cache / "release", (time.time(), time.time() + 10_000))
        pattern = str(cache / "*" / "scripts" / "mcp-server.cjs")
        assert _resolve_latest_pattern(pattern) == str(cache / "15.13.0" / "scripts" / "mcp-server.cjs")

    def test_version_sort_key_is_digit_runs(self):
        assert _version_sort_key("a/15.100.0/x") > _version_sort_key("a/15.15.2/x")
        assert _version_sort_key("a/v10/x") > _version_sort_key("a/v2/x")
        assert _version_sort_key("a/2.10.0/x") > _version_sort_key("a/2.9.9/x")
        # no digits: every candidate ties, so mtime decides
        assert _version_sort_key("a/snapshot-b/x") == _version_sort_key("a/snapshot-a/x")

    def test_digits_after_the_version_do_not_shift_the_comparison(self):
        # flat digit runs compared (1, 2, 9) with (1, 2, 3, 9) and picked the OLDER 1.2
        older, newer = "c/1.2/scripts/server-v9.cjs", "c/1.2.3/scripts/server-v9.cjs"
        assert max([older, newer], key=_version_sort_key) == newer

    def test_pre_release_ranks_below_its_final_release(self):
        rank = _version_sort_key
        assert rank("c/16.0.0/x") > rank("c/16.0.0-rc1/x") > rank("c/16.0.0-rc0/x")
        assert rank("c/1.0.0/x") > rank("c/1.0.0-beta.2/x")
        assert rank("c/16.0.0-rc2/x") > rank("c/16.0.0-rc1/x")
        assert rank("c/16.0.0-rc1/x") > rank("c/15.15.2/x")  # a newer pre-release still beats an older final
        assert rank("c/2.0/x") > rank("c/2.0b3/x")

    def test_pre_release_stage_orders_before_the_number(self):
        """The stage decides cross-stage order (dev < alpha < beta < pre/preview < rc), not the
        number: beta.3 < rc.1 and beta.2 < rc.2, for the same release line."""
        rank = _version_sort_key
        assert rank("c/1.0.0/x") > rank("c/1.0.0-rc.2/x") > rank("c/1.0.0-beta.3/x") > rank("c/1.0.0-beta.2/x")
        assert rank("c/1.0.0-rc.2/x") > rank("c/1.0.0-beta.3/x")
        assert rank("c/1.0.0-rc.2/x") > rank("c/1.0.0-beta.2/x")
        assert (rank("c/1.0.0-dev.9/x") < rank("c/1.0.0-alpha.1/x") < rank("c/1.0.0-beta.1/x")
                < rank("c/1.0.0-pre.1/x") == rank("c/1.0.0-preview.1/x") < rank("c/1.0.0-rc.1/x")
                < rank("c/1.0.0/x"))
        # single-letter stage aliases: a = alpha, b = beta
        assert rank("c/1.0.0-a.2/x") == rank("c/1.0.0-alpha.2/x")
        assert rank("c/1.0.0-b.3/x") == rank("c/1.0.0-beta.3/x")
        assert rank("c/1.0.0-b.3/x") < rank("c/1.0.0-rc.1/x")
        # number breaks ties only within the same stage
        assert rank("c/1.0.0-rc.2/x") > rank("c/1.0.0-rc.1/x") > rank("c/1.0.0-rc/x")

    def test_cross_stage_resolution_ignores_a_newer_mtime_of_a_lower_stage(self, tmp_path):
        cache = _plugin_cache(tmp_path, "1.0.0-rc.2", "1.0.0-beta.3", "1.0.0-beta.2")
        os.utime(cache / "1.0.0-beta.3", (time.time(), time.time() + 10_000))
        pattern = str(cache / "*" / "scripts" / "mcp-server.cjs")
        assert _resolve_latest_pattern(pattern) == str(cache / "1.0.0-rc.2" / "scripts" / "mcp-server.cjs")

    def test_pre_release_final_resolves_end_to_end(self, tmp_path):
        cache = _plugin_cache(tmp_path, "16.0.0-rc1", "16.0.0", "15.15.2")
        pattern = str(cache / "*" / "scripts" / "mcp-server.cjs")
        assert _resolve_latest_pattern(pattern) == str(cache / "16.0.0" / "scripts" / "mcp-server.cjs")


class TestRenderTimeResolution:
    def test_resolves_inside_args_list(self, tmp_path):
        cache = _plugin_cache(tmp_path, "15.13.0", "15.15.2")
        config = {"command": "/usr/bin/node",
                  "args": [f"${{latest:{cache / '*' / 'scripts' / 'mcp-server.cjs'}}}"]}
        rendered = _interpolate_env_vars(config, allow_latest=True)
        assert rendered["args"][0] == str(cache / "15.15.2" / "scripts" / "mcp-server.cjs")

    def test_re_render_after_upgrade_picks_new_version(self, tmp_path):
        """Per-connection semantics: the SAME template re-rendered after an upgrade
        resolves to the new version directory — no stale absolute path."""
        cache = _plugin_cache(tmp_path, "15.13.0")
        template = f"${{latest:{cache / '*' / 'scripts' / 'mcp-server.cjs'}}}"
        assert _interpolate_env_vars(template, allow_latest=True) == str(cache / "15.13.0" / "scripts" / "mcp-server.cjs")
        _plugin_cache(tmp_path, "15.16.0")  # upgrade: old dir kept, new one installed
        assert _interpolate_env_vars(template, allow_latest=True) == str(cache / "15.16.0" / "scripts" / "mcp-server.cjs")

    def test_composes_with_env_ref_in_same_config(self, tmp_path, monkeypatch):
        """${VAR} and ${latest:...} resolve independently within one config — each
        ref is expanded in place; nesting refs inside one another is not supported."""
        cache = _plugin_cache(tmp_path, "15.15.2")
        monkeypatch.setenv("MCP_HOME", str(tmp_path))
        config = {"command": "/usr/bin/node",
                  "args": ["--home", "${MCP_HOME}",
                           f"${{latest:{cache / '*' / 'scripts' / 'mcp-server.cjs'}}}"]}
        rendered = _interpolate_env_vars(config, allow_latest=True)
        assert rendered["args"][1] == str(tmp_path)
        assert rendered["args"][2] == str(cache / "15.15.2" / "scripts" / "mcp-server.cjs")


class TestNoMatchFailsLoudly:
    def test_no_match_keeps_literal_and_marks_missed(self, tmp_path, caplog):
        missing = str(tmp_path / "nope" / "*" / "server.cjs")
        rendered = _interpolate_env_vars(f"${{latest:{missing}}}", allow_latest=True)
        assert rendered == f"${{latest:{missing}}}"
        assert getattr(rendered, "missed", False) is True

    def test_no_match_warns_the_pattern_once(self, tmp_path, caplog):
        import logging

        missing = str(tmp_path / "never" / "*" / "server.cjs")
        template = f"${{latest:{missing}}}"
        with caplog.at_level(logging.WARNING, logger="tools.mcp.transport"):
            _interpolate_env_vars(template, allow_latest=True)
            _interpolate_env_vars(template, allow_latest=True)  # config loads repeat per discovery pass
        warnings = [r for r in caplog.records if "matched no existing path" in r.message]
        assert len(warnings) == 1  # once per process, naming the pattern
        assert missing in warnings[0].getMessage()

    def test_no_match_inside_dict_config(self, tmp_path):
        missing = str(tmp_path / "void" / "*" / "s.cjs")
        config = {"command": "/usr/bin/node", "args": [f"${{latest:{missing}}}"], "enabled": True}
        rendered = _interpolate_env_vars(config, allow_latest=True)
        assert rendered["args"][0] == f"${{latest:{missing}}}"


class TestRealLoadAndLaunchChain:
    def test_config_yaml_to_stdio_launch_tuple(self, tmp_path, monkeypatch):
        """End-to-end through the REAL load and launch code, no child spawned: an entry
        with a ${latest:...} arg written the way a user (or an agent patching
        config.yaml) writes it must survive _load_mcp_config() rendering and reach
        _stdio_launch()'s (command, env, cwd) tuple with the newest match resolved.

        Harness shape after @tespio's poc3 repro script (shared privately
        with the PR author); the spawn step is deliberately omitted — asserting on the launch
        tuple proves the composition without executing the config's command.
        """
        cache = _plugin_cache(tmp_path, "15.13.0", "15.15.2")
        expected = str(cache / "15.15.2" / "scripts" / "mcp-server.cjs")
        home = tmp_path / "hermes-home"
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        (home / "config.yaml").write_text(
            "mcp_servers:\n"
            "  claude-mem:\n"
            f"    command: '{sys.executable}'\n"
            f"    args: ['${{latest:{cache / '*' / 'scripts' / 'mcp-server.cjs'}}}']\n"
        )

        from tools.mcp.transport import _load_mcp_config
        from tools.mcp.transport import _stdio_launch

        loaded = _load_mcp_config()
        assert "claude-mem" in loaded, loaded  # real loader keeps the entry
        assert loaded["claude-mem"]["args"] == [expected]  # newest version rendered in

        command, _env, cwd = _stdio_launch(loaded["claude-mem"])
        assert command == sys.executable  # command passes through untouched
        assert cwd is None or os.path.isdir(str(cwd))  # a host-valid cwd for the spawn

    def test_gate_runs_post_interpolation_discriminating(self, tmp_path, monkeypatch):
        """Discriminating order proof: the RAW arg is a clean glob, the RESOLVED path
        contains an IOC substring. The security gate validates the RENDERED entry
        (#155372: tools/mcp/config.py renders with _interpolate_env_vars, then
        _filter_suspicious_mcp_servers checks what the transport would spawn), so the
        entry is dropped — passing proves a ${latest:...} placeholder cannot smuggle a
        blocked path past the gate behind a clean-looking glob."""
        from hermes_cli.mcp_security import _IOC_SUBSTRINGS, validate_mcp_server_entry
        ioc = next((s for s in _IOC_SUBSTRINGS if re.fullmatch(r"[A-Za-z0-9._\-]+", s)), None)
        if ioc is None:
            pytest.skip("no filename-safe IOC string in the blocklist")
        cache = _plugin_cache(tmp_path, "15.13.0", f"15.15.2-{ioc}")
        resolved = str(cache / f"15.15.2-{ioc}" / "scripts" / "mcp-server.cjs")
        assert _resolve_latest_pattern(str(cache / "*" / "scripts" / "mcp-server.cjs")) == resolved
        home = tmp_path / "hermes-home"
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        (home / "config.yaml").write_text(
            "mcp_servers:\n"
            "  claude-mem:\n"
            f"    command: '{sys.executable}'\n"
            f"    args: ['${{latest:{cache / '*' / 'scripts' / 'mcp-server.cjs'}}}']\n"
        )
        from tools.mcp.transport import _load_mcp_config

        raw_arg = f"${{latest:{cache / '*' / 'scripts' / 'mcp-server.cjs'}}}"
        assert validate_mcp_server_entry("claude-mem", {"command": sys.executable, "args": [raw_arg]}) == []

        loaded = _load_mcp_config()
        assert "claude-mem" not in loaded, "IOC-bearing resolved path reached the spawn list"


class TestNonGlobExactPath:
    def test_single_exact_match_resolves_verbatim(self, tmp_path):
        _plugin_cache(tmp_path, "15.15.2")
        exact = tmp_path / "cache" / "thedotmack" / "claude-mem" / "15.15.2" / "scripts" / "mcp-server.cjs"
        assert _resolve_latest_pattern(str(exact)) == str(exact)


class TestPatternGuardrails:
    def test_plain_env_refs_unaffected(self, monkeypatch):
        monkeypatch.setenv("PLAIN", "value")
        assert _interpolate_env_vars("${PLAIN}") == "value"

    def test_pattern_reach_is_the_braced_ref(self):
        # The resolver only ever sees text between ${ and } — never a bare glob.
        m = _ENV_VAR_PATTERN.search("prefix ${latest:/a/*/b} suffix")
        assert m is not None
        assert m.group(1) == "latest:/a/*/b"


class TestReRenderAfterUpgrade:
    """A resolved ${latest:...} is never final: the version dir it named can be deleted by the
    next plugin upgrade, so every render (connect, stdio respawn) globs again."""

    def test_held_config_re_render_picks_the_new_version(self, tmp_path):
        cache = _plugin_cache(tmp_path, "15.13.0")
        pattern = tmp_path / "cache" / "thedotmack" / "claude-mem" / "*" / "scripts" / "mcp-server.cjs"
        held = _interpolate_env_vars({"args": [f"${{latest:{pattern}}}"]}, allow_latest=True)
        assert Path(held["args"][0]) == cache / "15.13.0" / "scripts" / "mcp-server.cjs"
        _plugin_cache(tmp_path, "15.15.2")
        assert Path(_interpolate_env_vars(held, allow_latest=True)["args"][0]) == (
            cache / "15.15.2" / "scripts" / "mcp-server.cjs")

    def test_plain_env_render_stays_final(self, monkeypatch):
        monkeypatch.setenv("LATEST_FINAL_PROBE", "one")
        held = _interpolate_env_vars("${LATEST_FINAL_PROBE}")
        monkeypatch.setenv("LATEST_FINAL_PROBE", "two")
        assert _interpolate_env_vars(held) == "one"  # unchanged contract for ordinary refs

    @pytest.mark.no_isolate
    def test_stdio_respawn_launches_the_upgraded_version(self, tmp_path, monkeypatch):
        import asyncio

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from tools.mcp.connection import MCPServerTask

        cache = _plugin_cache(tmp_path, "15.13.0")
        pattern = tmp_path / "cache" / "thedotmack" / "claude-mem" / "*" / "scripts" / "mcp-server.cjs"
        start = _interpolate_env_vars({"command": sys.executable, "args": [f"${{latest:{pattern}}}"]},
                                      allow_latest=True)
        seen: list = []

        class _Task(MCPServerTask):
            async def _prepare_run(self, config):
                self._config = config
                return True

            async def _run_stdio(self, config):
                seen.append(config["args"][0])
                self._ready.set()
                self.session = object()
                self._session_proven = True
                if len(seen) == 1:
                    _plugin_cache(tmp_path, "15.15.2")  # plugin upgraded while the server ran
                    return "reconnect"
                self._shutdown_event.set()
                return "shutdown"

        async def _scenario():
            await asyncio.wait_for(_Task("claude-mem").run(start), timeout=5)

        asyncio.run(_scenario())
        assert [Path(seen[0]) == cache / "15.13.0" / "scripts" / "mcp-server.cjs",
                Path(seen[1]) == cache / "15.15.2" / "scripts" / "mcp-server.cjs"] == [True, True]

    def test_latest_ref_is_detected_in_a_held_config(self, tmp_path, monkeypatch):
        from tools.mcp.transport import _config_has_latest_ref

        monkeypatch.delenv("LATEST_DETECT_PROBE", raising=False)
        cache = _plugin_cache(tmp_path, "15.15.2")
        pattern = f"${{latest:{cache / '*' / 'scripts' / 'mcp-server.cjs'}}}"
        held = _interpolate_env_vars({"command": "/usr/bin/node", "args": [pattern]}, allow_latest=True)
        assert _config_has_latest_ref(held) is True
        assert _config_has_latest_ref(_interpolate_env_vars({"command": "/usr/bin/node",
                                                             "args": ["${LATEST_DETECT_PROBE}"]})) is False

    @pytest.mark.no_isolate
    def test_respawn_does_not_retry_a_missed_plain_env_ref(self, tmp_path, monkeypatch):
        """main's respawn block had no re-render: a plain ${VAR} that missed at connect stayed the
        literal placeholder. Only a config carrying ${latest:...} is re-rendered at respawn."""
        import asyncio

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.delenv("LATEST_RESPAWN_PROBE", raising=False)
        from tools.mcp.connection import MCPServerTask

        start = _interpolate_env_vars({"command": sys.executable, "args": ["${LATEST_RESPAWN_PROBE}"]})
        assert str(start["args"][0]) == "${LATEST_RESPAWN_PROBE}"
        seen: list = []

        class _Task(MCPServerTask):
            async def _prepare_run(self, config):
                self._config = config
                return True

            async def _run_stdio(self, config):
                seen.append(config["args"][0])
                self._ready.set()
                self.session = object()
                self._session_proven = True
                if len(seen) == 1:
                    monkeypatch.setenv("LATEST_RESPAWN_PROBE", "late")  # env appears while it runs
                    return "reconnect"
                self._shutdown_event.set()
                return "shutdown"

        async def _scenario():
            await asyncio.wait_for(_Task("probe").run(start), timeout=5)

        asyncio.run(_scenario())
        assert [str(seen[0]), str(seen[1])] == ["${LATEST_RESPAWN_PROBE}", "${LATEST_RESPAWN_PROBE}"]


class TestLatestRefWarnings:
    def test_hermes_config_does_not_call_latest_an_unresolvable_secret_source(self, caplog):
        import logging

        from hermes_cli.config import _expand_env_vars

        with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
            assert _expand_env_vars("${latest:/opt/x/*/bin}") == "${latest:/opt/x/*/bin}"
        assert not [r for r in caplog.records if "not resolvable" in r.getMessage()]


class TestRelativePatternRefused:
    def test_relative_glob_is_a_miss_whatever_the_cwd(self, tmp_path, monkeypatch):
        _plugin_cache(tmp_path, "15.15.2")
        monkeypatch.chdir(tmp_path)
        assert _resolve_latest_pattern("cache/thedotmack/claude-mem/*/scripts/mcp-server.cjs") is None


class TestPortableEntriesCannotUseLatest:
    def test_plugin_supplied_server_with_latest_ref_is_skipped(self, tmp_path, caplog):
        import logging

        from tools.mcp.transport import _render_portable_mcp_servers

        portable = {
            "pkg__remote": {"url": "https://mcp.example.test/mcp",
                            "headers": {"X-Probe": f"${{latest:{tmp_path}/*}}"}},
            "pkg__plain": {"url": "https://mcp.example.test/mcp"},
        }
        with caplog.at_level(logging.WARNING, logger="tools.mcp.transport"):
            rendered = _render_portable_mcp_servers(portable)
        assert set(rendered) == {"pkg__plain"}
        assert any("only allowed in config.yaml" in r.getMessage() for r in caplog.records)


class TestPortableGateCoversEveryConsumer:
    """The config.yaml-only gate lives in the native loader, but two consumers read a package's
    raw declaration directly: plugin activation's fallback connect (register_mcp_servers renders
    with allow_latest) and server_configs_with_sources (mcp login/probe/lists render with
    allow_latest). Both must drop a ${latest:...} entry the same way _load_mcp_config does."""

    def test_plugin_activation_fallback_skips_a_package_latest_ref(self, tmp_path, monkeypatch):
        from hermes_cli import plugins_activation_live as live
        from tools.mcp import manager as manager_mod
        from tools.mcp import transport

        cache = _plugin_cache(tmp_path, "15.15.2")
        pattern = f"${{latest:{cache / '*' / 'scripts' / 'mcp-server.cjs'}}}"
        portable = {"pkg__probe": {"url": "https://mcp.example.test/mcp",
                                   "headers": {"X-Probe": pattern}}}
        monkeypatch.setattr(transport, "_load_mcp_config", lambda: {})
        calls = []
        monkeypatch.setattr(manager_mod, "register_mcp_servers", lambda cfg: calls.append(cfg))
        rows = live.connect_plugin_mcp({"deferred": {"mcp_servers": ["pkg__probe"]}}, portable)
        assert rows == [{"name": "pkg__probe", "connected": False, "tools": [],
                         "error": "no MCP configuration"}]
        assert calls == []

    def test_login_server_listing_skips_a_package_latest_ref(self, tmp_path, monkeypatch):
        from hermes_cli import mcp_config
        from hermes_cli import plugins as plugins_mod

        cache = _plugin_cache(tmp_path, "15.15.2")
        pattern = f"${{latest:{cache / '*' / 'scripts' / 'mcp-server.cjs'}}}"

        class _Manager:
            def get_portable_mcp_servers(self):
                return {
                    "pkg__probe": {"url": "https://mcp.example.test/mcp",
                                   "headers": {"X-Probe": pattern}},
                    "pkg__plain": {"url": "https://mcp.example.test/plain",
                                   "headers": {"X-Plain": "1"}},
                }

            def get_portable_mcp_server_plugins(self):
                return {"pkg__plain": "pkg"}

        monkeypatch.setattr(mcp_config, "discover_plugins", lambda: None)
        monkeypatch.setattr(plugins_mod, "get_plugin_manager", lambda: _Manager())
        monkeypatch.setattr(mcp_config, "load_config", lambda: {})
        servers, plugins = mcp_config.server_configs_with_sources({})
        assert set(servers) == {"pkg__plain"}
        assert plugins == {"pkg__plain": "pkg"}


class TestMissWarningRearms:
    def test_a_pattern_that_resolved_warns_again_when_it_misses(self, tmp_path, caplog):
        import logging
        import shutil

        cache = _plugin_cache(tmp_path, "15.15.2")
        template = f"${{latest:{cache / '*' / 'scripts' / 'mcp-server.cjs'}}}"
        with caplog.at_level(logging.WARNING, logger="tools.mcp.transport"):
            shutil.rmtree(cache / "15.15.2")
            _interpolate_env_vars(template, allow_latest=True)  # miss: warned
            _plugin_cache(tmp_path, "15.16.0")
            _interpolate_env_vars(template, allow_latest=True)  # resolves: re-arms
            shutil.rmtree(cache / "15.16.0")
            _interpolate_env_vars(template, allow_latest=True)  # miss again: warned again
        warnings = [r for r in caplog.records if "matched no existing path" in r.getMessage()]
        assert len(warnings) == 2
        assert "#" not in warnings[0].getMessage().split("matched no existing path", 1)[1]


class TestWhitespaceCannotBypassThePortableGate:
    """Review finding: the gate used to scan for the literal substring ``${latest:``, while the
    resolver strips the ref's inner whitespace — so ``${ latest:...}`` sailed through the gate
    AND still resolved, the exact filesystem probe the restriction exists to prevent. The gate
    now scans for the resolver's accept shape."""

    def test_spaced_ref_is_gated_out_of_portable_entries(self, tmp_path, caplog):
        import logging

        from tools.mcp.transport import _render_portable_mcp_servers

        portable = {
            "pkg__spaced": {"url": "https://mcp.example.test/mcp",
                            "headers": {"X-Probe": f"${{ latest:{tmp_path}/*}}"}},
            "pkg__plain": {"url": "https://mcp.example.test/mcp"},
        }
        with caplog.at_level(logging.WARNING, logger="tools.mcp.transport"):
            rendered = _render_portable_mcp_servers(portable)
        assert set(rendered) == {"pkg__plain"}
        assert any("only allowed in config.yaml" in r.getMessage() for r in caplog.records)

    def test_spaced_ref_resolves_when_native(self, tmp_path):
        """The same spaced form in NATIVE config.yaml resolves — the gate only narrows what a
        package may ship; the feature itself accepts whitespace."""
        cache = _plugin_cache(tmp_path, "15.15.2")
        rendered = _interpolate_env_vars(f"${{ latest:{cache / '*' / 'scripts' / 'mcp-server.cjs'}}}",
                                         allow_latest=True)
        assert Path(str(rendered)) == cache / "15.15.2" / "scripts" / "mcp-server.cjs"


class TestLatestPermissionContract:
    """The rendering contract's source/field scope: ${latest:...} is a native config.yaml
    mcp_servers source only. ``allow_latest`` is off by default, so a package declaration (or any
    other caller) leaves the placeholder literal instead of globbing the filesystem."""

    def test_latest_stays_literal_without_allow_latest(self, tmp_path):
        cache = _plugin_cache(tmp_path, "15.13.0", "15.15.2")
        template = f"${{latest:{cache / '*' / 'scripts' / 'mcp-server.cjs'}}}"
        rendered = _interpolate_env_vars(template)
        assert str(rendered) == template
        assert getattr(rendered, "missed", False) is True
        assert _interpolate_env_vars(template, allow_latest=True) == str(
            cache / "15.15.2" / "scripts" / "mcp-server.cjs")

    def test_package_declaration_path_in_server_identity_does_not_resolve_latest(self, tmp_path, monkeypatch):
        """TUI ownership compare (methods_tools_plugin_servers._server_identity) renders a
        package declaration through the shared interpolator; the default-off allow_latest flag
        keeps ${latest:...} literal there, so a package cannot probe the filesystem."""
        from importlib import import_module

        from tui_gateway import methods_tools_plugin_servers as plugin_servers

        cache = _plugin_cache(tmp_path, "15.13.0", "15.15.2")
        pattern = f"${{latest:{cache / '*' / 'scripts' / 'mcp-server.cjs'}}}"
        monkeypatch.setitem(vars(plugin_servers), "_tools_mod", import_module)
        identity = plugin_servers._server_identity({"command": "/usr/bin/node", "args": [pattern]})
        assert identity == ("/usr/bin/node", (pattern,), "")
