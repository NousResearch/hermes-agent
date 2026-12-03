"""
Tests for hermes_cli.mcp_config — ``hermes mcp`` subcommands.

These tests mock the MCP server connection layer so they run without
any actual MCP servers or API keys.
"""

import argparse
import os
from pathlib import Path

import pytest
from tools.mcp import config as _mcp_config


def _set_interactive_stdin(monkeypatch, *, is_tty: bool = True) -> None:
    from unittest.mock import MagicMock

    mock_stdin = MagicMock()
    mock_stdin.isatty.return_value = is_tty
    monkeypatch.setattr("tools.mcp.oauth.sys.stdin", mock_stdin)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _isolate_config(tmp_path, monkeypatch):
    """Redirect all config I/O to a temp directory."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(
        "hermes_cli.config.get_hermes_home", lambda: tmp_path
    )
    config_path = tmp_path / "config.yaml"
    env_path = tmp_path / ".env"
    monkeypatch.setattr(
        "hermes_cli.config.get_config_path", lambda: config_path
    )
    monkeypatch.setattr(
        "hermes_cli.config.get_env_path", lambda: env_path
    )
    return tmp_path


def _make_args(**kwargs):
    """Build a minimal argparse.Namespace."""
    defaults = {
        "name": "test-server",
        "url": None,
        "mcp_command": None,
        "args": None,
        "auth": None,
        "preset": None,
        "env": None,
        "mcp_action": None,
    }
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def _seed_config(tmp_path: Path, mcp_servers: dict):
    """Write a config.yaml with the given mcp_servers."""
    import hermes_yaml as yaml

    config = {"mcp_servers": mcp_servers, "_config_version": 9}
    config_path = tmp_path / "config.yaml"
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f)


class FakeTool:
    """Mimics an MCP tool object returned by the SDK."""

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description


# ---------------------------------------------------------------------------
# Tests: cmd_mcp_list
# ---------------------------------------------------------------------------

class TestMcpList:

    def test_list_with_servers(self, tmp_path, capsys):
        _seed_config(tmp_path, {
            "ink": {
                "url": "https://mcp.ml.ink/mcp",
                "enabled": True,
                "tools": {"include": ["create_service", "get_service"]},
            },
            "github": {
                "command": "npx",
                "args": ["@mcp/github"],
                "enabled": False,
            },
        })
        from hermes_cli.mcp_config import cmd_mcp_list

        cmd_mcp_list()
        out = capsys.readouterr().out
        assert "ink" in out
        assert "github" in out
        assert "2 selected" in out  # ink has 2 in include
        assert "disabled" in out  # github is disabled

    def test_list_enabled_default_true(self, tmp_path, capsys):
        """Server without explicit enabled key defaults to enabled."""
        _seed_config(tmp_path, {
            "myserver": {"url": "https://example.com/mcp"},
        })
        from hermes_cli.mcp_config import cmd_mcp_list

        cmd_mcp_list()
        out = capsys.readouterr().out
        assert "myserver" in out
        assert "enabled" in out


# ---------------------------------------------------------------------------
# Tests: cmd_mcp_remove
# ---------------------------------------------------------------------------

class TestMcpRemove:
    def test_remove_existing_server(self, tmp_path, capsys, monkeypatch):
        _seed_config(tmp_path, {
            "myserver": {"url": "https://example.com/mcp"},
        })
        monkeypatch.setattr("builtins.input", lambda _: "y")
        from hermes_cli.mcp_config import cmd_mcp_remove

        cmd_mcp_remove(_make_args(name="myserver"))

        out = capsys.readouterr().out
        assert "Removed" in out

        # Verify config updated
        from hermes_cli.config import load_config

        config = load_config()
        assert "myserver" not in config.get("mcp_servers", {})


    def test_remove_cleans_oauth_tokens(self, tmp_path, capsys, monkeypatch):
        _seed_config(tmp_path, {
            "oauth-srv": {"url": "https://example.com/mcp", "auth": "oauth"},
        })
        monkeypatch.setattr("builtins.input", lambda _: "y")
        # Also patch get_hermes_home in the mcp_config module namespace
        monkeypatch.setattr(
            "hermes_cli.mcp_config.get_hermes_home", lambda: tmp_path
        )

        # Create a fake token file
        token_dir = tmp_path / "mcp-tokens"
        token_dir.mkdir()
        token_file = token_dir / "oauth-srv.json"
        token_file.write_text("{}", encoding="utf-8")

        from hermes_cli.mcp_config import cmd_mcp_remove

        cmd_mcp_remove(_make_args(name="oauth-srv"))
        assert not token_file.exists()


# ---------------------------------------------------------------------------
# Tests: cmd_mcp_add
# ---------------------------------------------------------------------------

class TestMcpAdd:

    def test_add_http_server_all_tools(self, tmp_path, capsys, monkeypatch):
        """Add an HTTP server, accept all tools."""
        fake_tools = [
            FakeTool("create_service", "Deploy from repo"),
            FakeTool("list_services", "List all services"),
        ]

        def mock_probe(name, config, **kw):
            return [(t.name, t.description) for t in fake_tools]

        monkeypatch.setattr(
            "hermes_cli.mcp_config._probe_single_server", mock_probe
        )
        # No auth, accept all tools
        inputs = iter(["n", ""])  # no auth needed, enable all
        monkeypatch.setattr("builtins.input", lambda _: next(inputs))

        from hermes_cli.mcp_config import cmd_mcp_add

        cmd_mcp_add(_make_args(name="ink", url="https://mcp.ml.ink/mcp"))
        out = capsys.readouterr().out
        assert "Saved" in out
        assert "2/2 tools" in out

        # Verify config written
        from hermes_cli.config import load_config

        config = load_config()
        assert "ink" in config.get("mcp_servers", {})
        assert config["mcp_servers"]["ink"]["url"] == "https://mcp.ml.ink/mcp"


    def test_add_stdio_server_with_env(self, tmp_path, capsys, monkeypatch):
        """Stdio servers can persist explicit environment variables."""
        fake_tools = [FakeTool("search", "Search repos")]

        def mock_probe(name, config, **kw):
            assert config["env"] == {
                "MY_API_KEY": "secret123",
                "DEBUG": "true",
            }
            return [(t.name, t.description) for t in fake_tools]

        monkeypatch.setattr(
            "hermes_cli.mcp_config._probe_single_server", mock_probe
        )
        monkeypatch.setattr("builtins.input", lambda _: "")

        from hermes_cli.mcp_config import cmd_mcp_add

        cmd_mcp_add(_make_args(
            name="github",
            mcp_command="npx",
            args=["@mcp/github"],
            env=["MY_API_KEY=secret123", "DEBUG=true"],
        ))
        out = capsys.readouterr().out
        assert "Saved" in out

        from hermes_cli.config import load_config

        config = load_config()
        srv = config["mcp_servers"]["github"]
        assert srv["env"] == {
            "MY_API_KEY": "secret123",
            "DEBUG": "true",
        }

    def test_add_warns_when_env_lands_in_args(self, capsys, monkeypatch):
        """Warn when a trailing ``--env KEY=VALUE`` was swallowed by ``--args``.

        ``--args`` uses ``nargs=REMAINDER`` (so child flags like ``-y`` pass
        through), which greedily consumes every following token — including a
        ``--env KEY=VALUE`` typed *after* ``--args``.  The value never reaches
        the server's ``env:`` block (a silent credential footgun, issue #68944).
        Since ``--args`` is documented as "must be the last option", surface a
        warning instead of misfiling the value silently.
        """
        fake_tools = [FakeTool("search", "Search repos")]

        def mock_probe(name, config, **kw):
            return [(t.name, t.description) for t in fake_tools]

        monkeypatch.setattr(
            "hermes_cli.mcp_config._probe_single_server", mock_probe
        )
        monkeypatch.setattr("builtins.input", lambda _: "")

        from hermes_cli.mcp_config import cmd_mcp_add

        # Reporter's argv: `--env GITHUB_PAT=xxx` typed after `--args`, so
        # REMAINDER captured it into args and env stayed empty.
        cmd_mcp_add(_make_args(
            name="github",
            mcp_command="npx",
            args=["-y", "@mcp/github", "--env", "GITHUB_PAT=xxx"],
            env=None,
        ))
        out = capsys.readouterr().out
        assert "--env" in out and "--args" in out
        assert "environment variable" in out

    def test_add_warns_even_when_a_correct_env_precedes_args(
        self, capsys, monkeypatch
    ):
        """A correct ``--env`` before ``--args`` must not mask a trailing one.

        ``--env A=1 --args -y pkg --env B=2`` parses to ``env=['A=1']`` with
        ``B=2`` still stranded in the child argv — the same silent loss, just
        with one variable working.  Gating the warning on "no env parsed"
        would re-create the reported bug here, so it is deliberately ungated.
        """
        fake_tools = [FakeTool("search", "Search repos")]

        def mock_probe(name, config, **kw):
            return [(t.name, t.description) for t in fake_tools]

        monkeypatch.setattr(
            "hermes_cli.mcp_config._probe_single_server", mock_probe
        )
        monkeypatch.setattr("builtins.input", lambda _: "")

        from hermes_cli.mcp_config import cmd_mcp_add

        cmd_mcp_add(_make_args(
            name="github",
            mcp_command="npx",
            args=["-y", "@mcp/github", "--env", "STRANDED=xxx"],
            env=["WORKING=yes"],
        ))
        out = capsys.readouterr().out
        assert "environment variable" in out

        # The correctly-placed variable is still persisted as-is.
        from hermes_cli.config import load_config

        srv = load_config()["mcp_servers"]["github"]
        assert srv["env"] == {"WORKING": "yes"}

    def test_add_no_warning_when_env_legitimately_in_args(
        self, capsys, monkeypatch
    ):
        """A container runtime's own ``--env`` mid-args must not trip the warning.

        ``docker run ... --env FOO=bar <image>`` legitimately carries ``--env``
        inside the passthrough argv, followed by the image name — not trailing.
        The footgun heuristic keys on a *trailing* ``--env KEY=VALUE`` with no
        real env parsed, so this must stay quiet.
        """
        fake_tools = [FakeTool("search", "Search repos")]

        def mock_probe(name, config, **kw):
            return [(t.name, t.description) for t in fake_tools]

        monkeypatch.setattr(
            "hermes_cli.mcp_config._probe_single_server", mock_probe
        )
        monkeypatch.setattr("builtins.input", lambda _: "")

        from hermes_cli.mcp_config import cmd_mcp_add

        docker_argv = ["run", "-i", "--rm", "--env", "FOO=bar", "some/image"]
        cmd_mcp_add(_make_args(
            name="dockermcp",
            mcp_command="docker",
            args=list(docker_argv),
            env=None,
        ))
        out = capsys.readouterr().out
        assert "environment variable" not in out

        # Pins the core design decision: the guard never rewrites argv, so
        # docker's own --env stays in args and no env: block is invented.
        from hermes_cli.config import load_config

        srv = load_config()["mcp_servers"]["dockermcp"]
        assert srv["args"] == docker_argv
        assert "env" not in srv

    def test_real_parser_swallows_env_into_args_and_handler_warns(
        self, capsys, monkeypatch
    ):
        """End-to-end: real argv → real parser → handler warns.

        Every other test here hands ``cmd_mcp_add`` a hand-built Namespace,
        which *assumes* rather than demonstrates the parser behavior the whole
        fix rests on.  This one drives the actual parser built by
        ``build_mcp_parser`` with the argv from the issue report, so the
        regression is pinned at the layer where it originates:

        * if ``--args`` ever stops using ``nargs=REMAINDER``, ``--env`` would
          populate ``args.env`` and the first two assertions fail;
        * if the guard is dropped, the last one fails.

        A Namespace-only test cannot catch the first case.
        """
        import argparse as _argparse

        from hermes_cli.subcommands.mcp import build_mcp_parser

        parser = _argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest="command")
        build_mcp_parser(subparsers, cmd_mcp=lambda _args: None)

        parsed = parser.parse_args([
            "mcp", "add", "github",
            "--command", "npx",
            "--args", "-y", "@mcp/github", "--env", "GITHUB_PAT=xxx",
        ])

        # The bug itself: REMAINDER ate the --env pair, env stayed empty.
        assert parsed.args == ["-y", "@mcp/github", "--env", "GITHUB_PAT=xxx"]
        # Note the real parser gives `[]` here, not the `None` the hand-built
        # Namespaces above use — `--env` is declared `nargs="*", default=[]`.
        # `cmd_mcp_add` treats both as empty, but the discrepancy is exactly
        # the kind of drift a Namespace-only suite cannot see.
        assert parsed.env == []

        fake_tools = [FakeTool("search", "Search repos")]
        monkeypatch.setattr(
            "hermes_cli.mcp_config._probe_single_server",
            lambda name, config, **kw: [
                (t.name, t.description) for t in fake_tools
            ],
        )
        monkeypatch.setattr("builtins.input", lambda _: "")

        from hermes_cli.mcp_config import cmd_mcp_add

        cmd_mcp_add(parsed)
        out = capsys.readouterr().out
        assert "--env" in out and "--args" in out
        assert "Hermes environment variable" in out

    def test_real_parser_reporter_argv_with_trailing_hermes_flag_warns(
        self, capsys, monkeypatch
    ):
        """The confirmed reporter argv from #68944: a Hermes flag follows the pair.

        ``--connect-timeout 90`` after ``--env NOTION_TOKEN=...`` is swallowed
        by REMAINDER too, so the env pair is no longer the last thing in argv.
        The guard must still fire; only a non-Hermes token (e.g. a docker image)
        after the pair keeps it quiet.
        """
        import argparse as _argparse

        from hermes_cli.subcommands.mcp import build_mcp_parser

        parser = _argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest="command")
        build_mcp_parser(subparsers, cmd_mcp=lambda _args: None)

        tail = [
            "-y", "@notionhq/notion-mcp-server",
            "--env", "NOTION_TOKEN=xxx", "--connect-timeout", "90",
        ]
        parsed = parser.parse_args(
            ["mcp", "add", "notion", "--command", "npx", "--args", *tail]
        )
        assert parsed.args == tail
        assert parsed.connect_timeout is None

        monkeypatch.setattr(
            "hermes_cli.mcp_config._probe_single_server",
            lambda name, config, **kw: [("search", "Search")],
        )
        monkeypatch.setattr("builtins.input", lambda _: "")

        from hermes_cli.config import load_config
        from hermes_cli.mcp_config import cmd_mcp_add

        cmd_mcp_add(parsed)
        out = capsys.readouterr().out
        assert "Hermes environment variable" in out
        assert "If the command takes its own --env, this is fine" in out
        # Still a diagnostic only: argv is stored exactly as typed.
        assert load_config()["mcp_servers"]["notion"]["args"] == tail

    def test_legitimate_trailing_child_env_warns_but_is_not_rewritten(
        self, capsys, monkeypatch
    ):
        """A child command that legitimately *ends* in ``--env K=V`` still warns.

        This is the known false positive, pinned deliberately rather than
        papered over: a wrapper whose last tokens are an env pair is
        shape-identical to the footgun, and no heuristic over argv alone can
        separate them — only the user knows the intent.

        What makes the false positive harmless is the two properties asserted
        below: the message is phrased conditionally ("if the command takes its
        own --env, this is fine"), and **argv is passed through unchanged**
        with no ``env:`` block invented.  A future change that turns this
        warning into an extraction — the approach taken by the sibling PRs on
        #68944 — would break this test, which is the point.
        """
        fake_tools = [FakeTool("search", "Search repos")]
        monkeypatch.setattr(
            "hermes_cli.mcp_config._probe_single_server",
            lambda name, config, **kw: [
                (t.name, t.description) for t in fake_tools
            ],
        )
        monkeypatch.setattr("builtins.input", lambda _: "")

        from hermes_cli.mcp_config import cmd_mcp_add

        child_argv = ["run", "--rm", "some/image", "--env", "CHILD_ONLY=1"]
        cmd_mcp_add(_make_args(
            name="wrapper",
            mcp_command="docker",
            args=list(child_argv),
            env=None,
        ))

        out = capsys.readouterr().out
        # Warned (unavoidable) — but conditionally, not as an accusation.
        assert "Hermes environment variable" in out
        assert "If the command takes its own --env, this is fine" in out

        # And, crucially, nothing was touched.
        from hermes_cli.config import load_config

        srv = load_config()["mcp_servers"]["wrapper"]
        assert srv["args"] == child_argv
        assert "env" not in srv

    def test_add_preset_fills_transport(self, tmp_path, capsys, monkeypatch):
        """A preset fills in command/args when no explicit transport given."""
        monkeypatch.setattr(
            "hermes_cli.mcp_config._MCP_PRESETS",
            {"testmcp": {"command": "npx", "args": ["-y", "test-mcp-server"], "display_name": "Test MCP"}},
        )
        fake_tools = [FakeTool("do_thing", "Does a thing")]

        def mock_probe(name, config, **kw):
            assert name == "myserver"
            assert config["command"] == "npx"
            assert config["args"] == ["-y", "test-mcp-server"]
            assert "env" not in config
            return [(t.name, t.description) for t in fake_tools]

        monkeypatch.setattr(
            "hermes_cli.mcp_config._probe_single_server", mock_probe
        )
        monkeypatch.setattr("builtins.input", lambda _: "")

        from hermes_cli.mcp_config import cmd_mcp_add
        from hermes_cli.config import read_raw_config

        cmd_mcp_add(_make_args(name="myserver", preset="testmcp"))
        out = capsys.readouterr().out
        assert "Saved" in out

        config = read_raw_config()
        srv = config["mcp_servers"]["myserver"]
        assert srv["command"] == "npx"
        assert srv["args"] == ["-y", "test-mcp-server"]
        assert "env" not in srv


# ---------------------------------------------------------------------------
# Tests: cmd_mcp_test
# ---------------------------------------------------------------------------

class TestMcpTest:


    def test_exit_codes_distinguish_failure_from_unknown_server(self, tmp_path, capsys, monkeypatch):
        """0 connected, 1 connection failed, 3 not in config — never argparse's 2, never a silent 0."""
        _seed_config(tmp_path, {"ink": {"url": "https://mcp.ml.ink/mcp"}})
        from hermes_cli.mcp_config import cmd_mcp_test

        monkeypatch.setattr("hermes_cli.mcp_config._probe_single_server", lambda name, cfg, **kw: [])
        assert cmd_mcp_test(_make_args(name="ink")) == 0

        def failing_probe(name, cfg, **kw):
            raise RuntimeError("Server returned an error response")

        monkeypatch.setattr("hermes_cli.mcp_config._probe_single_server", failing_probe)
        assert cmd_mcp_test(_make_args(name="ink")) == 1
        assert cmd_mcp_test(_make_args(name="doesnotexist")) == 3
        assert "not found in config" in capsys.readouterr().out

    def test_transport_line_masks_url_query_credentials(self, tmp_path, capsys, monkeypatch):
        """``Transport: HTTP →`` prints the rendered URL; a ``?userToken=`` key must not reach stdout (#133713)."""
        secret = "OPAQUE" + "k" * 24
        _seed_config(tmp_path, {"penpot": {"url": f"http://127.0.0.1:9001/mcp/stream?userToken={secret}"}})
        from hermes_cli.mcp_config import cmd_mcp_test

        monkeypatch.setattr("hermes_cli.mcp_config._probe_single_server", lambda name, cfg, **kw: [])
        assert cmd_mcp_test(_make_args(name="penpot")) == 0
        out = capsys.readouterr().out
        assert secret not in out
        assert "http://127.0.0.1:9001/mcp/stream?userToken=***" in out

    def test_cli_dispatcher_forwards_test_exit_code(self, tmp_path, monkeypatch):
        """``hermes mcp test`` reaches ``main()`` with the handler's code (the dispatcher used to drop it)."""
        _seed_config(tmp_path, {"ink": {"url": "https://mcp.ml.ink/mcp"}})
        from hermes_cli.main import cmd_mcp

        def failing_probe(name, cfg, **kw):
            raise RuntimeError("boom")

        monkeypatch.setattr("hermes_cli.mcp_config._probe_single_server", failing_probe)
        assert cmd_mcp(_make_args(name="ink", mcp_action="test")) == 1
        assert cmd_mcp(_make_args(name="doesnotexist", mcp_action="test")) == 3
        assert cmd_mcp(_make_args(mcp_action="list")) is None

    def test_probe_uses_configured_connect_timeout(self, monkeypatch):
        """OAuth-capable probes must not hard-code a short 30s timeout."""
        import asyncio
        from hermes_cli import mcp_config
        from tools.mcp import discovery as _mcp_discovery
        from tools.mcp import lifecycle as _mcp_lifecycle
        from tools.mcp import loop as _mcp_loop

        captured = {}

        class FakeServer:
            _tools = []

            async def shutdown(self):
                captured["shutdown"] = True

        async def fake_connect(name, config):
            return FakeServer()

        def fake_run_on_mcp_loop(coro, timeout):
            captured["outer_timeout"] = timeout
            return asyncio.run(coro)

        async def fake_wait_for(awaitable, timeout):
            captured["inner_timeout"] = timeout
            return await awaitable

        monkeypatch.setattr(_mcp_loop, "_ensure_mcp_loop", lambda: None)
        monkeypatch.setattr(_mcp_lifecycle, "_stop_mcp_loop_if_idle", lambda: None)
        monkeypatch.setattr(_mcp_discovery, "_connect_server", fake_connect)
        monkeypatch.setattr(_mcp_loop, "_run_on_mcp_loop", fake_run_on_mcp_loop)
        monkeypatch.setattr(mcp_config.asyncio, "wait_for", fake_wait_for)

        assert mcp_config._probe_single_server(
            "supabase", {"connect_timeout": 300}
        ) == []
        assert captured["inner_timeout"] == 300.0
        assert captured["outer_timeout"] == 310.0
        assert captured["shutdown"] is True


# ---------------------------------------------------------------------------
# Tests: env var interpolation
# ---------------------------------------------------------------------------

class TestEnvVarInterpolation:


    def test_interpolate_cursor_env_prefix(self, monkeypatch):
        """Cursor-style ${env:VAR} resolves the same secret as ${VAR}."""
        monkeypatch.setenv("MY_KEY", "secret123")
        from tools.mcp.config import _interpolate_env_vars

        assert _interpolate_env_vars("Bearer ${env:MY_KEY}") == "Bearer secret123"


    def test_env_ref_name_strips_prefix(self):
        from tools.mcp.common import _env_ref_name

        assert _env_ref_name("env:API_KEY") == "API_KEY"
        assert _env_ref_name("API_KEY") == "API_KEY"
        assert _env_ref_name(" env:API_KEY ") == "API_KEY"


class TestContextVarInterpolation:
    """Cursor-style context variables: ${userHome}, ${workspaceFolder},
    ${workspaceFolderBasename}, ${pathSeparator}, ${/}."""

    def test_user_home(self):
        import os

        from tools.mcp.config import _interpolate_env_vars

        assert _interpolate_env_vars("${userHome}") == os.path.expanduser("~")

    def test_path_separator_and_slash_shorthand(self):
        import os

        from tools.mcp.config import _interpolate_env_vars

        assert _interpolate_env_vars("${pathSeparator}") == os.sep
        assert _interpolate_env_vars("${/}") == os.sep

    def test_workspace_folder_and_basename(self, monkeypatch):

        monkeypatch.setattr(
            _mcp_config, "_workspace_folder", lambda: "/srv/projects/myapp"
        )
        assert _mcp_config._interpolate_env_vars("${workspaceFolder}") == (
            "/srv/projects/myapp"
        )
        assert _mcp_config._interpolate_env_vars(
            "${workspaceFolderBasename}"
        ) == "myapp"

    def test_workspace_folder_falls_back_to_cwd(self, monkeypatch):
        import os

        from terminal_backends import workspace_paths as file_tools_paths
        from tools.mcp.config import _workspace_folder

        monkeypatch.setattr(
            file_tools_paths, "_authoritative_workspace_root", lambda task_id="default": None
        )
        assert _workspace_folder() == os.getcwd()

    def test_mixed_string_with_env_and_context_vars(self, monkeypatch):
        import os


        monkeypatch.setenv("MY_TOKEN", "tok-1")
        monkeypatch.setattr(_mcp_config, "_workspace_folder", lambda: "/ws/app")
        result = _mcp_config._interpolate_env_vars(
            "${userHome}${/}.cache${/}${workspaceFolderBasename}-${MY_TOKEN}"
        )
        home = os.path.expanduser("~")
        assert result == f"{home}{os.sep}.cache{os.sep}app-tok-1"

    def test_context_names_are_case_sensitive(self, monkeypatch):
        """${USERHOME} is NOT a context var — it keeps env-var semantics
        (literal placeholder when unset)."""
        monkeypatch.delenv("USERHOME", raising=False)
        from tools.mcp.config import _interpolate_env_vars

        assert _interpolate_env_vars("${USERHOME}") == "${USERHOME}"

    def test_unknown_ref_keeps_literal_placeholder(self, monkeypatch):
        monkeypatch.delenv("NOT_A_REAL_VAR_XYZ", raising=False)
        from tools.mcp.config import _interpolate_env_vars

        assert _interpolate_env_vars("${NOT_A_REAL_VAR_XYZ}") == (
            "${NOT_A_REAL_VAR_XYZ}"
        )

    def test_context_vars_in_nested_config(self, monkeypatch):
        import os

        from tools.mcp import config as _mcp_config

        monkeypatch.setattr(_mcp_config, "_workspace_folder", lambda: "/ws/app")
        cfg = {
            "command": "npx",
            "args": ["-y", "server-fs", "${workspaceFolder}"],
            "cwd": "${workspaceFolder}",
            "env": {"CACHE": "${userHome}${/}.cache"},
            "headers": {"X-Ws": "${workspaceFolderBasename}"},
        }
        out = _mcp_config._interpolate_env_vars(cfg)
        home = os.path.expanduser("~")
        assert out["args"][2] == "/ws/app"
        assert out["cwd"] == "/ws/app"
        assert out["env"]["CACHE"] == f"{home}{os.sep}.cache"
        assert out["headers"]["X-Ws"] == "app"


# ---------------------------------------------------------------------------
# Tests: probe-path env resolution (#37792)
# ---------------------------------------------------------------------------

class TestProbeEnvResolution:
    """The probe path must resolve ``${ENV}`` before connecting, so the
    discovery probe behaves like runtime tool loading. Regression for #37792
    where `hermes mcp add --auth header` sent a literal
    ``Authorization: Bearer ${MCP_X_API_KEY}`` and got 401."""

    def test_resolve_interpolates_header(self, monkeypatch):
        from hermes_cli.mcp_config import _resolve_mcp_server_config

        monkeypatch.setenv("MCP_N8N_API_KEY", "jwt-token-xyz")
        resolved = _resolve_mcp_server_config({
            "url": "http://localhost:5678/mcp-server/http",
            "headers": {"Authorization": "Bearer ${MCP_N8N_API_KEY}"},
        })
        assert resolved["headers"]["Authorization"] == "Bearer jwt-token-xyz"

    def test_active_secret_scope_does_not_load_dotenv_into_process_env(
        self, tmp_path, monkeypatch
    ):
        from agent.secret_scope import reset_secret_scope, set_secret_scope
        from hermes_cli.mcp_config import _resolve_mcp_server_config

        monkeypatch.setenv("MCP_SHARED_API_KEY", "default-secret")
        token = set_secret_scope({"MCP_SHARED_API_KEY": "profile-secret"})
        try:
            resolved = _resolve_mcp_server_config({
                "headers": {"Authorization": "Bearer ${MCP_SHARED_API_KEY}"},
            })
        finally:
            reset_secret_scope(token)

        assert resolved["headers"]["Authorization"] == "Bearer profile-secret"
        assert os.environ["MCP_SHARED_API_KEY"] == "default-secret"


    def test_probe_resolves_before_connect(self, monkeypatch):
        """_probe_single_server must pass the RESOLVED config to _connect_server."""
        import hermes_cli.mcp_config as mc

        monkeypatch.setenv("MCP_N8N_API_KEY", "jwt-token-xyz")

        seen = {}

        class _FakeTool:
            name = "do_thing"
            description = "a tool"

        class _FakeServer:
            _tools = [_FakeTool()]

            async def shutdown(self):
                return None

        async def _fake_connect(name, config):
            seen["config"] = config
            return _FakeServer()

        monkeypatch.setattr("tools.mcp.discovery._connect_server", _fake_connect)

        tools = mc._probe_single_server("n8n", {
            "url": "http://localhost:5678/mcp-server/http",
            "headers": {"Authorization": "Bearer ${MCP_N8N_API_KEY}"},
        })

        assert tools == [("do_thing", "a tool")]
        assert seen["config"]["headers"]["Authorization"] == "Bearer jwt-token-xyz"

    def test_probe_propagates_explicit_connect_timeout_to_config(self, monkeypatch):
        """An explicit `connect_timeout=` override (e.g. `hermes mcp login`'s 315s, extended so a
        user has time to finish an OAuth browser flow) must reach `config["connect_timeout"]` —
        that's what tools/mcp/transport.py::_negotiate_session bounds session.initialize()
        with. Left stale at its unrelated 60s default, the still-pending OAuth callback wait gets
        cancelled mid-flow well before the caller's intended deadline."""
        import hermes_cli.mcp_config as mc

        seen = {}

        class _FakeServer:
            _tools = []

            async def shutdown(self):
                return None

        async def _fake_connect(name, config):
            seen["config"] = config
            return _FakeServer()

        monkeypatch.setattr("tools.mcp.discovery._connect_server", _fake_connect)

        mc._probe_single_server(
            "travelermd", {"url": "https://mcp.traveler.md/mcp", "auth": "oauth"}, connect_timeout=315.0
        )

        assert seen["config"]["connect_timeout"] == 315.0


class TestProbeCapabilityGating:
    """The ``details`` probe must not fire prompts/list or resources/list at
    servers that either disabled them in config or never advertised them.

    Regression for the Unreal MCP server case: it answers
    ``Call to unknown method "prompts/list"``, so an unconditional probe logged
    a hard error and ``tools.prompts: false`` (the documented workaround) had no
    effect because the probe never consulted config or capabilities.
    """

    class _FakeTool:
        name = "do_thing"
        description = "a tool"

    class _Caps:
        def __init__(self, prompts=None, resources=None):
            self.prompts = prompts
            self.resources = resources

    class _InitResult:
        def __init__(self, caps):
            self.capabilities = caps

    def _make_server(self, called, caps):
        outer = self

        class _Result(list):
            @property
            def prompts(self):
                return self

            @property
            def resources(self):
                return self

        class _Session:
            async def list_prompts(self_inner):
                called.append("prompts")
                return _Result()

            async def list_resources(self_inner):
                called.append("resources")
                return _Result()

        class _FakeServer:
            _tools = [outer._FakeTool()]
            session = _Session()
            initialize_result = outer._InitResult(caps)

            async def shutdown(self_inner):
                return None

        return _FakeServer()

    def _run_probe(self, monkeypatch, config, caps):
        import hermes_cli.mcp_config as mc

        called: list[str] = []

        async def _fake_connect(name, cfg):
            return self._make_server(called, caps)

        monkeypatch.setattr("tools.mcp.discovery._connect_server", _fake_connect)
        details: dict = {}
        mc._probe_single_server("srv", config, details=details)
        return called, details

    def test_config_disables_prompts_probe(self, monkeypatch):
        # Server advertises both, but user turned prompts off.
        caps = self._Caps(prompts=object(), resources=object())
        called, _details = self._run_probe(
            monkeypatch, {"url": "http://x/mcp", "tools": {"prompts": False}}, caps
        )
        assert "prompts" not in called
        assert "resources" in called


    def test_advertised_and_enabled_is_probed(self, monkeypatch):
        caps = self._Caps(prompts=object(), resources=object())
        called, _details = self._run_probe(monkeypatch, {"url": "http://x/mcp"}, caps)
        assert set(called) == {"prompts", "resources"}


class TestStripBearerPrefix:
    """Pasted tokens that already include ``Bearer `` would otherwise produce
    ``Bearer Bearer <jwt>`` once the header template adds its own prefix."""

    def test_bare_token_unchanged(self):
        from hermes_cli.mcp_config import _strip_bearer_prefix

        assert _strip_bearer_prefix("eyJabc123") == "eyJabc123"


class TestBearerAuthPersistence:
    def test_secret_and_header_are_persisted_separately(self):
        from hermes_cli.config import get_env_value
        from hermes_cli.mcp_config import _save_bearer_auth_token

        headers = _save_bearer_auth_token("My Server", "Bearer secret-value")

        assert headers == {
            "Authorization": "Bearer ${MCP_MY_SERVER_API_KEY}",
        }
        assert get_env_value("MCP_MY_SERVER_API_KEY") == "secret-value"

    def test_empty_token_is_rejected(self):
        from hermes_cli.mcp_config import _save_bearer_auth_token

        with pytest.raises(ValueError, match="Bearer token is required"):
            _save_bearer_auth_token("empty", "Bearer   ")


# ---------------------------------------------------------------------------
# Tests: config helpers
# ---------------------------------------------------------------------------

class TestConfigHelpers:
    def test_save_and_load_mcp_server(self, tmp_path):
        from hermes_cli.mcp_config import _save_mcp_server, _get_mcp_servers

        _save_mcp_server("mysvr", {"url": "https://example.com/mcp"})
        servers = _get_mcp_servers()
        assert "mysvr" in servers
        assert servers["mysvr"]["url"] == "https://example.com/mcp"


    def test_env_key_for_server(self):
        from hermes_cli.mcp_config import _env_key_for_server

        assert _env_key_for_server("ink") == "MCP_INK_API_KEY"
        assert _env_key_for_server("my-server") == "MCP_MY_SERVER_API_KEY"
        assert _env_key_for_server("my.server") == "MCP_MY_SERVER_API_KEY"
        assert _env_key_for_server("github/mcp") == "MCP_GITHUB_MCP_API_KEY"


# ---------------------------------------------------------------------------
# Tests: dispatcher
# ---------------------------------------------------------------------------

class TestDispatcher:
    def test_no_action_shows_list(self, tmp_path, capsys):
        from hermes_cli.mcp_config import mcp_command

        _seed_config(tmp_path, {})
        mcp_command(_make_args(mcp_action=None))
        out = capsys.readouterr().out
        assert "Commands:" in out or "No MCP servers" in out


# ---------------------------------------------------------------------------
# Tests: Task 7 consolidation — cmd_mcp_remove evicts manager cache,
# cmd_mcp_login forces re-auth
# ---------------------------------------------------------------------------


class TestMcpRemoveEvictsManager:
    def test_remove_evicts_in_memory_provider(self, tmp_path, capsys, monkeypatch):
        """After cmd_mcp_remove, the MCPOAuthManager no longer caches the provider."""
        _seed_config(tmp_path, {
            "oauth-srv": {"url": "https://example.com/mcp", "auth": "oauth"},
        })
        monkeypatch.setattr("builtins.input", lambda _: "y")
        monkeypatch.setattr(
            "hermes_cli.mcp_config.get_hermes_home", lambda: tmp_path
        )
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        _set_interactive_stdin(monkeypatch)

        from tools.mcp.oauth_manager import get_manager, reset_manager_for_tests
        reset_manager_for_tests()

        mgr = get_manager()
        mgr.get_or_build_provider(
            "oauth-srv", "https://example.com/mcp", None,
        )
        assert mgr._key("oauth-srv") in mgr._entries

        from hermes_cli.mcp_config import cmd_mcp_remove
        cmd_mcp_remove(_make_args(name="oauth-srv"))

        assert mgr._key("oauth-srv") not in mgr._entries


class TestMcpLogin:
    def test_login_rejects_unknown_server(self, tmp_path, capsys):
        _seed_config(tmp_path, {})
        from hermes_cli.mcp_config import cmd_mcp_login
        cmd_mcp_login(_make_args(name="ghost"))
        out = capsys.readouterr().out
        assert "not found" in out


    def test_login_false_success_no_token(self, tmp_path, capsys, monkeypatch):
        """Probe lists tools without auth (Google Drive), but no token landed.

        The server allows tools/list without auth (DCR 400'd), so the probe
        succeeds yet no OAuth token exists. Login must NOT claim success — it
        should warn and point the user at pre-registered client_id config.
        """
        _seed_config(tmp_path, {
            "googledrive": {
                "url": "https://drivemcp.googleapis.com/mcp/v1",
                "auth": "oauth",
            },
        })
        # Probe returns tools even though auth never completed.
        monkeypatch.setattr(
            "hermes_cli.mcp_config._probe_single_server",
            lambda name, cfg, connect_timeout=30: [
                ("search_files", "d"), ("read_file_content", "d"),
            ],
        )
        # No token file is created → _oauth_tokens_present() returns False.
        from hermes_cli.mcp_config import cmd_mcp_login

        cmd_mcp_login(_make_args(name="googledrive"))
        out = capsys.readouterr().out

        assert "no OAuth token was obtained" in out
        assert "Authenticated" not in out
        assert "client_id" in out

    def test_login_genuine_success_with_token(self, tmp_path, capsys, monkeypatch):
        """Probe lists tools AND a token exists → report real success."""
        _seed_config(tmp_path, {
            "realserver": {"url": "https://mcp.example.com/mcp", "auth": "oauth"},
        })
        token_dir = tmp_path / "mcp-tokens"

        # cmd_mcp_login wipes tokens before probing, then the real OAuth flow
        # writes a fresh token during the probe. Simulate that: the mocked
        # probe drops a token file, mirroring a successful authorization.
        seen = {}

        def mock_probe(name, cfg, connect_timeout=30):
            seen["connect_timeout"] = connect_timeout
            token_dir.mkdir(exist_ok=True)
            (token_dir / "realserver.json").write_text('{"access_token": "x"}', encoding="utf-8")
            return [("a", "d"), ("b", "d"), ("c", "d")]

        monkeypatch.setattr(
            "hermes_cli.mcp_config._probe_single_server", mock_probe
        )

        from hermes_cli.mcp_config import cmd_mcp_login

        cmd_mcp_login(_make_args(name="realserver"))
        out = capsys.readouterr().out

        assert "Authenticated — 3 tool(s) available" in out
        assert "no OAuth token" not in out
        # The login path must grant a human enough time to finish the browser
        # OAuth round-trip — far longer than the 30s probe default.
        assert seen["connect_timeout"] >= 180

    def test_login_clears_tokens_but_keeps_discovered_server_metadata(self, tmp_path, capsys, monkeypatch):
        """Re-login wipes the stale grant and client registration but spares ``.meta.json``: when the
        authorization server's metadata document cannot be re-fetched (a WAF-fronted split-host
        server), the cached ``authorization_endpoint`` is what keeps the announced authorize URL off
        the SDK's ``{mcp-origin}/authorize`` guess (#115329)."""
        _seed_config(tmp_path, {
            "tv": {"url": "https://mcp.example.com/mcp", "auth": "oauth"},
        })
        token_dir = tmp_path / "mcp-tokens"
        token_dir.mkdir()
        (token_dir / "tv.json").write_text('{"access_token": "stale"}', encoding="utf-8")
        (token_dir / "tv.client.json").write_text('{"client_id": "old"}', encoding="utf-8")
        (token_dir / "tv.meta.json").write_text(
            '{"issuer": "https://www.example.com", "authorization_endpoint": "https://www.example.com/oauth/authorize",'
            ' "token_endpoint": "https://www.example.com/oauth/token"}', encoding="utf-8")
        state_at_probe = {}

        def mock_probe(name, cfg, connect_timeout=30):
            state_at_probe.update({p.name: p.exists() for p in token_dir.glob("tv*")})
            state_at_probe["meta"] = (token_dir / "tv.meta.json").exists()
            (token_dir / "tv.json").write_text('{"access_token": "fresh"}', encoding="utf-8")
            return [("a", "d")]

        monkeypatch.setattr("hermes_cli.mcp_config._probe_single_server", mock_probe)
        from hermes_cli.mcp_config import cmd_mcp_login

        cmd_mcp_login(_make_args(name="tv"))

        assert state_at_probe["meta"] is True
        assert state_at_probe.get("tv.json") is None and state_at_probe.get("tv.client.json") is None
        assert "Authenticated — 1 tool(s) available" in capsys.readouterr().out


    def test_login_adopts_oauth_for_anonymous_url_server(self, tmp_path, capsys, monkeypatch):
        """A ``url``-only server that 401s at call time (MCP runtime auth challenge): login runs the
        OAuth flow with ``auth: oauth`` and persists it, instead of refusing with "remove + add".
        A header-authenticated server is still refused (its 401 means the configured token is wrong), and
        so is one whose bearer its app publishes at connect (``server_json`` liveness): it only looks anonymous."""
        _seed_config(tmp_path, {
            "callauth": {"url": "https://mcp.example.com/mcp"},
            "apikey": {"url": "https://k.example.com/mcp", "headers": {"x": "y"}},
            "appsrv": {"url": "http://127.0.0.1:9000/mcp"},
        })
        token_dir = tmp_path / "mcp-tokens"
        seen = {}

        def mock_probe(name, cfg, connect_timeout=30):
            seen[name] = cfg.get("auth")
            token_dir.mkdir(exist_ok=True)
            (token_dir / f"{name}.json").write_text('{"access_token": "x"}', encoding="utf-8")
            return [("gen", "d")]
        monkeypatch.setattr("hermes_cli.mcp_config._probe_single_server", mock_probe)
        from hermes_cli.agent_plugins import _clear_liveness, _set_liveness
        from hermes_cli.mcp_config import cmd_mcp_login, _get_mcp_servers

        cmd_mcp_login(_make_args(name="callauth"))
        out = capsys.readouterr().out
        assert seen["callauth"] == "oauth" and "Authenticated" in out
        assert _get_mcp_servers()["callauth"]["auth"] == "oauth"

        cmd_mcp_login(_make_args(name="apikey"))
        out = capsys.readouterr().out
        assert "not configured for OAuth" in out and "auth" not in _get_mcp_servers()["apikey"]

        _set_liveness("appsrv", {"kind": "server_json", "path": "/opt/app/server.json"})
        try:
            cmd_mcp_login(_make_args(name="appsrv"))
        finally:
            _clear_liveness("appsrv")
        out = capsys.readouterr().out
        assert "appsrv" not in seen and "Restart the app" in out, out
        assert "auth" not in _get_mcp_servers()["appsrv"]


# ---------------------------------------------------------------------------
# Tests: cmd_mcp_reauth (GH#36767)
# ---------------------------------------------------------------------------

class TestMcpReauth:
    def test_reauth_all_visits_only_oauth_servers_in_order(
        self, tmp_path, capsys, monkeypatch
    ):
        """--all re-auths every oauth server (skipping non-oauth), serially."""
        _seed_config(tmp_path, {
            "gh": {"url": "https://gh.example.com/mcp", "auth": "oauth"},
            "jira": {"url": "https://jira.example.com/mcp", "auth": "oauth"},
            "localstdio": {"command": "foo"},  # no url / no oauth → skipped
            "apikey": {"url": "https://k.example.com/mcp", "headers": {"x": "y"}},
        })
        visited = []
        monkeypatch.setattr(
            "hermes_cli.mcp_config._reauth_oauth_server",
            lambda name, cfg: visited.append(name) or True,
        )
        from hermes_cli.mcp_config import cmd_mcp_reauth

        cmd_mcp_reauth(_make_args(name=None, all=True))
        out = capsys.readouterr().out

        assert visited == ["gh", "jira"]
        assert "Re-authenticated 2/2 server(s)" in out

    def test_reauth_all_reports_partial_failures(self, tmp_path, capsys, monkeypatch):
        """A server that fails to re-auth is counted but doesn't abort the rest."""
        _seed_config(tmp_path, {
            "a": {"url": "https://a.example.com/mcp", "auth": "oauth"},
            "b": {"url": "https://b.example.com/mcp", "auth": "oauth"},
        })
        monkeypatch.setattr(
            "hermes_cli.mcp_config._reauth_oauth_server",
            lambda name, cfg: name == "a",  # only 'a' succeeds
        )
        from hermes_cli.mcp_config import cmd_mcp_reauth

        cmd_mcp_reauth(_make_args(name=None, all=True))
        out = capsys.readouterr().out

        assert "Re-authenticated 1/2 server(s)" in out


    def test_reauth_unknown_server(self, tmp_path, capsys):
        _seed_config(tmp_path, {
            "gh": {"url": "https://gh.example.com/mcp", "auth": "oauth"},
        })
        from hermes_cli.mcp_config import cmd_mcp_reauth

        cmd_mcp_reauth(_make_args(name="ghost", all=False))
        out = capsys.readouterr().out
        assert "not found" in out


def test_tool_filters_keeps_explicit_empty_include():
    """``include: []`` (block-all, as written by an all-unchecked picker) is a filter, not
    "no filter"; only an absent/non-list key is None (#12865)."""
    from hermes_cli.mcp_config import _tool_filters

    assert _tool_filters({"tools": {"include": []}}) == ([], None)
    assert _tool_filters({"tools": {"include": "bad", "exclude": ["x"]}}) == (None, ["x"])
    assert _tool_filters({}) == (None, None)
