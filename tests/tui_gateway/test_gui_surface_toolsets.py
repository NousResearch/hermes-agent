"""GUI capability follows the SESSION's client, not the backend's process env.

The desktop app is a client. It can drive a backend that Electron spawned
locally, one reached over SSH, one behind a plain URL+token, or Hermes Cloud —
and only the first two run with ``HERMES_DESKTOP=1`` in their environment.
Gating the pane/browser/reaction tools on that env var therefore stripped every
one of them from URL and cloud gateways, while the same backend still told the
model "You are chatting inside the Hermes desktop app".

These tests pin the contract that replaced it: eligibility is resolved from the
session's own ``source`` (``session.create``'s ``source: 'desktop'``), so the
answer is identical on every connection topology.
"""

import pytest

from tui_gateway import server
from tools.toolsets import TOOLSETS

GUI_TOOLS = {
    "annotate_preview",
    "desktop_preview",
    "drive_preview",
    "close_terminal",
    "focus_pane",
    "read_terminal",
    "read_window_below",
    "react_to_message",
    "show_tip",
    "gui_tour",
}


@pytest.fixture
def no_desktop_env(monkeypatch):
    """A backend nobody told about the desktop — i.e. every remote gateway."""
    monkeypatch.delenv("HERMES_DESKTOP", raising=False)
    monkeypatch.delenv("HERMES_DESKTOP_TERMINAL", raising=False)
    monkeypatch.delenv("HERMES_TUI_TOOLSETS", raising=False)
    return monkeypatch


class TestDesktopUiToolset:

    def test_stays_off_the_core_tool_list(self):
        """Core ships on every API call — a GUI-only tool must not be there."""
        from tools.toolsets import _HERMES_CORE_TOOLS

        assert GUI_TOOLS.isdisjoint(_HERMES_CORE_TOOLS)

    def test_no_platform_bundle_carries_it(self):
        """Messaging/CLI bundles must not pick these up by listing them."""
        for name, spec in TOOLSETS.items():
            if name == "desktop_ui":
                continue
            assert GUI_TOOLS.isdisjoint(set(spec.get("tools") or ())), name


class TestSurfaceResolution:
    def test_desktop_session_gets_them_with_no_desktop_env(self, no_desktop_env):
        """THE regression: a desktop client on a remote/cloud backend."""
        assert "desktop_ui" in server._gui_surface_toolsets("desktop")

    def test_tui_session_does_not(self, no_desktop_env):
        assert "desktop_ui" not in server._gui_surface_toolsets("tui")

    def test_desktop_env_alone_does_not_grant_them(self, no_desktop_env):
        """A desktop-spawned backend serving a TUI session stays clean.

        The embedded terminal pane runs `hermes --tui` against this same
        backend; env-keyed gating handed it GUI tools it cannot answer.
        """
        no_desktop_env.setenv("HERMES_DESKTOP", "1")
        assert "desktop_ui" not in server._gui_surface_toolsets("tui")

    def test_project_tools_ride_on_every_gui_surface(self, no_desktop_env):
        for platform in ("desktop", "tui"):
            assert "project" in server._gui_surface_toolsets(platform)


class TestResolverPlumbing:
    def test_posture_path_folds_in_the_session_surface(self, no_desktop_env):
        """Focus-mode returns early — the surface toolsets must survive it."""
        import agent.coding_context as cc

        no_desktop_env.setattr(cc, "coding_selection", lambda **_: ["coding"])

        assert server._load_enabled_toolsets("desktop") == [
            "catalog",
            "coding",
            "desktop_ui",
            "project",
        ]
        assert server._load_enabled_toolsets("tui") == ["coding", "project"]

    def test_config_path_folds_in_the_session_surface(self, no_desktop_env):
        import agent.coding_context as cc
        import hermes_cli.config as config_mod

        no_desktop_env.setattr(cc, "coding_selection", lambda **_: None)
        no_desktop_env.setattr(
            config_mod, "load_config", lambda: {"platform_toolsets": {"cli": ["memory"]}}
        )

        desktop = server._load_enabled_toolsets("desktop")
        tui = server._load_enabled_toolsets("tui")

        assert desktop is not None and tui is not None
        assert "desktop_ui" in desktop
        assert "desktop_ui" not in tui

    def test_explicit_env_pin_still_wins(self, no_desktop_env):
        """HERMES_TUI_TOOLSETS is an operator override; surface can't re-add."""
        no_desktop_env.setenv("HERMES_TUI_TOOLSETS", "web,memory")

        assert server._load_enabled_toolsets("desktop") == ["web", "memory"]


class TestExplicitEmptySelection:
    """#82010: an explicitly saved empty platform_toolsets list is a zero-tool state.

    ``platform_toolsets.cli: []`` used to fall open — the resolver returned an empty set and
    the gateway converted it to None, which downstream means 'no restriction' (every
    toolset). Only an ABSENT key means that; the explicit empty list must return [].
    """

    @staticmethod
    def _config(no_desktop_env, platform_toolsets):
        import agent.coding_context as cc
        import hermes_cli.config as config_mod

        no_desktop_env.setattr(cc, "coding_selection", lambda **_: None)
        no_desktop_env.setattr(
            config_mod, "load_config", lambda: {"platform_toolsets": platform_toolsets}
        )

    def test_explicit_empty_list_yields_no_toolsets(self, no_desktop_env):
        self._config(no_desktop_env, {"cli": []})

        assert server._load_enabled_toolsets("desktop") == []
        assert server._load_enabled_toolsets("tui") == []

    def test_absent_key_keeps_the_default_selection(self, no_desktop_env):
        self._config(no_desktop_env, {})

        result = server._load_enabled_toolsets("tui")
        assert result  # the platform default applies — not the zero state, not None-as-all

    def test_named_selection_is_honored(self, no_desktop_env):
        self._config(no_desktop_env, {"cli": ["memory"]})

        result = server._load_enabled_toolsets("tui")
        assert result is not None
        assert "memory" in result
        assert "terminal" not in result


class TestConfigLoadFailure:
    """A config/resolver failure is a zero-tool state too: [] (with a notice), never None.

    None means 'no restriction' (every toolset), so the old ``except`` fallback turned a
    restriction that could not be read into the widest grant. ``platform_toolsets: oops``
    (a scalar where a mapping belongs) is a real trigger: the resolver raises on ``.get``.
    Same shape as the cron fix for #111380.
    """

    @staticmethod
    def _config(no_desktop_env, load_config, posture=None):
        import agent.coding_context as cc
        import hermes_cli.config as config_mod

        no_desktop_env.setattr(cc, "coding_selection", lambda **_: posture)
        no_desktop_env.setattr(config_mod, "load_config", load_config)

    def test_malformed_platform_toolsets_yields_no_toolsets(self, no_desktop_env, capsys):
        self._config(no_desktop_env, lambda: {"platform_toolsets": "oops"})

        assert server._load_enabled_toolsets("tui") == []
        # No client-surface fold-in either: the zero state is returned bare.
        assert server._load_enabled_toolsets("desktop") == []
        assert "starting with no tools" in capsys.readouterr().err

    def test_load_config_error_yields_no_toolsets(self, no_desktop_env, capsys):
        def unreadable():
            raise OSError("config.yaml is unreadable")

        self._config(no_desktop_env, unreadable)

        assert server._load_enabled_toolsets("tui") == []
        assert "config.yaml is unreadable" in capsys.readouterr().err

    def test_coding_posture_bypasses_unrelated_cli_config_error(self, no_desktop_env):
        """A resolved coding posture is a fixed narrow selection; it never reads platform_toolsets.cli."""
        self._config(no_desktop_env, lambda: {"platform_toolsets": "oops"}, posture=["coding"])

        assert server._load_enabled_toolsets("tui") == ["coding", "project"]

    def test_failing_coding_posture_still_fails_closed_on_config_error(self, no_desktop_env, capsys):
        """A posture that cannot be resolved falls through to the CLI config; a broken one stays []."""
        import agent.coding_context as cc

        def posture_unavailable(**_):
            raise RuntimeError("coding context unavailable")

        self._config(no_desktop_env, lambda: {"platform_toolsets": "oops"})
        no_desktop_env.setattr(cc, "coding_selection", posture_unavailable)

        assert server._load_enabled_toolsets("tui") == []
        assert "starting with no tools" in capsys.readouterr().err
