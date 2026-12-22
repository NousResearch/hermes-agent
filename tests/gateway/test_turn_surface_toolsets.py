"""The committed turn surface decides a turn's client-surface toolsets (#174473).

A session created in the TUI keeps its creation source (``tui``/``cli``) when the Desktop app
continues it, so the canonical policy's source-derived fold never gave that desktop turn
``desktop_ui``/``catalog``.  ``policy_turn_toolsets`` now folds the committed turn surface
(``surface_v1``) into the turn's toolsets: the Desktop client's surfaces add the client-surface
toolsets, a terminal surface leaves ``project`` only, and an explicit toolset pick stays as picked.
"""
import pytest

DESKTOP = {"project", "desktop_ui", "catalog"}


def _policy(source, config=None, **params):
    from gateway.session_policy import build_policy
    return build_policy({"source": source, "cwd": "/tmp", **params}, config or {})


@pytest.mark.parametrize("surface", ["desktop", "hud", "voice-live"])
def test_a_desktop_client_surface_gets_the_desktop_toolsets_on_a_tui_sourced_session(surface):
    from gateway.session_policy import turn_surface_toolsets
    policy = _policy("tui")
    enabled = list(policy.current_toolsets({}))
    assert "desktop_ui" not in enabled and "project" in enabled

    out = set(turn_surface_toolsets(enabled, policy, surface))

    assert DESKTOP <= out


def test_a_tui_surface_on_a_desktop_sourced_session_drops_the_desktop_toolsets():
    from gateway.session_policy import turn_surface_toolsets
    policy = _policy("gui")
    enabled = list(policy.current_toolsets({}))
    assert "desktop_ui" in enabled

    out = set(turn_surface_toolsets(enabled, policy, "tui"))

    assert "desktop_ui" not in out and "catalog" not in out
    assert "project" in out


def test_an_explicit_toolset_pick_is_not_rewritten():
    from gateway.session_policy import turn_surface_toolsets
    policy = _policy("tui", toolsets=["coding"])
    enabled = list(policy.current_toolsets({}))

    assert turn_surface_toolsets(enabled, policy, "desktop") == enabled


def test_no_committed_surface_keeps_the_policy_toolsets():
    from gateway.session_policy import turn_surface_toolsets
    policy = _policy("tui")
    enabled = list(policy.current_toolsets({}))

    assert turn_surface_toolsets(enabled, policy, None) == enabled


def test_policy_turn_toolsets_reads_the_committed_turn_surface():
    from gateway.session_policy import policy_turn_toolsets
    from gateway.session_surface import surface_turn_scope
    policy = _policy("tui")

    assert "desktop_ui" not in policy_turn_toolsets(None, policy, {}, "session-1")
    with surface_turn_scope({"surface": "desktop"}):
        assert "desktop_ui" in policy_turn_toolsets(None, policy, {}, "session-1")
    assert "desktop_ui" not in policy_turn_toolsets(None, policy, {}, "session-1")


def test_a_same_surface_turn_keeps_the_policy_toolsets():
    from gateway.session_policy import turn_surface_toolsets
    policy = _policy("gui")
    enabled = list(policy.current_toolsets({}))

    assert set(turn_surface_toolsets(enabled, policy, "desktop")) == set(enabled)
