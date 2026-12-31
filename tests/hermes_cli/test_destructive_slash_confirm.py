"""Tests for cli.HermesCLI._confirm_destructive_slash.

Drives the helper directly via __get__ on a SimpleNamespace stand-in so we
don't have to construct a full HermesCLI (which requires extensive setup).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch


def _bound(fn, instance):
    """Bind an unbound method to a stand-in instance."""
    return fn.__get__(instance, type(instance))


def _make_self(prompt_response):
    """Build a minimal stand-in 'self' for _confirm_destructive_slash."""
    from cli import HermesCLI

    self_ = SimpleNamespace(
        _app=None,
        _prompt_text_input=lambda _prompt: prompt_response,
        _prompt_text_input_modal=lambda **_kw: prompt_response,
    )
    self_._normalize_slash_confirm_choice = _bound(
        HermesCLI._normalize_slash_confirm_choice, self_,
    )
    return self_




def test_gate_on_choice_once_returns_once():
    """When the gate is on and the user picks '1', return 'once'."""
    from cli import HermesCLI

    self_ = _make_self(prompt_response="1")

    with patch(
        "hermes_cli.config.load_config",
        return_value={"approvals": {"destructive_slash_confirm": True}},
    ):
        result = _bound(HermesCLI._confirm_destructive_slash, self_)(
            "clear", "detail",
        )

    assert result == "once"






def test_gate_off_returns_once_without_prompting():
    """``approvals.destructive_slash_confirm: false`` skips the modal; red if the config is read elsewhere."""
    from cli import HermesCLI

    def _explode(*_a, **_kw):
        raise AssertionError("modal must not be invoked when the gate is off")

    self_ = SimpleNamespace(_app=None, _prompt_text_input=_explode, _prompt_text_input_modal=_explode)
    with patch(
        "hermes_cli.config.load_config",
        return_value={"approvals": {"destructive_slash_confirm": False}},
    ):
        result = _bound(HermesCLI._confirm_destructive_slash, self_)("clear", "detail")

    assert result == "once"



def test_gate_on_choice_always_persists_and_returns_always():
    """User picks 'always' → returns 'always' AND
    save_config_value('approvals.destructive_slash_confirm', False) was called."""
    from cli import HermesCLI

    self_ = _make_self(prompt_response="2")

    saves = []
    def _fake_save(key, value):
        saves.append((key, value))
        return True

    with patch(
        "hermes_cli.config.load_config",
        return_value={"approvals": {"destructive_slash_confirm": True}},
    ), patch("cli.save_config_value", _fake_save):
        result = _bound(HermesCLI._confirm_destructive_slash, self_)(
            "clear", "detail",
        )

    assert result == "always"
    assert ("approvals.destructive_slash_confirm", False) in saves








# ---------------------------------------------------------------------------
# Inline-skip escape hatch (issue #30768)
#
# Users on platforms where the prompt_toolkit modal doesn't dispatch keys
# (currently native Windows PowerShell) need a way to bypass the confirmation
# without flipping the config gate.  ``/reset now``, ``/new --yes``, ``/clear
# -y`` all skip the modal and return "once" immediately.
# ---------------------------------------------------------------------------


def test_split_destructive_skip_recognized_tokens():
    """``now``, ``--yes``, and ``-y`` are recognized as skip tokens."""
    from cli import HermesCLI

    assert HermesCLI._split_destructive_skip("/reset now") == ("", True)
    assert HermesCLI._split_destructive_skip("/clear --yes") == ("", True)
    assert HermesCLI._split_destructive_skip("/undo -y") == ("", True)


def test_title_override_replaces_the_destroys_header():
    """A caller-supplied title is shown instead of the shared "destroys" header."""
    from cli import HermesCLI

    self_ = _make_self(prompt_response="1")
    seen = {}

    def _fake_gated_confirm(_self, _command, _setting, **kwargs):
        seen.update(kwargs)
        return "once"

    with patch("hermes_cli.cli_modal_mixin._gated_confirm", _fake_gated_confirm):
        _bound(HermesCLI._confirm_destructive_slash, self_)("new", "detail", title="custom")
        assert seen["title"] == "custom"
        _bound(HermesCLI._confirm_destructive_slash, self_)("undo", "detail")
        assert "destroys conversation state" in seen["title"]


def test_new_and_clear_do_not_claim_history_is_discarded():
    """/new and /clear keep the old session in state.db (#161950); the prompt must say so."""
    from cli import HermesCLI

    for method, command in ((HermesCLI._cmd_new, "/new"), (HermesCLI._cmd_clear, "/clear")):
        calls = []
        self_ = SimpleNamespace(
            _split_destructive_skip=HermesCLI._split_destructive_skip,
            _confirm_destructive_slash=lambda *a, **kw: calls.append((a, kw)) and None,
        )
        assert _bound(method, self_)(command) is True
        (name, detail), kwargs = calls[0]
        assert "discarded" not in detail
        assert "/resume" in detail
        assert kwargs["title"] == f"⚠️  /{name} — starts a new session"
        assert "destroys" not in kwargs["title"]
