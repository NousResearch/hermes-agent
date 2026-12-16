"""``gateway.resume_recovery_note``: a profile's own wording for the resume recovery note.

Unset (or empty) keeps the built-in note byte for byte. Set, it is the note: ``{reason}``,
``{message}`` and ``{calls}`` are substituted, the unanswered-calls record and the user's new
message follow it when the template does not place them, and any other brace text stays literal.
Read for the profile owning the session, else the launch profile; a bad value or an unreadable
config.yaml is the built-in note, never an error.
"""

from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.run import _prepare_resume_pending_message, build_resume_recovery_note
from gateway.run_resume_evidence import unanswered_tool_calls_record
from gateway.session import SessionSource
from gateway.session_crash_resume import (
    crash_resume_message,
    crash_resume_scope,
    recovery_note_template,
    recovery_note_template_for_authority,
    recovery_note_template_for_source,
)

_HISTORY = [
    {"role": "user", "content": "buy one unit of SKU-7"},
    {"role": "assistant", "content": "", "tool_calls": [{"id": "call_order_1", "type": "function",
     "function": {"name": "submit_order", "arguments": '{"sku": "SKU-7", "qty": 1}'}}]},
]
_CALLS = unanswered_tool_calls_record(_HISTORY)

# The built-in note as shipped before the key existed (restart, interactive, no new message).
_BUILT_IN_RESTART = (
    "[System note: The previous turn was interrupted by a gateway restart; the gateway is now back online. "
    "Any restart/shutdown command in the history has already run — do NOT re-execute or verify it. "
    "Review the conversation history and CONTINUE the interrupted task, answering the latest unanswered "
    "user request to completion. You may briefly mention that the session was restored, but do not stop "
    "at a restore-only acknowledgement or ask a generic question about what to do next. "
    "Do NOT re-run tool calls whose results already appear in the history — resume from the first step that "
    "has no recorded result. A tool call with no recorded result has an UNKNOWN effect: inspect current state "
    "before retrying it. If the effect cannot be verified and retrying could duplicate an external or "
    "irreversible action, stop and ask the user one specific question about that step.]")


def _write(home, text):
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(text)


def _note_cfg(value):
    return f"gateway:\n  resume_recovery_note: {value}\n"


@pytest.fixture
def homes():
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import get_routing_process_hermes_home
    launch = get_routing_process_hermes_home()
    launch.mkdir(parents=True, exist_ok=True)
    return launch, get_profile_dir("coder")


# -- rendering --------------------------------------------------------------------------------------


def test_built_in_note_is_unchanged():
    assert build_resume_recovery_note("restart_timeout", "") == _BUILT_IN_RESTART


@pytest.mark.parametrize("template", [None, "", "   ", "\n\t"])
@pytest.mark.parametrize("reason", ["restart_timeout", "shutdown_timeout", "restart_interrupted", None])
@pytest.mark.parametrize("message", ["", "continue"])
@pytest.mark.parametrize("interactive", [True, False])
def test_unset_or_empty_template_is_the_built_in_note(template, reason, message, interactive):
    expected = build_resume_recovery_note(reason, message, interactive=interactive, history=_HISTORY)
    assert build_resume_recovery_note(
        reason, message, interactive=interactive, history=_HISTORY, template=template) == expected


@pytest.mark.parametrize("reason, phrase", [
    ("restart_timeout", "a gateway restart"), ("shutdown_timeout", "a gateway shutdown"),
    ("restart_interrupted", "a gateway interruption"), (None, "a gateway interruption"),
])
def test_template_substitutes_reason_and_message_and_keeps_other_braces(reason, phrase):
    template = "[Resumed after {reason}. New message: <{message}>. Keep {literal} and {0} as typed.]"
    note = build_resume_recovery_note(reason, "hi there", template=template)
    assert note == f"[Resumed after {phrase}. New message: <hi there>. Keep {{literal}} and {{0}} as typed.]"


def test_template_without_placeholders_is_used_verbatim():
    assert build_resume_recovery_note("restart_timeout", "", template="  Carry on.\n") == "  Carry on.\n"


def test_a_message_the_template_does_not_place_follows_the_note():
    """The person's new words always reach the model, after the note, as with the built-in note."""
    assert build_resume_recovery_note("restart_timeout", "stop that", template="Back after {reason}.") == (
        "Back after a gateway restart.\n\nstop that")


def test_placeholders_are_substituted_once():
    """Text the user typed is never itself expanded."""
    note = build_resume_recovery_note("restart_timeout", "say {reason} {calls}", template="{message} / {reason}")
    assert note == "say {reason} {calls} / a gateway restart"


def test_calls_placeholder_places_the_unanswered_calls_record():
    note = build_resume_recovery_note("restart_timeout", "", history=_HISTORY, template="Before{calls}\nAfter")
    assert _CALLS and "submit_order" in _CALLS
    assert note == f"Before{_CALLS}\nAfter"


def test_an_unplaced_calls_record_is_appended_to_the_note_text():
    note = build_resume_recovery_note("restart_timeout", "go on", history=_HISTORY, template="Resume ({reason}).")
    assert note == f"Resume (a gateway restart).{_CALLS}\n\ngo on"


def test_calls_placeholder_is_empty_and_nothing_is_appended_without_unanswered_calls():
    assert build_resume_recovery_note("restart_timeout", "", template="A{calls}B") == "AB"
    assert build_resume_recovery_note("restart_timeout", "", template="AB") == "AB"


def test_prepare_resume_pending_message_and_crash_resume_message_use_the_template():
    message, persisted = _prepare_resume_pending_message("restart_timeout", "", template="Resume {reason}.")
    assert message == persisted == "Resume a gateway restart."
    message, persisted = _prepare_resume_pending_message("restart_timeout", "hello", template="Resume.")
    assert (message, persisted) == ("Resume.\n\nhello", "hello")
    note, stored, kind = crash_resume_message(None, "", interactive=True, history=[], template="Again: {reason}")
    assert note == stored == "Again: a gateway interruption" and kind == "auto_continue"


# -- per-profile resolution -------------------------------------------------------------------------


def test_nothing_configured_is_the_built_in_note(homes):
    _launch, profile = homes
    assert recovery_note_template() is None
    assert recovery_note_template(profile) is None


def test_owning_profile_wins_over_the_launch_profile(homes):
    launch, profile = homes
    _write(launch, _note_cfg('"launch note"'))
    _write(profile, _note_cfg('"coder note {reason}"'))
    assert recovery_note_template(profile) == "coder note {reason}"
    assert recovery_note_template() == "launch note"
    assert recovery_note_template(launch) == "launch note"


@pytest.mark.parametrize("profile_cfg", [None, "", "gateway:\n  auto_resume_interrupted: true\n",
                                         _note_cfg("null"), _note_cfg("")])
def test_a_profile_that_sets_nothing_follows_the_launch_profile(homes, profile_cfg):
    launch, profile = homes
    _write(launch, _note_cfg('"launch note"'))
    if profile_cfg is not None:
        _write(profile, profile_cfg)
    assert recovery_note_template(profile) == "launch note"


@pytest.mark.parametrize("value", ['""', '"   "', "42", "true", "[a, b]", "{text: hi}"])
def test_an_empty_or_non_string_value_is_the_built_in_note(homes, value):
    launch, profile = homes
    _write(launch, _note_cfg('"launch note"'))
    _write(profile, _note_cfg(value))
    assert recovery_note_template(profile) is None


def test_an_unreadable_config_is_the_built_in_note(homes):
    launch, profile = homes
    _write(launch, _note_cfg('"launch note"'))
    _write(profile, "gateway: [resume_recovery_note: x\n")  # torn mid-edit write: not YAML
    assert recovery_note_template(profile) is None
    _write(profile, "")
    _write(launch, "gateway: [resume_recovery_note: x\n")
    assert recovery_note_template(profile) is None
    assert recovery_note_template() is None


def test_source_resolution_reads_the_owning_profile_and_never_raises(homes):
    launch, profile = homes
    _write(launch, _note_cfg('"launch note"'))
    _write(profile, _note_cfg('"coder note"'))
    runner = SimpleNamespace(_profile_name_for_source=lambda _source: None)
    owned = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", chat_type="dm", user_id="u1", profile="coder")
    launch_owned = SessionSource(platform=Platform.TELEGRAM, chat_id="c2", chat_type="dm", user_id="u1")
    assert recovery_note_template_for_source(runner, owned) == "coder note"
    assert recovery_note_template_for_source(runner, launch_owned) == "launch note"
    # A route that cannot be resolved is the built-in note, not the launch profile's and not an error.
    assert recovery_note_template_for_source(SimpleNamespace(), launch_owned) is None


def test_authority_resolution_reads_its_own_profile_and_never_raises(homes):
    _launch, profile = homes
    _write(profile, _note_cfg('"coder note"'))
    authority = SimpleNamespace(persistence=SimpleNamespace(scope=SimpleNamespace(profile_dir=profile)))
    assert recovery_note_template_for_authority(authority) == "coder note"
    assert recovery_note_template_for_authority(SimpleNamespace()) is None


# -- the turn runner's three note sites ---------------------------------------------------------------


def _turn(monkeypatch, message, *, profile="coder", resume_pending=True):
    from datetime import datetime

    from gateway.run_turn_runner import TurnRunner
    from gateway.turn_context import TurnContext
    monkeypatch.setattr("gateway.run._is_fresh_gateway_interruption", lambda *a, **k: True)
    entries = {"k1": SimpleNamespace(resume_pending=resume_pending, resume_reason="shutdown_timeout",
                                     last_resume_marked_at=datetime.now())}
    runner = SimpleNamespace(session_store=SimpleNamespace(_entries=entries), _delivery_adapter_for=lambda _s: None,
                             _profile_name_for_source=lambda _s: None)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", chat_type="dm", user_id="u1", profile=profile)
    ctx = TurnContext(message=message, context_prompt="", history=[], source=source, session_id="s1",
                      session_key="k1", run_generation=1)
    turn = TurnRunner(runner, ctx)
    turn._prepend_pending_note = lambda _attr: None
    return turn, ctx


@pytest.mark.parametrize("message, expected", [
    ("", f"Coder resumes after a gateway shutdown.{_CALLS}"),
    ("keep going", f"Coder resumes after a gateway shutdown.{_CALLS}\n\nkeep going"),
])
def test_resume_pending_turn_uses_the_owning_profiles_note(monkeypatch, homes, message, expected):
    launch, profile = homes
    _write(launch, _note_cfg('"launch note"'))
    _write(profile, _note_cfg('"Coder resumes after {reason}."'))
    turn, ctx = _turn(monkeypatch, message)
    persist, _ts = turn._prepare_turn_message(list(_HISTORY))
    assert ctx.message == expected
    assert persist == (message or expected)


def test_resume_pending_turn_without_config_keeps_the_built_in_note(monkeypatch, homes):
    turn, ctx = _turn(monkeypatch, "")
    turn._prepare_turn_message(list(_HISTORY))
    assert ctx.message == build_resume_recovery_note("shutdown_timeout", "", interactive=True, history=_HISTORY)


def test_crash_resumed_turn_uses_the_owning_profiles_note(monkeypatch, homes):
    _launch, profile = homes
    _write(profile, _note_cfg('"Lost turn ({reason}); check state first."'))
    turn, ctx = _turn(monkeypatch, "", resume_pending=False)
    with crash_resume_scope({"crash_resume_v1": {}}, "adm-1"):
        persist, _ts = turn._prepare_turn_message([])
    assert ctx.message == persist == "Lost turn (a gateway interruption); check state first."
