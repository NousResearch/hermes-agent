"""approvals.yolo_immediate / approvals.inline_yolo: /yolo without the queue, and inside a prompt."""
import queue
from types import SimpleNamespace

import pytest

import approval.gate as approval_module
from cli import HermesCLI
from hermes_cli.cli_tui import inline_commands
from hermes_cli.cli_tui_mixin import CLITuiMixin
from hermes_cli.yolo_inline import extract_inline_yolo, inline_yolo_enabled, yolo_immediate_enabled

SESSION_KEY = "test-cli-yolo-inline"
BOTH = {"approvals": {"yolo_immediate": True, "inline_yolo": True}}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
    monkeypatch.setattr(approval_module, "_YOLO_MODE_FROZEN", False)
    approval_module.clear_session(SESSION_KEY)
    yield
    approval_module.clear_session(SESSION_KEY)


def _yolo_on() -> bool:
    return bool(approval_module.is_session_yolo_enabled(SESSION_KEY))


# --- token extraction -------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("fix the build /yolo", "fix the build"),
    ("/yolo fix the build", "fix the build"),
    ("fix /yolo the build", "fix the build"),
    ("fix the build /YOLO", "fix the build"),
    ("line one\n/yolo\nline two", "line one\n\nline two"),
    ("keep  double  spaces /yolo", "keep  double  spaces"),
    ("run it /yolo /yolo", "run it"),
])
def test_extract_finds_standalone_token(text, expected):
    assert extract_inline_yolo(text) == (True, expected)


@pytest.mark.parametrize("text", [
    "/yolo",                      # only the command: stays the normal toggle
    "  /yolo  ",
    "/yolo /yolo",
    "explain the /yolo-mode flag",  # a different word
    "see docs/yolo for details",    # path segment
    "what does `/yolo` do?",       # inline code
    "```\nhermes /yolo\n```\nexplain this",  # fenced code
    "nothing to see here",
    "",
])
def test_extract_ignores_non_tokens(text):
    assert extract_inline_yolo(text) == (False, text)


@pytest.mark.parametrize("cfg, immediate, inline", [
    (None, False, False),
    ({}, False, False),
    ({"approvals": None}, False, False),
    ({"approvals": {"yolo_immediate": True}}, True, False),
    ({"approvals": {"inline_yolo": "on"}}, False, True),
    ({"approvals": {"yolo_immediate": "false", "inline_yolo": 0}}, False, False),
    (BOTH, True, True),
])
def test_config_flags(cfg, immediate, inline):
    assert yolo_immediate_enabled(cfg) is immediate
    assert inline_yolo_enabled(cfg) is inline


def test_defaults_enable_shortcuts_not_yolo():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["approvals"]["yolo_immediate"] is True
    assert DEFAULT_CONFIG["approvals"]["inline_yolo"] is True


# --- CLI behaviour ----------------------------------------------------------------------------

def _cli(config=None, running=False):
    stand = SimpleNamespace(session_id=SESSION_KEY, config=config or {}, _agent_running=running)
    stand._toggle_yolo = lambda enabled=None: HermesCLI._toggle_yolo(stand, enabled)
    stand._apply_inline_yolo = lambda text, require_busy=False: HermesCLI._apply_inline_yolo(
        stand, text, require_busy=require_busy)
    stand._busy_inline_command = lambda text, has_images, names: HermesCLI._busy_inline_command(
        stand, text, has_images, names)
    return stand


def test_toggle_yolo_accepts_forced_state():
    stand = _cli()
    HermesCLI._toggle_yolo(stand, True)
    HermesCLI._toggle_yolo(stand, True)  # forcing ON twice keeps it ON (no flip)
    assert _yolo_on()
    HermesCLI._toggle_yolo(stand)
    assert not _yolo_on()


def test_inline_yolo_enables_and_strips_when_configured():
    stand = _cli({"approvals": {"inline_yolo": True}})
    assert stand._apply_inline_yolo("delete the tmp dir /yolo") == "delete the tmp dir"
    assert _yolo_on()


def test_inline_yolo_never_turns_yolo_off():
    stand = _cli({"approvals": {"inline_yolo": True}})
    stand._toggle_yolo(True)
    assert stand._apply_inline_yolo("again /yolo") == "again"
    assert _yolo_on()


def test_inline_yolo_is_inert_when_not_configured():
    stand = _cli({})
    assert stand._apply_inline_yolo("delete the tmp dir /yolo") == "delete the tmp dir /yolo"
    assert not _yolo_on()


def test_inline_yolo_require_busy_waits_without_immediate():
    """Mid-turn without yolo_immediate: the token rides along to be applied when the prompt runs."""
    stand = _cli({"approvals": {"inline_yolo": True}}, running=True)
    assert stand._apply_inline_yolo("x /yolo", require_busy=True) == "x /yolo"
    assert not _yolo_on()


def test_inline_yolo_require_busy_applies_now_with_immediate():
    stand = _cli(BOTH, running=True)
    assert stand._apply_inline_yolo("x /yolo", require_busy=True) == "x"
    assert _yolo_on()


@pytest.mark.parametrize("cfg, running, expected", [
    (BOTH, True, True),
    ({"approvals": {"yolo_immediate": True}}, True, True),
    ({}, True, False),            # default: /yolo queues behind the turn as before
    (BOTH, False, False),         # idle: the normal process loop runs it right away anyway
])
def test_yolo_inline_route_predicate(cfg, running, expected):
    stand = _cli(cfg, running=running)
    assert HermesCLI._should_handle_yolo_command_inline(stand, "/yolo") is expected
    assert HermesCLI._should_handle_yolo_command_inline(stand, "/steer x") is False


def test_yolo_route_is_registered():
    assert ("_should_handle_yolo_command_inline", inline_commands._run_now) in inline_commands._ROUTES


class _Buf:
    def __init__(self, text):
        self.text = text
        self.history = []

    def reset(self, append_to_history=False):
        self.history.append(self.text)
        self.text = ""


def _submit_stand(cfg, running):
    stand = _cli(cfg, running=running)
    stand._attached_images = []
    stand._pending_input = queue.Queue()
    stand.busy_sent = []
    stand.commands_run = []
    stand._inline_pastes = lambda buf: None
    stand._tui_enter_while_busy = lambda text, images, payload: stand.busy_sent.append(text)

    def _enter_inline(event, text, has_images):
        if HermesCLI._should_handle_yolo_command_inline(stand, text, has_images=has_images):
            stand.commands_run.append(text)
            stand._toggle_yolo()
            return True
        return False
    stand._tui_enter_inline_command = _enter_inline
    event = SimpleNamespace(app=SimpleNamespace(invalidate=lambda: None))
    return stand, event


def test_submit_mid_turn_slash_yolo_applies_immediately():
    stand, event = _submit_stand(BOTH, running=True)
    CLITuiMixin._tui_submit_buffer(stand, event, _Buf("/yolo"))
    assert stand.commands_run == ["/yolo"] and _yolo_on()
    assert stand._pending_input.empty()  # not queued behind the turn


def test_submit_mid_turn_slash_yolo_still_queues_by_default():
    stand, event = _submit_stand({}, running=True)
    CLITuiMixin._tui_submit_buffer(stand, event, _Buf("/yolo"))
    assert stand._pending_input.get_nowait() == "/yolo" and not _yolo_on()


def test_submit_mid_turn_prompt_with_yolo_enables_and_routes_prompt():
    stand, event = _submit_stand(BOTH, running=True)
    buf = _Buf("now delete the cache /yolo")
    CLITuiMixin._tui_submit_buffer(stand, event, buf)
    assert _yolo_on()
    assert stand.busy_sent == ["now delete the cache"]
    assert buf.history == ["now delete the cache /yolo"]  # history keeps what was typed


def test_submit_idle_prompt_with_yolo_is_applied_when_processed():
    stand, event = _submit_stand(BOTH, running=False)
    CLITuiMixin._tui_submit_buffer(stand, event, _Buf("do it /yolo"))
    queued = stand._pending_input.get_nowait()
    assert queued == "do it /yolo"
    from hermes_cli.yolo_inline import ComposerPrompt
    assert isinstance(queued, ComposerPrompt)
    assert not _yolo_on()  # applied by _tui_process_one_input when the prompt runs
    assert stand._apply_inline_yolo("do it /yolo") == "do it" and _yolo_on()

def test_default_shortcuts_do_not_enable_session_until_requested():
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    stand = _cli(DEFAULT_CONFIG, running=True)
    assert stand._apply_inline_yolo("ordinary prompt", require_busy=True) == "ordinary prompt"
    assert not _yolo_on()
    assert stand._apply_inline_yolo("build /yolo", require_busy=True) == "build"
    assert _yolo_on()

@pytest.mark.parametrize("text", ["!echo /yolo", "/help /yolo", "/yolo !echo unsafe", "/yolo /reset"])
def test_token_never_promotes_local_commands(text):
    stand = _cli(BOTH)
    assert stand._apply_inline_yolo(text) == text
    assert not _yolo_on()
