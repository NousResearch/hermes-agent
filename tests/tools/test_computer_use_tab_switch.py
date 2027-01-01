"""A browser tab switch without a model request: which words qualify, and what is sent for them.

Runs through ``handle_computer_use`` with the real approval gate and desktop lease. Only the window is synthetic.
"""
import json

import pytest

from bots.desktop import lease
from tools.computer_use import atspi_tabs, tool
from tools.computer_use.atspi_tabs import TabObjects
from tools.computer_use.backend import ActionResult, CaptureResult
from tools.computer_use.cua_backend import CuaDriverBackend
from tools.computer_use.cua_backend_parse import _parse_elements_from_structured
from tools.computer_use.native_ax import AXRead
from tools.computer_use.tab_switch import Command, TabSwitch, bound, parse

SESSION, TARGET = "tab-switch", {"pid": 41, "window_id": 12}


@pytest.mark.parametrize("text, command", [
    ("Next tab.", Command(step=1)), ("please go to the previous browser tab", Command(step=-1)),
    ("Switch to the third tab, please", Command(place=2)), ("go to tab 12", Command(place=11)),
    ("show me the rightmost tab", Command(place=-1)), ("switch to my release notes tab", Command(name=("release", "notes"))),
    ('Hey Hermes, switch to the "docs.python.org" tab!', Command(name=("docs", "python", "org"))),
    ("activate the tab called Weekly Plan", Command(name=("weekly", "plan"))),
])
def test_one_explicit_switch_is_understood(text, command):
    assert parse(text) == command


@pytest.mark.parametrize("text", [
    "", "next", "next song", "the budget tab", "go to the tab", "switch to budget", "switch to a tab",
    "don't switch to the next tab", "do not go to the budget tab", "never go to the next tab",
    "can you switch to the next tab?", "what is on the next tab", "switch to the next tab?",
    "next tab and click save", "switch to the budget tab, then scroll down", "switch to the budget tab. Read it to me",
    "switch to the budget tab\nand summarize it", "switch to the inbox tab no the budget tab", "switch to budget and inbox tab",
    "close the next tab", "open a new tab", "switch to the new tab", "move the tab to the right", "duplicate the budget tab",
    "switch to the last tab", "switch to the other tab", "go to the left tab", "switch to that tab", "go back",
    "switch to the budget tab in a new window", "switch tabs", "go to the tab called budget and close it",
])
def test_anything_else_is_the_agents(text):
    assert parse(text) is None


class Chrome(CuaDriverBackend):
    def __init__(self):
        super().__init__()
        self.tabs, self.page_tabs, self.at, self.clicks, self.reads = ["Inbox", "Budget 2025", "Budget 2026"], [], 0, [], 0
        self.dead, self.app, self.over = False, "Google-chrome", []
        self.objects = [":1.7", "a", "b", "c"]  # None: this desktop cannot tell tabs apart

    def local_env(self):
        return {}

    def start(self):
        pass

    def stop(self):
        self.notebook.close()

    def list_windows(self):
        return [{"app_name": app, "pid": 50 + i, "window_id": 20 + i, "title": app, "z_index": 9 - i, "off_screen": False}
                for i, app in enumerate(self.over)] + [
            {**TARGET, "app_name": self.app, "title": "Chrome", "z_index": 1, "off_screen": False}]

    def sequence_blocked(self, target, *, foreground):
        return False

    def read_ax(self, *, query=None, **_):
        self.reads += 1
        rows = [{"element_index": 1, "role": "page tab list", "label": ""}] + [
            {"element_index": i + 2, "role": "page tab", "label": t, "parent_index": 1, "selected": i == self.at,
             "frame": {"x": 100 * i, "y": 0, "w": 90, "h": 30}} for i, t in enumerate(self.tabs)]
        if query:
            rows += [{"element_index": 90 + i, "role": "page tab", "label": t, "in_web_content": True}
                     for i, t in enumerate(self.page_tabs)]
        self._set_active_target(TARGET)
        return AXRead("s1", "full", {}, CaptureResult("ax", 0, 0, elements=_parse_elements_from_structured(rows)))

    def click(self, *, element=None, **_):
        self.clicks.append(element - 2)
        self.at = self.at if self.dead else element - 2
        return ActionResult(True, "click", effect="unverifiable")


@pytest.fixture
def chrome(monkeypatch):
    backend = Chrome()
    backend.on_prompt = lambda: "once"
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr(TabObjects, "read", lambda self: backend.objects and (tuple(backend.objects),))
    monkeypatch.setattr(tool, "_new_backend", lambda mode: backend)
    monkeypatch.setattr(tool, "_approval_callback", lambda *_a, **_k: backend.on_prompt())
    tool.handle_computer_use({"action": "list_windows"}, session_id=SESSION)
    backend.read_ax()
    try:
        yield backend
    finally:
        tool.release_computer_use_session(SESSION)
        lease.release()


def say(text, halted=lambda: False, call=lambda args, execute: execute(args)):
    return TabSwitch(parse(text), bound(SESSION, None), SESSION, None, halted, call).run()


def test_the_named_tab_is_clicked_once_and_reported_from_a_new_read(chrome):
    assert say("switch to the 2026 tab") == "On “Budget 2026”." and chrome.clicks == [2]
    assert say("previous tab") == "On “Budget 2025”." and chrome.clicks == [2, 1]
    assert say("switch to the second tab") == "Already on “Budget 2025”." and chrome.clicks == [2, 1]


@pytest.mark.parametrize("text, state", [
    ("switch to the budget tab", {}), ("switch to the payroll tab", {}), ("previous tab", {}), ("go to tab 9", {}),
    ("next tab", {"app": "Code"}), ("next tab", {"over": ["Code"]}), ("next tab", {"at": 7}),
    ("switch to the inbox tab", {"page_tabs": ["Inbox"], "at": 1})])
def test_an_unclear_target_goes_to_the_agent_before_any_question_or_input(chrome, text, state):
    vars(chrome).update(state)
    chrome.on_prompt = lambda: pytest.fail("asked")
    assert say(text) is None and not chrome.clicks


def test_the_hud_over_the_browser_does_not_hide_it(chrome):
    chrome.over = ["Hermes"]
    assert say("next tab") == "On “Budget 2025”."


def test_an_app_brought_in_front_while_the_card_is_open_gets_no_click_behind_it(chrome):
    _while_asked(chrome, over=["Code"])
    assert say("next tab") is None and not chrome.clicks
    chrome.over = []
    _while_asked(chrome, over=["Hermes"])  # where the card itself was answered
    assert say("next tab") == "On “Budget 2025”." and chrome.clicks == [1]


def test_nothing_is_sent_once_the_approved_situation_is_gone(chrome):
    stop = []
    chrome.on_prompt = lambda: "deny"
    assert "not approved" in say("next tab")
    chrome.on_prompt = lambda: stop.append(1) or "once"
    assert say("next tab", lambda: bool(stop)) == "Stopped before anything was clicked."
    chrome.on_prompt = lambda: chrome.tabs.insert(0, "Intruder") or "once"
    assert say("next tab") is None
    chrome.on_prompt = lambda: lease.acquire("person") and "once"
    assert say("next tab") is None
    lease.release("person")
    chrome.on_prompt = lambda: pytest.fail("asked")
    assert say("next tab") is None  # a handback needs a fresh look first
    assert not chrome.clicks


def _while_asked(chrome, **changes):
    chrome.on_prompt = lambda: vars(chrome).update(changes) or "once"


def test_other_tabs_may_retitle_themselves_while_the_card_is_open(chrome):
    _while_asked(chrome, tabs=["(3) Inbox", "Budget 2025", "Ticker 41"])
    assert say("switch to the 2025 tab") == "On “Budget 2025”." and chrome.clicks == [1]
    chrome.tabs = ["Inbox", "Inbox", "Inbox"]
    _while_asked(chrome, tabs=["Inbox", "News", "Inbox"])
    assert say("next tab") == "On “Inbox”." and chrome.clicks == [1, 2]  # a place, and the tabs are known


@pytest.mark.parametrize("text, changes", [
    ("switch to the 2025 tab", {"tabs": ["Inbox", "Payroll", "Budget 2026"]}),              # it shows something else
    ("switch to the 2025 tab", {"tabs": ["Budget 2025 copy", "Budget 2025", "Ticker"]}),    # no longer the only one
    ("switch to the 2025 tab", {"tabs": ["App", "Budget 2025", "x"], "page_tabs": ["2025"]}),  # the page has one now
    ("next tab", {"objects": [":1.7", "a", "c", "b"]}), ("next tab", {"objects": [":1.7", "a", "d", "c"]}),
    ("next tab", {"objects": [":1.9", "a", "b", "c"]}), ("next tab", {"at": 2}),
    ("next tab", {"objects": None}), ("go to tab 3", {"tabs": ["Inbox", "Budget 2025"], "objects": [":1.7", "a", "b"]}),
])
def test_a_moved_replaced_or_retitled_target_is_not_clicked(chrome, text, changes):
    _while_asked(chrome, **changes)
    assert say(text) is None and not chrome.clicks


def test_without_tab_identity_every_title_counts_and_twins_are_refused(chrome):
    chrome.objects = None
    assert say("next tab") == "On “Budget 2025”."
    _while_asked(chrome, tabs=["(1) Inbox", "Budget 2025", "Budget 2026"])
    assert say("next tab") is None
    chrome.tabs, chrome.on_prompt = ["Inbox", "News", "Inbox"], lambda: pytest.fail("asked")
    assert say("next tab") is None and chrome.clicks == [1]


def test_tab_objects_come_from_that_process_and_cover_every_window(monkeypatch, tmp_path):
    kids = {"root": ["w"], "w": ["doc", "box"], "box": ["strip"], "strip": ["t1", "t2"], "doc": ["page strip"], "v": ["box2"]}
    roles = {"doc": 95, "box": 39, "strip": 38, "page strip": 38, "box2": 39, "strip2": 38}

    def call(self, *args, bus=None):
        path, kind = args[1].rsplit("/", 1)[-1], args[3]
        if kind == "GetConnectionUnixProcessID":
            return [41 if args[5] == ":1.7" else 9]
        if args[0] == "org.a11y.atspi.Registry":
            return [[[":1.3", "x"], [":1.7", "x"]]]
        return {"GetAddress": ["unix:x"], "GetRole": [roles.get(path)],
                "GetChildren": [[[":1.7", k] for k in kids.get(path, [])]]}[kind]
    monkeypatch.setattr(TabObjects, "_call", call)
    monkeypatch.setattr(atspi_tabs.sys, "platform", "linux")
    (tmp_path / "busctl").touch(mode=0o755)
    env = {"PATH": str(tmp_path)}  # the driver's own PATH decides, not this process's
    tabs = TabObjects(41, env)
    assert tabs._busctl == (str(tmp_path / "busctl"),) and TabObjects(41, {}).read() is None
    assert tabs.read() == ((":1.7", "w"), ("t1", "t2")) and TabObjects(40, env).read() is None
    kids["root"].append("v")
    assert tabs.read() is None is tabs.read()  # a window whose strip is unknown could be the one that matters
    kids["box2"] = ["strip2"]
    assert tabs.read() == ((":1.7", "w", "v"), ("t1", "t2"), ())


@pytest.mark.parametrize("vetoed", ["capture", "click"])
def test_a_refused_call_is_the_answer_and_nothing_is_clicked(chrome, vetoed):
    seen = []

    def call(args, execute):
        seen.append(args)
        return json.dumps({"error": "blocked", "message": "Not in this window"}) if args["action"] == vetoed else execute(args)
    reads, chrome.on_prompt = chrome.reads, lambda: pytest.fail("asked")
    reply = say("next tab", call=call)
    assert "I did not switch tabs" in reply and "“Not in this window”" in reply and not chrome.clicks
    assert [a["action"] for a in seen] == (["capture"] if vetoed == "capture" else ["capture", "click"])
    assert (chrome.reads == reads) is (vetoed == "capture")  # a refused look read nothing
    if vetoed == "click":  # what a rule or plugin judges is the real target
        assert seen[1] == {"action": "click", **TARGET, "app": "Google-chrome", "element": 3, "delivery_mode": "background"}


def test_a_rewritten_call_is_not_carried_out(chrome):
    assert say("next tab", call=lambda args, execute: execute({**args, "element": 2})) is None and not chrome.clicks


def test_a_plugin_failing_after_the_click_does_not_hide_it(chrome):
    def call(args, execute):
        result = execute(args)
        if args["action"] == "click":
            raise OSError("plugin")
        return result
    assert say("next tab", call=call) == "On “Budget 2025”." and chrome.clicks == [1]


def test_an_uncertain_click_is_neither_repeated_nor_left_to_the_agent(chrome):
    chrome.dead = True
    assert "did not click again" in say("next tab")
    chrome.click = lambda **_: chrome.clicks.append("lost") or (_ for _ in ()).throw(OSError("driver gone"))
    assert "did not click again" in say("next tab")
    assert chrome.clicks == [1, "lost"]


def test_a_chat_without_a_window_starts_no_driver(chrome):
    assert bound(SESSION, None) and not bound("other-chat", None) and "other-chat" not in tool._backends


def test_host_call_does_not_exist_for_a_model():
    from tools.computer_use.schema import COMPUTER_USE_SCHEMA
    assert "host_call" not in json.dumps(COMPUTER_USE_SCHEMA)
    assert "unknown action" in json.loads(tool._dispatch(Chrome(), "host_call", {"run": "print(1)"}))["error"]
