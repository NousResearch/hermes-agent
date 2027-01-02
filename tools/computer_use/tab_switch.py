"""One explicit browser tab switch ("switch to the budget tab") without a model request.

``gateway/hud_tab_turn.py`` hands over the user's own words. They are taken only when every one of them is understood
and the chat already controls a Chrome or Chromium window; anything else returns ``None`` before any input, and the
words go to the agent. The look and the click are ordinary computer_use calls: same plugins and ``approvals.tools``
rules, screen lease, call lock and approval scope. A refusal is the answer; the agent does not try again.
Success is claimed only from a new read in which the browser reports that tab as selected. A click whose result is
unknown is reported, never repeated.
"""

from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from dataclasses import dataclass, replace
from typing import Any, Callable

from tools.computer_use import observation, tool
from tools.computer_use.atspi_tabs import TabObjects, Tabs
from tools.computer_use.backend import UIElement
from tools.computer_use.cua_backend_parse import _is_real_app_window, _z_index_uninformative
from tools.computer_use.notebook import lookup

logger = logging.getLogger(__name__)

_CONFIRM_SECONDS = 2.0
_STRIP_DEPTH = 7  # the browser's own tabs; page contents mostly lie deeper, and walking them can take seconds

# ── The words ───────────────────────────────────────────────────────────────

_NUMBERS = {w: n for n, w in enumerate("one two three four five six seven eight nine ten".split(), 1)}
_ORDINALS = {w: n for n, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth".split(), 1)}
_EDGES = {"leftmost": 0, "rightmost": -1}
_COURTESY = r"(?:please|hey|ok|okay|now|hermes|thanks|thank you)"
_VERB = r"(?:(?:switch|go|change|jump|move) to|select|activate|focus(?: on)?|show(?: me)?)"
_TAB = r"(?:(?:browser|chrome) )?tab"
_SENTENCE = re.compile(rf"(?:{_COURTESY},? )*(?:(?P<verb>{_VERB}) )?(?:(?:the|my) )?(?P<what>.+?)(?:,? {_COURTESY})*")
_STEP = re.compile(rf"(next|previous) {_TAB}")
_PLACE = re.compile(rf"(?:(?P<word>{'|'.join([*_ORDINALS, *_EDGES])})|(?P<nth>[1-9]\d?)(?:st|nd|rd|th)) {_TAB}"
                    rf"|tab (?:number )?(?P<number>{'|'.join(_NUMBERS)}|[1-9]\d?)")
_NAME = re.compile(rf"{_TAB} (?:called|named|titled) (?P<after>.+)|(?P<before>.+?) {_TAB}")
# In a "name" any of these says more than a name: a second request, a correction, a position, another kind of tab.
_NOT_A_NAME = frozenset(
    "a an and or then but not no don't never if when all every both any this that these those it other another new "
    "current last next previous right left leftmost rightmost open close drag pin mute reload duplicate wait actually "
    "sorry mean stop cancel instead window incognito tab tabs i you".split()) | _ORDINALS.keys()


@dataclass(frozen=True)
class Command:
    """Exactly one is set: ``step`` from the open tab, ``place`` in the strip (-1 is the last), or a ``name``."""
    step: int = 0
    place: int | None = None
    name: tuple[str, ...] = ()


def _words(text: str) -> tuple[str, ...]:
    text = unicodedata.normalize("NFKC", text).casefold().replace("\u2019", "'")
    return tuple(re.findall(r"\w+(?:'\w+)*", text))


def parse(text: str) -> Command | None:
    """The one tab switch these words are, or ``None``. Punctuation inside them means a second clause or a question."""
    text = unicodedata.normalize("NFKC", text).casefold().replace("\u2019", "'").strip()
    said = _SENTENCE.fullmatch(re.sub(r'["\u201c\u201d]', "", text).rstrip(".!"))
    if said is None or len(text) > 200 or re.search(r"[?,;:!\n\u2026\u2014]|\.\s", said["what"]) or "?" in text:
        return None
    what = said["what"]
    if m := _STEP.fullmatch(what):
        return Command(step=1 if m[1] == "next" else -1)
    if not said["verb"]:
        return None  # "the budget tab" alone is only a mention
    if m := _PLACE.fullmatch(what):
        if m["word"] in _EDGES:
            return Command(place=_EDGES[m["word"]])
        number = m["nth"] or m["number"] or m["word"]
        return Command(place=(_NUMBERS.get(number) or _ORDINALS.get(number) or int(number)) - 1)
    m = _NAME.fullmatch(what)
    name = _words(m["after"] or m["before"]) if m else ()
    return Command(name=name) if name and not _NOT_A_NAME & set(name) else None


def _named(name: tuple[str, ...], title: str) -> bool:
    """Every word of the name is in the title, or it is there spaced differently ("git hub", "GitHub")."""
    there, joined = _words(title), "".join(name)
    return set(name) <= set(there) or any(
        "".join(there[i:j]) == joined for i in range(len(there)) for j in range(i + 1, len(there) + 1))


# ── The browser's tab strip ─────────────────────────────────────────────────

class _Unclear(Exception):
    """The agent has to look at the screen instead. Raised only while nothing was sent."""


class _Stopped(Exception):
    """The turn was stopped, or newer words arrived."""


@dataclass(frozen=True)
class Strip:
    titles: tuple[str, ...]   # left to right
    selected: int
    indices: tuple[int, ...]  # driver rows of this one read
    objects: Tabs | None = None  # the tabs themselves, unchanged from before this read until after it

    def still(self, before: Strip, want: int) -> bool:
        """Same tabs, same order, same one open, and the wanted one unchanged down to its title. Pages retitle
        themselves all the time, so another tab's title counts only where the tabs themselves cannot be told apart."""
        return (len(self.titles) == len(before.titles) and self.selected == before.selected
                and self.titles[want] == before.titles[want] and self.objects == before.objects
                and (self.objects is not None or self.titles == before.titles))


def read_strip(rows: list[UIElement]) -> Strip:
    """Order comes from the screen and has to agree with the browser's own order (not so in RTL or vertical strips)."""
    tabs = [e for e in rows if e.role == "page tab" and not e.attributes.get("in_web_content")]
    strips = {e.index for e in rows if e.role == "page tab list" and not e.attributes.get("in_web_content")}
    if any(e.role != "page tab" and e.attributes.get("parent_index") in strips for e in rows):
        raise _Unclear("tab group")  # some tabs may be folded away or listed deeper
    left = [e.bounds[0] for e in tabs]
    selected = [i for i, e in enumerate(tabs) if e.attributes.get("selected") is True]
    if (not tabs or len(selected) != 1 or len({e.attributes.get("parent_index") for e in tabs}) != 1
            or any(e.bounds[2] <= 0 or not e.label.strip() for e in tabs) or left != sorted(set(left))):
        raise _Unclear(f"{len(tabs)} tabs, {len(selected)} selected")
    # Chrome appends a figure that changes by itself to a tab's accessible name.
    titles = tuple(re.sub(r" - Memory usage - [\d.,]+ .?B$", "", e.label).strip() for e in tabs)
    return Strip(titles, selected[0], tuple(e.index for e in tabs))


def _pick(command: Command, strip: Strip) -> int:
    if command.name:
        hits = [i for i, title in enumerate(strip.titles) if _named(command.name, title)]
    else:
        place = command.place if command.place is not None else strip.selected + command.step
        hits = [len(strip.titles) - 1 if command.place == -1 else place]
    if len(hits) != 1 or not 0 <= hits[0] < len(strip.titles):
        raise _Unclear(f"{len(hits)} tabs fit")
    return hits[0]


def _shown(title: str, limit: int = 80) -> str:
    """A title is the page's own text: one short quoted line wherever it is repeated."""
    title = " ".join("".join(c if c.isprintable() else " " for c in title).split())
    return f"“{title if len(title) <= limit else title[:limit - 1] + '…'}”"


def _reason(result: Any) -> str:
    """What a refused call says about itself."""
    try:
        body = json.loads(result)
        return str(body.get("message") or body["error"])
    except (TypeError, ValueError, KeyError, AttributeError):
        return str(result)


# ── The switch ──────────────────────────────────────────────────────────────

def bound(session_id: str, task_id: str | None) -> dict[str, Any]:
    """The window this chat already controls (``pid``, ``window_id`` and, when known, ``app``), or an empty dict.
    Peek only: a chat that never used the desktop must not start a driver over the word "tab"."""
    # health: allow PLC0415 -- the device binding reaches terminal_tool's POSIX-only chain; this module is imported on Windows too
    from tools.user_device.binding import device_task_for
    with tool._backend_lock:
        backend = tool._backends.get(tool._scoped_sid(session_id, device_task_for(task_id)))
    target = getattr(backend, "_last_target", None)
    if not target or not callable(getattr(backend, "read_ax", None)):
        return {}
    app = getattr(backend, "_last_app", None)
    return {**target, **({"app": app} if isinstance(app, str) and app else {})}


class TabSwitch:
    """``call(args, execute)`` runs *execute* as one checked computer_use call of the turn's agent, or returns the
    refusal without running it. The look is a ``capture``, the switch a ``click``, each exactly once."""

    def __init__(self, command: Command, target: dict[str, Any], session_id: str, task_id: str | None,
                 halted: Callable[[], bool], call: Callable[[dict[str, Any], Callable[[dict[str, Any]], str]], Any]):
        self.command, self.session_id, self.task_id, self.halted, self.call = command, session_id, task_id, halted, call
        self.target: dict[str, int] = {k: target[k] for k in ("pid", "window_id")}
        self.app: str = target.get("app", "")
        self.sent = self.stopped = False
        self.refused = ""
        self._objects: TabObjects | None = None

    def run(self) -> str | None:
        """The reply, or ``None`` when nothing was sent and the agent should take the words."""
        found = self._checked("capture", {"mode": "ax"}, lambda: self._on_screen(self._look))
        if found is None or self.stopped or self.refused:
            return self._unfinished()
        strip, want = found
        if want == strip.selected:
            return f"Already on {_shown(strip.titles[want])}."
        click = {"element": strip.indices[want], "delivery_mode": "background"}
        return self._checked("click", click, lambda: self._approved_click(strip, want)) or self._unfinished()

    def _unfinished(self) -> str | None:
        if self.sent:
            return "I clicked the tab but could not check the result. I did not click again."
        if self.stopped:
            return "Stopped before anything was clicked."
        return f"I did not switch tabs: {self.refused}" if self.refused else None

    def _checked(self, action: str, extra: dict[str, Any], step: Callable[[], Any]) -> Any:
        """``step``'s result from inside one checked call; ``None`` when it was refused or did not finish."""
        args = {"action": action, **self.target, **({"app": self.app} if self.app else {}), **extra}
        ran: list[Any] = []

        def execute(final: dict[str, Any]) -> str:
            # A plugin may rewrite a call. This one can only do what the user's words said, so the agent takes over.
            ran.append(step() if final == args else None)
            if ran[0] is None:
                return json.dumps({"error": self._unfinished() or "Not a clear tab switch. Nothing was clicked."}, ensure_ascii=False)
            return json.dumps({"ok": True, "action": action}, ensure_ascii=False)

        try:
            result = self.call(dict(args), execute)
        except Exception as exc:  # health: allow BLE001 -- a plugin's own failure; whether input went out is ours to know
            logger.warning("tab switch: the %s call failed", action, exc_info=True)
            result = json.dumps({"error": type(exc).__name__}, ensure_ascii=False)
        if ran:
            return ran[0]
        self.stopped = self.halted()
        self.refused = f"computer use was refused. {_shown(_reason(result), 240)}"
        return None

    def _approved_click(self, strip: Strip, want: int) -> str | None:
        if self.halted():
            self.stopped = True
            return None
        # Asked outside the call lock, like any other click. Consent can take minutes: ``_click`` looks again.
        if tool._preflight("click", {**self._click_args(), "bound_label": strip.titles[want]}) is not None:
            self.stopped, self.refused = self.halted(), "the click was not approved."
            return None
        return self._on_screen(lambda backend, fence: self._click(backend, fence, strip, want))

    def _click_args(self) -> dict[str, Any]:
        return {**self.target, "delivery_mode": "background"}

    def _on_screen(self, step: Callable[[Any, Callable[[], None]], Any]) -> Any:
        """``step``'s result from inside computer_use's own lease, lock and fence; ``None`` when it did not finish."""
        done: list[Any] = []

        def call(backend: Any, fence: Callable[[], None], _session_id: str | None) -> dict[str, bool]:
            def live() -> None:
                fence()
                if self.halted():
                    self.stopped = True
                    raise _Stopped
            target, app = dict(getattr(backend, "_last_target", None) or {}), getattr(backend, "_last_app", None)
            if target != self.target:
                return {"done": False}
            try:
                done.append(step(backend, live))
            except (_Unclear, _Stopped, ValueError, RuntimeError) as exc:
                logger.info("tab switch not finished: %s", type(exc).__name__)
            finally:  # keep the window, but none of its row numbers: the agent has to look again
                backend._set_active_target(target)
                backend._last_app = app
            return {"done": True}

        result = tool.handle_computer_use({"action": "host_call", "run": call}, session_id=self.session_id, task_id=self.task_id)
        return done[0] if done and isinstance(result, dict) else None  # a refusal is text and voids what was read

    def _read(self, backend: Any, fence: Callable[[], None]) -> Strip:
        fence()
        if self._objects is None and (env := backend.local_env()) is not None:
            self._objects = TabObjects(self.target["pid"], env)
        before = self._objects.read() if self._objects else None
        read = backend.read_ax(**self.target, max_depth=_STRIP_DEPTH)
        strip = read_strip(read.capture.elements if read.capture else [])
        if before is not None and self._objects and self._objects.read() == before:
            strip = replace(strip, objects=before)
        fence()
        return strip

    def _require_not_in_page(self, backend: Any, fence: Callable[[], None]) -> None:
        """A page can have a tab of that name too; one too large to check raises."""
        fence()
        read = backend.read_ax(**self.target, query="page tab")
        if any(e.role == "page tab" and e.attributes.get("in_web_content") and _named(self.command.name, e.label)
               for e in (read.capture.elements if read.capture else [])):
            raise _Unclear("the page has such a tab")

    def _look(self, backend: Any, fence: Callable[[], None]) -> tuple[Strip, int]:
        fence()
        windows = backend.list_windows()
        window = lookup(windows, self.target)
        if not window or not re.search(r"chrom(?:e|ium)", str(window.get("app_name") or ""), re.IGNORECASE):
            raise _Unclear("not a Chrome window")
        self._require_in_front(windows, window)
        self.app = str(window["app_name"])  # a rule or plugin that judges the click can go by it
        strip = self._read(backend, fence)
        want = _pick(self.command, strip)
        if strip.objects is None and strip.titles.count(strip.titles[want]) > 1:
            raise _Unclear("tabs of the same title cannot be told apart")
        if self.command.name:
            self._require_not_in_page(backend, fence)
        return strip, want

    @staticmethod
    def _require_in_front(windows: list[dict[str, Any]], window: dict[str, Any] | None) -> None:
        """With another app over the browser, "next tab" may well mean that app's. The HUD itself is always on top."""
        real = [w for w in windows if not w.get("off_screen") and _is_real_app_window(w)
                and "hermes" not in str(w.get("app_name") or "").casefold()]
        if window not in real or (len(real) > 1 and _z_index_uninformative(real)) or max(
                real, key=lambda w: w["z_index"]) is not window:
            raise _Unclear("the browser is not in front")

    def _click(self, backend: Any, fence: Callable[[], None], strip: Strip, want: int) -> str | None:
        fresh = self._read(backend, fence)
        if self.command.name and fresh.titles[fresh.selected] != strip.titles[strip.selected]:
            self._require_not_in_page(backend, fence)  # the open tab may show another page by now
            fresh = self._read(backend, fence)
        anchor = lookup(observation.inventory(backend), self.target)
        if (not anchor or not fresh.still(strip, want) or _pick(self.command, fresh) != want
                or fresh.indices[want] != strip.indices[want]):  # the row that was checked is the row clicked
            raise _Unclear("the tabs changed since the approval")
        # Last, so that little time is left for another app to come up before the input.
        windows = backend.list_windows()
        self._require_in_front(windows, lookup(windows, self.target))
        # Every fence in there runs before the input, so one that raises means nothing was sent.
        receipt = json.loads(tool._do_run_steps(
            backend, {**self._click_args(), "steps": [{"action": "click", "element": fresh.indices[want]}]}, fence,
            self.session_id, expected_target=self.target, anchor=anchor))
        if self.stopped or not (receipt.get("completed") or receipt.get("steps") or " raised " in str(receipt.get("error"))):
            return None
        self.sent = True  # possibly: from here on only the screen can say what happened
        end = time.monotonic() + _CONFIRM_SECONDS
        while time.monotonic() < end:
            try:
                now = self._read(backend, fence)
            except (_Unclear, ValueError, RuntimeError):
                now = None  # mid-switch; look again within the same budget
            if now and now.selected == want and len(now.titles) == len(fresh.titles) and now.objects == fresh.objects:
                if self.command.name and not _named(self.command.name, now.titles[want]):
                    return f"I clicked {_shown(strip.titles[want])}, but that tab now shows {_shown(now.titles[want])}."
                return f"On {_shown(now.titles[want])}."
            time.sleep(0.1)
        return (f"I clicked {_shown(strip.titles[want])}, but could not confirm that it is the open tab now. "
                "I did not click again.")
