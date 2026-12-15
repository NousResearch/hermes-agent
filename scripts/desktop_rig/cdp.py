"""The scenario API: one CDP session on a leg's renderer page, driven with real input events.

A scenario is a Python file defining ``run(leg)``; ``leg`` is a :class:`Leg`. Every capture
asserts the redesign shell first, so a leg that booted the classic shell fails loudly instead
of producing evidence nobody accepts.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

from websockets.sync.client import connect

REDESIGN = ("document.documentElement.dataset.shell === 'portal' && "
            "!!document.querySelector('[data-slot=\"global-nav\"]')")
CLICKABLE = "button,[role=button],a,[role=switch],[role=menuitem],[role=menuitemradio],[role=option],[role=tab],[role=link]"
# First-run surfaces a fresh rig home can show over the shell, in the order they appear.
# Matched case- and apostrophe-insensitively (the app renders curly quotes: "Let’s get to work").
FIRST_RUN_BUTTONS = ("I'll choose a provider later", "Make it yours", "Let's get to work", "Look around", "No thanks")
_FOLD = ".trim().toLowerCase().replace(/[\u2018\u2019\u02bc]/g, \"'\")"


class Leg:
    def __init__(self, name: str, ws_url: str, out_dir: Path, size: tuple[int, int]):
        self.name = name
        self.out_dir = out_dir
        self.shots: dict[str, str] = {}
        self.records: dict[str, object] = {}
        self._ws = connect(ws_url, max_size=128 * 1024 * 1024, open_timeout=20)
        self._next = 0
        width, height = size
        # Headless Electron lays out at ~444 px (or 0 x 0) until a metrics override, and the
        # override lives only as long as this socket: drive and shoot in one session.
        self.cdp("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)
        self.cdp("Emulation.setFocusEmulationEnabled", enabled=True)

    def close(self) -> None:
        self._ws.close()

    def cdp(self, method: str, **params) -> dict:
        self._next += 1
        self._ws.send(json.dumps({"id": self._next, "method": method, "params": params}))
        while True:
            msg = json.loads(self._ws.recv(timeout=90))
            if msg.get("id") == self._next:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def eval(self, expr: str):
        """Evaluate *expr* in the page (promises awaited) and return its JSON value."""
        res = self.cdp("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True, timeout=60000)
        if res.get("exceptionDetails"):
            raise RuntimeError(json.dumps(res["exceptionDetails"])[:1500])
        return res.get("result", {}).get("value")

    def wait_for(self, expr: str, timeout: float = 30, what: str = "") -> object:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = self.eval(expr)
            if value:
                return value
            time.sleep(0.3)
        raise TimeoutError(f"[{self.name}] timed out after {timeout:.0f}s waiting for {what or expr}")

    def assert_redesign_shell(self, timeout: float = 60) -> None:
        self.wait_for(REDESIGN, timeout, "the redesign shell (html[data-shell=portal] + [data-slot=global-nav])")

    def wait_text(self, text: str, timeout: float = 30) -> None:
        self.wait_for(f"document.body.innerText.includes({json.dumps(text)})", timeout, repr(text))

    def dom_text(self, selector: str) -> str | None:
        return self.eval(f"""(() => {{ const e = [...document.querySelectorAll({json.dumps(selector)})]
            .find(e => e.getBoundingClientRect().width > 0); return e ? e.innerText.trim() : null }})()""")

    def _center(self, finder: str) -> list[float] | None:
        return self.eval(f"""(() => {{ const e = {finder}; if (!e) return null; e.scrollIntoView({{block: 'center'}});
            const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()""")

    def _press(self, point: list[float]) -> None:
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            self.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="left", clickCount=1)

    def click(self, text: str | None = None, *, selector: str | None = None, timeout: float = 20) -> None:
        """Trusted mouse click on the last visible clickable whose text/aria-label equals *text*
        (case-insensitive, trimmed), or the first visible match of *selector*."""
        if selector:
            finder = f"[...document.querySelectorAll({json.dumps(selector)})].find(e => e.getBoundingClientRect().width > 0)"
        else:
            finder = (f"[...document.querySelectorAll({json.dumps(CLICKABLE)})].filter(e => e.getBoundingClientRect().width > 0 "
                      f"&& (e.innerText || e.getAttribute('aria-label') || '').trim().toLowerCase() === "
                      f"{json.dumps((text or '').lower())}).pop()")
        self.wait_for(f"(() => {{ const e = {finder}; return !!e }})()", timeout, f"clickable {text or selector!r}")
        point = self._center(finder)
        if point is None:
            raise RuntimeError(f"[{self.name}] {text or selector!r} left the DOM before the click")
        self._press(point)
        time.sleep(0.4)

    def goto(self, route: str) -> None:
        """Navigate the renderer's hash router, e.g. ``goto('/settings')``."""
        self.eval(f"location.hash = {json.dumps('#' + route)}")
        time.sleep(0.8)

    def switch_machine(self, label: str | None, timeout: float = 30) -> None:
        """Put this window on the saved connection named *label*, or on This device (the local
        connection) for ``None``, through the switcher's own action."""
        match = "x.kind === 'local'" if label is None else f"x.label === {json.dumps(label)}"
        self.eval(f"""(async () => {{ const c = await import('/src/store/connections.ts');
            const hit = c.$connectionsRegistry.get().connections.find(x => {match});
            if (!hit) throw new Error('no saved connection ' + {json.dumps(label)});
            await c.selectConnection(hit.id); return hit.id }})()""")
        self.wait_for(f"""(async () => {{ const c = await import('/src/store/connections.ts');
            const id = c.$activeConnectionId.get();
            const x = c.$connectionsRegistry.get().connections.find(x => x.id === id); return !!x && {match} }})()""",
                      timeout, f"window on {label!r}")
        time.sleep(1.5)

    def dismiss_first_run(self, rounds: int = 4) -> None:
        """Click through first-run cards a fresh home shows (onboarding, welcome, usage stats)
        until none is left; fails rather than letting a scenario shoot a card over the page."""
        want = json.dumps(FIRST_RUN_BUTTONS)
        for _ in range(rounds + 1):
            labels = self.eval(f"""(() => {{ const want = {want}.map(t => t{_FOLD});
                return [...document.querySelectorAll('button')].filter(e => e.getBoundingClientRect().width > 0)
                  .map(e => e.innerText.trim()).filter(t => want.includes(t{_FOLD})) }})()""")
            if not labels:
                return
            self.click(labels[0])  # the rendered text, so click()'s exact match finds it
            time.sleep(1.0)
        raise RuntimeError(f"[{self.name}] first-run cards still open after {rounds} clicks: {labels}")

    def record(self, key: str, value: object) -> None:
        self.records[key] = value

    def shot(self, name: str) -> str:
        """Full-window PNG ``<run>/shots/<leg>-<name>.png``; refuses outside the redesign shell."""
        self.assert_redesign_shell(timeout=10)
        time.sleep(0.5)
        data = self.cdp("Page.captureScreenshot", format="png")["data"]
        path = self.out_dir / f"{self.name}-{name}.png"
        path.write_bytes(base64.b64decode(data))
        self.shots[name] = str(path)
        return str(path)
