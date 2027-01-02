#!/usr/bin/env python3
"""Drive a real Chrome over CDP from a shell.

Use when the browser tool is unavailable, or when a task needs to act INSIDE
an authenticated page (a dashboard row menu, a consent screen) that exposes
no JSON endpoint.

Start Chrome first:
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \\
      --remote-debugging-port=9333 --user-data-dir=<profile-dir> \\
      --no-first-run --no-default-browser-check about:blank

Then:
    from cdp_drive import C
    c = C(port=9333)
    c.attach("example.com")           # or c.new_tab("https://...")
    print(c.js("document.title"))
    c.js("document.querySelector('button').click()")
"""
import json
import logging
import time
import urllib.request

logger = logging.getLogger(__name__)


class C:
    def __init__(self, port=9333):
        self.port = port
        self.ws = None
        self.sid = None
        self.mid = 0

    # ---- plumbing -------------------------------------------------
    def http(self, path):
        return json.loads(
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=8).read())

    def send(self, method, params=None, sid=None, timeout=40):
        from websocket import create_connection
        if self.ws is None:
            ver = self.http("/json/version")
            self.ws = create_connection(ver["webSocketDebuggerUrl"], timeout=timeout)
        self.mid += 1
        msg = {"id": self.mid, "method": method, "params": params or {}}
        if sid:
            msg["sessionId"] = sid
        self.ws.send(json.dumps(msg))
        while True:
            resp = json.loads(self.ws.recv())
            if resp.get("id") == self.mid:
                return resp

    # ---- targets ---------------------------------------------------
    def pages(self):
        return [t for t in self.http("/json/list") if t.get("type") == "page"]

    def attach(self, url_contains):
        """Attach to the first page whose URL contains url_contains."""
        tg = [t for t in self.pages() if url_contains in (t.get("url") or "")]
        if not tg:
            tg = [t for t in self.pages() if url_contains in (t.get("title") or "")]
        if not tg:
            raise RuntimeError(
                f"no page matching {url_contains!r}; open pages: "
                f"{[t.get('url') for t in self.pages()]}")
        r = self.send("Target.attachToTarget",
                      {"targetId": tg[0]["id"], "flatten": True})
        self.sid = r["result"]["sessionId"]
        return self.sid

    def new_tab(self, url="https://openrouter.ai/"):
        """Open a tab and attach to it. Chrome may have closed them all."""
        self.send("Target.createTarget", {"url": url})
        time.sleep(3)
        tg = [t for t in self.pages() if url.split("/")[2] in (t.get("url") or "")]
        if not tg:
            tg = self.pages()
        r = self.send("Target.attachToTarget",
                      {"targetId": tg[0]["id"], "flatten": True})
        self.sid = r["result"]["sessionId"]
        return self.sid

    # ---- actions ---------------------------------------------------
    def js(self, expr):
        """Evaluate JS in the page; returns the value or {'__error__': ...}."""
        r = self.send("Runtime.evaluate",
                      {"expression": expr, "returnByValue": True,
                       "awaitPromise": True},
                      sid=self.sid)
        res = r.get("result", {})
        if "exceptionDetails" in res:
            return {"__error__": str(res["exceptionDetails"])[:300]}
        return res.get("result", {}).get("value")

    def nav(self, url, wait=4):
        self.js(f"location.href = {url!r}")
        time.sleep(wait)

    def set_cookies(self, cookies):
        """Inject cookies (list of dicts: name, value, domain, path, secure)."""
        self.send("Network.enable", sid=self.sid)
        ok = 0
        for ck in cookies:
            p = {"name": ck["name"], "value": ck["value"],
                 "domain": ck.get("domain", ".example.com"),
                 "path": ck.get("path", "/"),
                 "secure": ck.get("secure", True),
                 "httpOnly": ck.get("httpOnly", False)}
            if ck.get("expirationDate"):
                p["expires"] = float(ck["expirationDate"])
            r = self.send("Network.setCookie", p, sid=self.sid)
            ok += 1 if r.get("result", {}).get("success") else 0
        return ok

    def click_in_dialog(self, prompt, label):
        """Click a confirm button scoped to the element containing `prompt`.

        A confirmation dialog is often NOT a role="dialog" element, and the
        same word ("Delete") can match a menu item, a heading and the
        confirm button. Scope to the smallest element whose text contains
        the prompt, then take the button inside it.
        """
        # The prompt and the label are injected as JSON values, so a quote or
        # a newline in them cannot break out of the JS string.
        want_prompt = json.dumps(prompt)
        want_label = json.dumps(label)
        js = f"""(() => {{
            const all = [...document.querySelectorAll('div,section,form,[role="dialog"]')];
            const host = all.filter(e => (e.innerText||'').includes({want_prompt})
                                     && (e.innerText||'').length < 600)
                              .sort((a,b)=>(a.innerText||'').length-(b.innerText||'').length)[0];
            if (!host) return 'no host for prompt';
            const btns = [...host.querySelectorAll('button,[role="button"],input[type="submit"]')]
                .filter(e => e.offsetParent !== null)
                .filter(e => (e.innerText||e.value||e.getAttribute('aria-label')||'')
                              .replace(/\\s+/g,' ').trim() === {want_label});
            if (!btns.length) return 'no button labeled ' + {want_label};
            btns[btns.length-1].scrollIntoView({{block:'center'}});
            btns[btns.length-1].click();
            return 'clicked';
        }})()"""
        return self.js(js)

    def close(self):
        """Close the CDP connection; a failure here must not mask the real error."""
        try:
            if self.ws:
                self.ws.close()
        except Exception:  # health: allow BLE001 -- closing a socket can raise anything
            logger.exception("closing the CDP websocket failed")


if __name__ == "__main__":
    c = C()
    for p in c.pages():
        print(p.get("type"), "|", str(p.get("url"))[:90], "|", str(p.get("title"))[:40])
