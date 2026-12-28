"""Page helpers browser_exec adds to browser-harness: ``page_list``, ``click_ref`` and ``fill_ref``.

``page_list()`` is the page in reading order: its text, and each control on a short line with a ref (``kfd12``). ``click_ref`` and
``fill_ref`` act on a ref with real mouse and keyboard input and return what changed, so the next step can be
chosen without reading the page again. Loaded by file path inside the harness process
(``tools/browser_use_shot.py``), so it imports nothing from Hermes.

Refs and the last list live in an isolated world of the page: they outlast one browser_exec call, end with the
document, and the page's own scripts can neither see nor change them.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

_WORLD = "hermes_page_list"
_MAX_ITEMS = 60       # controls page_list() shows
_MAX_TEXT = 4000      # characters of page text it shows between them
_MAX_CHANGES = 12     # lines of each kind in an action's report
_QUIET_MS = 150       # an action is done once the page has not changed for this long
_NO_ANSWER_MS = 500   # ... or has not changed at all for this long
_SETTLE_S = 2.0       # longest wait for the page to go quiet after an action
_LOAD_S = 10.0        # ... and for a navigation it started
_NO_CONTEXT = ("Cannot find context", "uniqueContextId not found", "Execution context was destroyed",
               "Inspected target navigated")

_SETUP_JS = r"""
(() => {
  if (globalThis.H) return;
  const SEL = 'a[href],button,input:not([type=hidden]),select,textarea,summary,[contenteditable=""],' +
    '[contenteditable=true],[onclick],[tabindex]:not([tabindex="-1"]),' +
    ['button','link','checkbox','radio','switch','tab','menuitem','menuitemcheckbox','menuitemradio','option',
     'combobox','textbox','searchbox','slider','spinbutton','treeitem','gridcell'].map(r => `[role=${r}]`).join(',');
  const NOTICE = '[role=alert],[role=status],[aria-live=polite],[aria-live=assertive]';
  const INPUT = {checkbox:'checkbox', radio:'radio', range:'slider', number:'spinbutton', search:'searchbox',
    submit:'button', reset:'button', button:'button', image:'button', file:'file', color:'color'};
  const H = globalThis.H = {tag: 'e', refs: new Map(), ids: new WeakMap(), n: 0, last: new Map(), keys: new Map(), notices: new Set(), at: 0, moved: false};
  const cut = (s, n) => { s = String(s ?? '').replace(/\s+/g, ' ').trim(); return s.length > n ? s.slice(0, n - 1) + '\u2026' : s; };
  const watched = new WeakSet();
  const watch = root => { if (!watched.has(root)) { watched.add(root);
    new MutationObserver(() => { H.at = performance.now(); H.moved = true; })
      .observe(root, {subtree: true, childList: true, attributes: true, characterData: true}); } };
  // Every document this one can read: open shadow roots and same-origin frames, with the frame's offset.
  const roots = () => {
    const out = [], skipped = [];
    const add = (root, x, y) => {
      watch(root); out.push({root, x, y});
      for (const el of root.querySelectorAll('*')) {
        if (el.shadowRoot) add(el.shadowRoot, x, y);
        if (el.tagName === 'IFRAME' || el.tagName === 'FRAME') {
          let doc = null; try { doc = el.contentDocument; } catch {}
          const r = el.getBoundingClientRect();
          if (doc && doc.documentElement) add(doc, x + r.left + el.clientLeft, y + r.top + el.clientTop);
          else if (r.width > 20 && r.height > 20) skipped.push(cut(el.title || el.name || el.src, 60));
        }
      }
    };
    add(document, 0, 0);
    return {out, skipped};
  };
  const shown = el => { const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0 && el.checkVisibility({visibilityProperty: true}) && !el.closest('[inert]'); };
  // A styled checkbox or file input is often invisible itself: its label is what a person clicks.
  const face = el => shown(el) ? el : [...(el.labels || [])].find(shown) || null;
  const role = el => { const t = el.tagName, given = el.getAttribute('role');
    if (given) return given.split(' ')[0];
    if (t === 'A') return 'link'; if (t === 'SELECT') return 'select'; if (t === 'INPUT') return INPUT[el.type] || 'textbox';
    if (t === 'TEXTAREA' || el.isContentEditable) return 'textbox'; return 'button'; };
  const text = el => el.innerText ?? el.textContent;
  const field = el => /^(INPUT|SELECT|TEXTAREA)$/.test(el.tagName);
  const name = el => {
    const by = (el.getAttribute('aria-labelledby') || '').split(/\s+/).filter(Boolean)
      .map(id => el.getRootNode().getElementById?.(id)).filter(Boolean).map(text).join(' ');
    const label = [...(el.labels || [])].map(l => { const c = l.cloneNode(true);
      c.querySelectorAll('select,textarea,option').forEach(x => x.remove()); return c.textContent; }).join(' ');
    const img = field(el) ? null : el.querySelector('[aria-label],img[alt],svg title');
    for (const s of [by, el.getAttribute('aria-label'), label, field(el) ? '' : text(el),
        /^(submit|reset|button)$/.test(el.type) ? el.value : '', el.placeholder,
        img && (img.getAttribute('aria-label') || img.alt || img.textContent), el.title, el.alt, el.name])
      if (cut(s, 80)) return cut(s, 80);
    return ''; };
  // A card number, one-time code or password: browser_vault may have filled it, and its value must not reach the chat.
  // Output redaction matches exact values; a site that regroups the digits, or cut(), would get past it.
  const secret = el => el.type === 'password' ||
    /\b(cc-(number|csc|exp|exp-month|exp-year)|one-time-code|(current|new)-password)\b/i.test(el.getAttribute('autocomplete') || '') ||
    (el.tagName === 'INPUT' && /\b(card ?(number|code)|cc ?num(ber)?|cvc|cvv|csc|security code|pass(word|code|phrase)|one.?time code|otp|(verification|2fa|auth(entication)?) code)\b/i
      .test([name(el), el.name, el.id].join(' ').replace(/[_-]+/g, ' ').replace(/([a-z])([A-Z])/g, '$1 $2')));
  const state = el => { const s = [];
    if (secret(el)) { if (el.value) s.push('filled'); }
    else if (el.tagName === 'SELECT') { s.push('= ' + JSON.stringify(cut(el.selectedOptions[0]?.text, 40)));
      if (el.options.length < 13) s.push('of ' + [...el.options].map(o => cut(o.text, 24)).join(' | '));
      else s.push(el.options.length + ' options'); }
    else if (el.type === 'checkbox' || el.type === 'radio') s.push(el.checked ? 'checked' : 'unchecked');
    else if (el.tagName === 'TEXTAREA' || (el.tagName === 'INPUT' && !/^(submit|reset|button|image|file)$/.test(el.type))) {
      if (el.value) s.push('= ' + JSON.stringify(cut(el.value, 60)));
      if (/^(date|time|datetime-local|month|week)$/.test(el.type)) s.push(el.type); }
    for (const a of ['checked', 'selected', 'expanded', 'pressed']) {
      const v = el.getAttribute('aria-' + a); if (v === 'true' || (v === 'false' && a !== 'selected')) s.push(v === 'true' ? a : 'not ' + a); }
    if (el.getAttribute('aria-current') && el.getAttribute('aria-current') !== 'false') s.push('current');
    if (el.getAttribute('aria-invalid') === 'true') s.push('invalid');
    if (el.matches(':disabled') || el.getAttribute('aria-disabled') === 'true') s.push('disabled');
    return s.join(' '); };
  const ref = el => { let id = H.ids.get(el);
    if (!id) { id = H.tag + (++H.n); H.ids.set(el, id); H.refs.set(id, new WeakRef(el)); } return id; };
  const scan = () => {
    const {out, skipped} = roots(), items = [], notices = new Set();
    for (const {root, x, y} of out) {
      for (const el of root.querySelectorAll(SEL)) {
        const f = face(el); if (!f) continue;
        const n = name(el);
        // A focusable wrapper around real controls is layout, not a control.
        if (!n && !field(el) && el.querySelector(SEL)) continue;
        if (!el.matches('a,button,input,select,textarea,summary,[role],[contenteditable]') && el.querySelector(SEL)) continue;
        const r = f.getBoundingClientRect();
        items.push({el, off: el.matches(':disabled') || el.getAttribute('aria-disabled') === 'true', key: role(el) + ' ' + n, line: [role(el), JSON.stringify(n), state(el)].filter(Boolean).join(' '),
          near: y + r.bottom > 0 && y + r.top < innerHeight && x + r.right > 0 && x + r.left < innerWidth});
      }
      for (const el of root.querySelectorAll(NOTICE)) { const t = shown(el) && cut(text(el), 200); if (t) notices.add(t); }
    }
    const count = new Map();
    for (const i of items) count.set(i.key, (count.get(i.key) || 0) + 1);
    for (const i of items) {
      // An app that redraws its page swaps the element for an equal one: it keeps its ref. Only when nothing else
      // had or has that role and name, so a ref never moves to another row's button.
      const old = !H.ids.has(i.el) && count.get(i.key) === 1 && H.keys.get(i.key);
      if (old && !find(old)) { H.ids.set(i.el, old); H.refs.set(old, new WeakRef(i.el)); }
      i.ref = ref(i.el);
    }
    H.keys = new Map(items.filter(i => count.get(i.key) === 1).map(i => [i.key, i.ref]));
    return {items, notices, skipped, out};
  };
  const keep = s => { H.last = new Map(s.items.map(i => [i.ref, i.line])); H.notices = s.notices; };
  const find = id => { const el = H.refs.get(id)?.deref(); return el && el.isConnected ? el : null; };
  // The page in reading order: its controls, and its visible text one line per block. A control's own text and a
  // field's label are already on the control's line.
  const read = s => {
    const lines = [], at = new Map(s.items.map(i => [i.el, i]));
    for (const {root} of s.out) {
      const walk = document.createTreeWalker(root === document ? document.body || root : root.body || root,
        NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, n => n.nodeType === 1 && /^(SCRIPT|STYLE|NOSCRIPT|TEMPLATE|SVG|OPTION)$/i.test(n.tagName)
          ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT);
      for (let n = walk.nextNode(), last = null; n; n = walk.nextNode()) {
        if (n.nodeType === 1) { if (at.has(n)) { lines.push(at.get(n)); last = null; } continue; }
        const p = n.parentElement, words = cut(n.data, 400);
        if (!p || !words || !p.checkVisibility({visibilityProperty: true}) || p.closest(SEL)) continue;
        const label = p.closest('label'); if (label && label.control) continue;
        let block = p; while (block.parentElement && getComputedStyle(block).display.startsWith('inline')) block = block.parentElement;
        if (last && last.block === block) last.line = cut(last.line + ' ' + words, 400);
        else lines.push(last = {block, line: (/^H[1-6]$/.test(block.tagName) ? '# ' : '') + words});
      }
    }
    return lines;
  };
  H.list = (want, max, budget) => {
    const s = scan(); keep(s);
    const w = (want || '').toLowerCase();
    const all = read(s).filter(i => !w || i.line.toLowerCase().includes(w));
    // Over the limit, what can be used now comes first: enabled before disabled, on screen before off it.
    const hits = all.filter(i => i.ref).sort((a, b) => a.off - b.off || b.near - a.near);
    const show = new Set(hits.slice(0, max));
    let left = budget, cutText = 0;
    const lines = [];
    for (const i of all) {
      if (i.ref) { if (show.has(i)) lines.push(i.ref + ' ' + i.line); }
      else if (i.line.length <= left) { left -= i.line.length; lines.push(i.line); }
      else cutText += i.line.length;
    }
    return {url: location.href, title: cut(document.title, 100), more: hits.length - show.size, cutText,
      skipped: s.skipped, notices: [...s.notices], lines};
  };
  H.before = () => { keep(scan()); H.at = performance.now(); H.moved = false; };
  H.quiet = () => ({idle: performance.now() - H.at, moved: H.moved, ready: document.readyState});
  H.after = max => {
    const old = H.last, seen = H.notices, s = scan(); keep(s);
    const now = new Map(s.items.map(i => [i.ref, i.line]));
    const part = a => ({n: a.length, lines: a.slice(0, max)});
    return {notices: [...s.notices].filter(t => !seen.has(t)),
      changed: part([...now].filter(([k, v]) => old.has(k) && old.get(k) !== v).map(([k, v]) => k + ' ' + v)),
      added: part([...now].filter(([k]) => !old.has(k)).map(([k, v]) => k + ' ' + v)),
      gone: part([...old].filter(([k]) => !now.has(k)).map(([k, v]) => k + ' ' + v))};
  };
  H.aim = id => {
    const el = find(id); if (!el) return {error: 'stale'};
    const f = face(el); if (!f) return {error: 'hidden'};
    if (el.matches(':disabled') || el.getAttribute('aria-disabled') === 'true') return {error: 'disabled'};
    f.scrollIntoView({block: 'center', inline: 'center', behavior: 'instant'});
    // The first line box: the middle of a link that wraps can lie outside it.
    const box = [...f.getClientRects()].find(r => r.width > 0 && r.height > 0) || f.getBoundingClientRect();
    const x = box.left + box.width / 2, y = box.top + box.height / 2;
    let top = f.getRootNode().elementFromPoint(x, y);
    if (top && !(f.contains(top) || top.contains(f) || [...(top.labels || [])].includes(f) || (el.labels && [...el.labels].some(l => l.contains(top)))))
      return {error: 'covered', by: cut((top.id ? '#' + top.id + ' ' : '') + (name(top) || top.tagName.toLowerCase()), 80)};
    let dx = 0, dy = 0;
    for (let w = f.ownerDocument.defaultView; w && w !== window && w.frameElement; w = w.parent) {
      const r = w.frameElement.getBoundingClientRect(); dx += r.left + w.frameElement.clientLeft; dy += r.top + w.frameElement.clientTop; }
    return {x: x + dx, y: y + dy};
  };
  const fire = el => { for (const t of ['input', 'change']) el.dispatchEvent(new Event(t, {bubbles: true})); };
  H.fill = (id, value) => {
    const el = find(id); if (!el) return {error: 'stale'};
    if (el.matches(':disabled') || el.readOnly) return {error: 'disabled'};
    if (el.tagName === 'SELECT') {
      const v = value.trim().toLowerCase(), all = [...el.options];
      const o = all.find(o => o.text.trim().toLowerCase() === v) || all.find(o => o.value.toLowerCase() === v);
      if (!o) return {error: 'option', options: all.slice(0, 40).map(o => cut(o.text, 40))};
      if (o.disabled) return {error: 'disabled'};
      el.focus(); el.selectedIndex = o.index; fire(el); return {done: true};
    }
    if (el.tagName === 'INPUT' && /^(checkbox|radio|submit|reset|button|image|file)$/.test(el.type)) return {error: 'kind', kind: el.type};
    if (el.tagName === 'INPUT' && /^(date|time|datetime-local|month|week|color|range)$/.test(el.type)) {
      const proto = el.ownerDocument.defaultView.HTMLInputElement.prototype;
      el.focus(); Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, value); fire(el);
      return el.value ? {done: true} : {error: 'format', kind: el.type};
    }
    if (!field(el) && !el.isContentEditable) return {error: 'kind', kind: role(el)};
    el.scrollIntoView({block: 'center', behavior: 'instant'}); el.focus();
    if (el.select) el.select(); else { const s = el.ownerDocument.getSelection(); s.selectAllChildren(el); }
    return {type: true, empty: !(el.value ?? el.textContent)};
  };
})()
"""

_ACT_ERRORS = {
    "stale": "is gone: the page changed. Call page_list() for current refs",
    "hidden": "is not visible. Open whatever contains it first, then call page_list()",
    "disabled": "is disabled",
}


class _Page:
    """The helpers bound to one harness helpers module; ``cdp`` and friends are looked up on it at call time."""

    def __init__(self, helpers: Any) -> None:
        self._h = helpers

    def _context(self) -> int:
        frame = self._h.cdp("Page.getFrameTree")["frameTree"]["frame"]
        # The same name on the same document gives back the same world, with the refs in it.
        context = self._h.cdp("Page.createIsolatedWorld", frameId=frame["id"], worldName=_WORLD)["executionContextId"]
        # The agent's tab is usually in the background, where Chrome runs a page's timers once a second. This makes the
        # page act as the focused one without taking the window or the visible tab from the person.
        try:
            self._h.cdp("Emulation.setFocusEmulationEnabled", enabled=True)
        except RuntimeError:  # an engine without it
            pass
        self._evaluate(context, _SETUP_JS.replace("tag: 'e'", f"tag: '{_document_tag(frame['loaderId'])}'"))
        return context

    def _evaluate(self, context: int, expression: str) -> Any:
        reply = self._h.cdp("Runtime.evaluate", expression=expression, contextId=context, returnByValue=True)
        if "exceptionDetails" in reply:
            details = reply["exceptionDetails"]
            raise RuntimeError((details.get("exception") or {}).get("description") or details.get("text"))
        return reply.get("result", {}).get("value")

    def _call(self, fn: str, *args: Any) -> Any:
        """``H.fn(*args)``, once more in the new document if a navigation ended the one it started in."""
        expression = f"H.{fn}({', '.join(json.dumps(a) for a in args)})"
        for attempt in (0, 1):
            try:
                return self._evaluate(self._context(), expression)
            except RuntimeError as exc:
                if attempt or not any(text in str(exc) for text in _NO_CONTEXT):
                    raise
                time.sleep(0.1)

    def _dialog(self) -> dict | None:
        return self._h._send({"meta": "pending_dialog"}).get("dialog")

    def page_list(self, find: str = "", max_items: int = _MAX_ITEMS) -> str:
        """The page as text in reading order: its url, title, visible text, and controls, each with a ref for
        click_ref / fill_ref. ``find`` keeps the lines containing that text."""
        if dialog := self._dialog():
            return _dialog_line(dialog)
        page = self._call("list", find, max_items, _MAX_TEXT)
        lines = [page["url"], page["title"], *(f"notice: {n}" for n in page["notices"]), *page["lines"]]
        if page["more"] > 0:
            lines.append(f"({page['more']} more controls: page_list(find='text') or max_items=)")
        if page["cutText"]:
            lines.append(f"({page['cutText']} more characters of text: js('document.body.innerText'))")
        if not page["lines"]:
            lines.append(f"(nothing matches {find!r})" if find else "(empty; the page may still be loading)")
        lines += [f"(frame from another site, not listed: {name})" for name in page["skipped"]]
        return "\n".join(line for line in lines if line)

    def click_ref(self, ref: str) -> str:
        """Click a ref with the mouse. Returns what changed."""
        before = self._start()
        aim = self._call("aim", ref)
        if error := aim.get("error"):
            if error == "covered":
                raise RuntimeError(f"{ref} is covered by {aim['by']!r}. Nothing was clicked; close or finish that first")
            raise RuntimeError(f"{ref} {_ACT_ERRORS[error]}")
        try:
            self._h.click_at_xy(aim["x"], aim["y"])
        except TimeoutError:  # a dialog the click opened holds the mouse event until it is answered
            if not self._dialog():
                raise
        return self._changes(f"clicked {ref}", before)

    def fill_ref(self, ref: str, text: Any) -> str:
        """Replace a field's text, or choose a select's option by its label. Returns what changed."""
        text = str(text)
        before = self._start()
        target = self._call("fill", ref, text)
        if error := target.get("error"):
            if error == "option":
                raise RuntimeError(f"{ref} has no such option. Options: {' | '.join(target['options'])}")
            if error == "kind":
                raise RuntimeError(f"{ref} is a {target['kind']}, not a text field"
                                   + (": use upload_file()" if target["kind"] == "file" else ": use click_ref()"))
            if error == "format":
                raise RuntimeError(f"{ref} did not accept the value: a {target['kind']} field takes the HTML format, "
                                   "such as 2026-12-31 or 14:30")
            raise RuntimeError(f"{ref} {_ACT_ERRORS[error]}")
        if target.get("type"):
            if not target["empty"]:
                self._h.press_key("Backspace")
            if text:
                self._h.type_text(text)
        return self._changes(f"filled {ref}", before)

    def _start(self) -> dict:
        if dialog := self._dialog():
            raise RuntimeError(_dialog_line(dialog))
        self._call("before")
        return self._where()

    def _where(self) -> dict:
        tabs = self._h._send({"meta": "tabs"})["tabs"]
        frame = self._h.cdp("Page.getFrameTree")["frameTree"]["frame"]
        return {"tabs": {tab["targetId"]: tab.get("url", "") for tab in tabs}, "document": frame["loaderId"],
                "url": frame["url"] + frame.get("urlFragment", "")}

    def _changes(self, did: str, before: dict) -> str:
        """``did`` and what the page did in answer, once it is quiet."""
        time.sleep(0.05)
        start = time.monotonic()
        while True:
            if dialog := self._dialog():
                return f"{did}\n{_dialog_line(dialog)}"
            now = self._where()
            quiet = self._call("quiet")
            new_document = now["document"] != before["document"]
            # Nothing yet: the page may still be waiting for a timer or a request before it answers.
            idle_ms = _QUIET_MS if quiet["moved"] else _NO_ANSWER_MS
            done = quiet["ready"] == "complete" if new_document else quiet["idle"] >= idle_ms
            if done or time.monotonic() - start > (_LOAD_S if new_document else _SETTLE_S):
                break
            time.sleep(0.05)
        out = [did]
        if now["url"] != before["url"]:
            out.append(f"url: {now['url']}")
        out += [f"new tab {tid} (switch_tab to use it): {url}" for tid, url in now["tabs"].items() if tid not in before["tabs"]]
        if new_document:
            return "\n".join([*out, "new page:", self.page_list()])
        changes = self._call("after", _MAX_CHANGES)
        out += [f"notice: {n}" for n in changes["notices"]]
        for kind in ("changed", "added", "gone"):
            part = changes[kind]
            out += [f"{kind}: {line}" for line in part["lines"]]
            if (more := part["n"] - len(part["lines"])) > 0:
                out.append(f"({more} more {kind}: page_list() shows the page now)")
        if len(out) == 1:
            out.append("no control, notice or url changed")
        return "\n".join(out)


def _document_tag(loader_id: str) -> str:
    """Three letters that start every ref of one document, so a ref kept from an earlier page is refused as gone
    instead of naming another control on this one."""
    n = int.from_bytes(hashlib.sha256(loader_id.encode()).digest()[:4])
    return "".join(chr(97 + n // 26**i % 26) for i in range(3))


def _dialog_line(dialog: dict) -> str:
    return (f"a {dialog.get('type', 'native')} dialog is open: {dialog.get('message', '')!r}. Answer it with "
            "cdp('Page.handleJavaScriptDialog', accept=True or False)")


def install(helpers: Any) -> None:
    """Add the helpers to the harness's own; one of the same name from the workspace's agent_helpers.py stays."""
    page = _Page(helpers)
    for name in ("page_list", "click_ref", "fill_ref"):
        if not hasattr(helpers, name):
            setattr(helpers, name, getattr(page, name))
