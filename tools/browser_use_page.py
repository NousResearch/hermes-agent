"""Page helpers browser_exec adds to browser-harness: ``page_list``, ``click_ref`` and ``fill_ref``.

``page_list()`` is the page in reading order: its text, and each control on a short line with a ref (``kfdqw12``). ``click_ref`` and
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
from collections.abc import Callable
from typing import Any

_WORLD = "hermes_page_list"
_MAX_ITEMS = 60       # controls page_list() shows
_MAX_TEXT = 4000      # characters of page text it shows between them
_MAX_CHANGES = 12     # lines of each kind in an action's report
_QUIET_MS = 150       # an action is done once the page has not changed for this long
_NO_ANSWER_MS = 500   # ... or has not changed at all for this long
_STILL_MS = 80        # a control is clicked once it has stayed in place for this long
_SETTLE_S = 2.0       # longest wait for that, and for the page to go quiet after an action
_LOAD_S = 10.0        # ... and for a navigation it started
_NO_CONTEXT = ("Cannot find context", "uniqueContextId not found", "Execution context was destroyed", "Promise was collected",
               "Inspected target navigated")

# What browser_vault recognises as card and one-time-code fields: copies of the patterns in
# agent/vault_login_classifier.py, which this process cannot import. A test keeps the two the same.
_SECRET_WORDS = (
    r"\b(?:card\s*number|cardnumber|ccnumber|cc\s*num|pan)\b",
    r"\b(?:cvc|cvv|csc|security\s*code|card\s*code)\b",
    r"\b(?:exp(?:iry|iration)?\s*month|exp\s*mm|ccmonth)\b",
    r"\b(?:exp(?:iry|iration)?\s*year|exp\s*yy(?:yy)?|ccyear)\b",
    r"\b(?:exp(?:iry|iration)?(?:\s*date)?|mm\s*yy|valid\s*thru)\b",
    r"\b(?:one[\s-]?time|verification|security|auth(?:entication|enticator)?|2fa|two[\s-]?factor|mfa|totp|otp|"
    r"passcode|sms)\b.*\b(?:code|pin|token)\b|\b(?:otp|totp|2fa|mfa|verification\s*code|passcode)\b",
    # Ours: secrets the vault finds by other means, or not at all.
    r"\bpass(?:word|code|phrase)\b",
    r"\bcc\s*number\b",
)

_SETUP_JS = r"""
(() => {
  if (Object.hasOwn(globalThis, 'H')) return;  // not a page element with that id
  // What counts as a control of its own. The list, the click check and the focus check all go by this: whatever can get
  // a ref must never be pressed or typed into through the ref of something around it.
  const SEL = 'a[href],button,input:not([type=hidden]),select,textarea,summary,[contenteditable=""],[contenteditable=true i],' +
    '[contenteditable=plaintext-only i],[onclick],[tabindex]:not([tabindex="-1"]),' +
    ['button','link','checkbox','radio','switch','tab','menuitem','menuitemcheckbox','menuitemradio','option',
     'combobox','textbox','searchbox','slider','spinbutton','treeitem','gridcell'].map(r => `[role=${r}]`).join(',');
  const NOTICE = '[role=alert],[role=status],[aria-live=polite],[aria-live=assertive]';
  const INPUT = {checkbox:'checkbox', radio:'radio', range:'slider', number:'spinbutton', search:'searchbox',
    submit:'button', reset:'button', button:'button', image:'button', file:'file', color:'color'};
  const H = globalThis.H = {tag: 'e', refs: new Map(), ids: new WeakMap(), n: 0, last: new Map(), notices: new Set(), told: new Map(), seen: new Map(), at: 0, moved: false};
  const flat = s => String(s ?? '').replace(/\s+/g, ' ').trim();
  const cut = (s, n) => { s = flat(s); return s.length > n ? s.slice(0, n - 1) + '\u2026' : s; };
  // The nearest of an element and what it is drawn inside, through slots and shadow roots, that passes the test.
  const climb = (el, test) => { let n = el; while (n && !(n.nodeType === 1 && test(n))) n = n.assignedSlot || n.parentNode || n.host; return n || null; };
  const slotted = el => [...el.querySelectorAll('slot')].flatMap(s => s.assignedNodes({flatten: true}));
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
    return r.width > 0 && r.height > 0 && el.checkVisibility({visibilityProperty: true}) && !climb(el, n => n.inert); };
  // A styled checkbox or file input is often invisible itself: its label is what a person clicks.
  const face = el => shown(el) ? el : [...(el.labels || [])].find(shown) || null;
  const role = el => { const t = el.tagName, given = el.getAttribute('role');
    if (given) return given.split(' ')[0];
    if (t === 'A') return 'link'; if (t === 'SELECT') return 'select'; if (t === 'INPUT') return INPUT[el.type] || 'textbox';
    if (t === 'TEXTAREA' || el.isContentEditable) return 'textbox'; return 'button'; };
  const text = el => [el, ...slotted(el)].map(n => n.innerText ?? n.textContent).join(' ');
  const field = el => /^(INPUT|SELECT|TEXTAREA)$/.test(el.tagName);
  // What the page calls an element. Without own, not what it holds: the text of an editor is its value.
  const label = (el, own = true) => {
    const by = (el.getAttribute('aria-labelledby') || '').split(/\s+/).filter(Boolean)
      .map(id => el.getRootNode().getElementById?.(id)).filter(Boolean).map(text).join(' ');
    const drawn = [...(el.labels || [])].map(l => { const c = l.cloneNode(true);
      c.querySelectorAll('select,textarea,option').forEach(x => x.remove()); return [c, ...slotted(l)].map(n => n.textContent).join(' '); }).join(' ');
    const img = field(el) || !own ? null : el.querySelector('[aria-label],img[alt],svg title');
    for (const s of [by, el.getAttribute('aria-label'), drawn, field(el) || !own ? '' : text(el),
        /^(submit|reset|button)$/.test(el.type) ? el.value : '', el.placeholder,
        img && (img.getAttribute('aria-label') || img.alt || img.textContent), el.title, el.alt])
      if (flat(s)) return flat(s);
    return ''; };
  const fullName = el => label(el) || flat(el.name);
  const name = el => cut(fullName(el), 80);
  // Everything a page says about a field, joined and uncut: any part of it may be what tells the field's kind.
  const words = el => {
    const ids = (el.getAttribute('aria-labelledby') || '').split(/\s+/).filter(Boolean);
    const all = [el.name, el.id, el.getAttribute('aria-label'), el.placeholder, el.title,
      ...[...(el.labels || [])].flatMap(l => [l, ...slotted(l)]).map(n => n.textContent), ...ids.map(id => el.getRootNode().getElementById?.(id)?.textContent)].join(' ');
    const plain = s => s.toLowerCase().replace(/[^a-z0-9]+/g, ' ');
    return plain(all) + ' ' + plain(all.replace(/([a-z])([A-Z])/g, '$1 $2')); };
  // A card number, expiry, code or password: browser_vault may have filled it, and its value must not reach the chat.
  // Output redaction matches exact values; a site that regroups the digits, or cut(), would get past it.
  const SECRET = SECRET_WORDS.map(w => new RegExp(w));
  const secret = el => el.type === 'password' ||
    /\b(cc-(number|csc|exp|exp-month|exp-year)|one-time-code|(current|new)-password)\b/i.test(el.getAttribute('autocomplete') || '') ||
    (/^(INPUT|SELECT)$/.test(el.tagName) && !/^(checkbox|radio|submit|reset|button|image|file)$/.test(el.type) &&
      (w => SECRET.some(r => r.test(w)))(words(el)));
  // What a select has chosen, all of it where it allows several.
  const chosen = el => { const all = [...el.selectedOptions].map(o => JSON.stringify(cut(o.label, 40)));
    return (all.slice(0, 6).join(', ') || '""') + (all.length > 6 ? ` and ${all.length - 6} more` : ''); };
  const state = el => { const s = [];
    const hide = secret(el);
    if (hide && el.value) s.push('filled');
    if (el.tagName === 'SELECT') { if (!hide) s.push((el.multiple ? 'several allowed = ' : '= ') + chosen(el));
      if (el.options.length < 13) s.push('of ' + [...el.options].map(o => cut(o.label, 24)).join(' | '));
      else s.push(el.options.length + ' options'); }
    else if (el.type === 'checkbox' || el.type === 'radio') s.push(el.checked ? 'checked' : 'unchecked');
    else if (!hide && (el.tagName === 'TEXTAREA' || el.tagName === 'INPUT' && !/^(submit|reset|button|image|file)$/.test(el.type))) {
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
        items.push({el, off: el.matches(':disabled') || el.getAttribute('aria-disabled') === 'true', line: [role(el), JSON.stringify(n), state(el)].filter(Boolean).join(' '),
          near: y + r.bottom > 0 && y + r.top < innerHeight && x + r.right > 0 && x + r.left < innerWidth});
      }
      for (const el of root.querySelectorAll(NOTICE)) { const t = shown(el) && cut(text(el), 200); if (t) notices.add(t); }
    }
    // A ref names one element for its whole life: an app may redraw another record's button in the same place.
    for (const i of items) i.ref = ref(i.el);
    return {items, notices, skipped, out};
  };
  const keep = s => { H.last = new Map(s.items.map(i => [i.ref, i.line])); H.notices = s.notices; };
  const find = id => { const el = H.refs.get(id)?.deref(); return el && el.isConnected ? el : null; };
  // Who a control is, to notice a page that draws another record or field into the same element. Its state and value
  // are not part of that.
  const who = el => { const kind = role(el).replace(/^(searchbox|combobox)$/, 'textbox');
    const holds = field(el) ? !/^(checkbox|radio|submit|reset|button|image|file)$/.test(el.type) : kind === 'textbox' && el.isContentEditable;
    const full = fullName(el), brief = full.length > 80 ? full.slice(0, 39) + '\u2026' + full.slice(-40) : full;  // both ends: either may differ
    return {kind, holds, name: label(el, !holds), attr: flat(el.name), says: role(el) + ' ' + JSON.stringify(brief)}; };
  // Every control of the last list or report, shown or not: what tells one of them from the others.
  const know = s => { H.seen = new Map(s.items.map(i => [i.ref, who(i.el)])); };
  // Called for the refs a reader is shown, and only those: a change nobody was told of stays a change.
  const tell = refs => { for (const id of refs) H.told.set(id, H.seen.get(id)); };
  // A name without what may change on the same control: the counts in it ("Cart (2)", "Cart" and "2 replies", "1 reply")
  // and Show or Hide in front. A long number, a "#7" or a price names a thing.
  const PRICE = /\p{Sc}|\d[.,]\d\d(?![\dKMB])|\b[A-Z]{3}\s?\d|\d\s?[A-Z]{3}\b/u;
  const uncounted = s => PRICE.test(s) ? s : flat(s.replace(/^(show|hide|expand|collapse)\b/i, 'Show')
    .replace(/(?:[(\[]|(?<![#\w-]))\d{1,3}(?:[.,:]\d{1,3})*(?!\d)\+?[)\]]?(?:(\s+\p{L}{2,}?)[iey]*s?(?!\p{L}))?/gu, '$1'));
  // Whether two names of a field differ in a hint alone: "Email (required)", "Destination, type to search", or a placeholder that went.
  const hinted = (a, b) => !a || !b || [[a, b], [b, a]].some(([s, l]) => l.startsWith(s) && /^\s*[^\p{L}\d\s]/u.test(l.slice(s.length)));
  // Null while this is the control the reader was shown, else what it was and is.
  const other = (id, el) => {
    const was = H.told.get(id), now = who(el);
    if (!was) return null;
    const no = {error: 'other', was: was.says, now: now.says};
    if (was.kind !== now.kind) return no;
    if (was.name && was.name === now.name) return null;
    const others = [...H.seen].filter(([k, o]) => k !== id && o.kind === was.kind && find(k)).map(([, o]) => o);
    if (was.holds && now.holds) {
      if (was.attr !== now.attr) return no;
      // The name a form sends a field under says which one it is, unless every row has one of that name.
      if ((was.attr && !others.some(o => o.attr === was.attr)) || hinted(was.name, now.name)) return null;
    }
    if (was.name === now.name) return was.attr === now.attr ? null : no;
    if (uncounted(was.name) !== uncounted(now.name)) return no;
    // Only the count differs. Where others were listed that differ in nothing else, it tells them apart: "Row 1", "Row 2".
    return others.some(o => o.name !== was.name && /\d/.test(o.name) && uncounted(o.name) === uncounted(was.name)) ? no : null; };
  // The page in reading order: its controls, and its visible text one line per block. A control's own text and a
  // field's label are already on the control's line.
  const inside = (n, test) => !!n && ((n.nodeType === 1 && test(n)) || inside(n.assignedSlot, test) || inside(n.parentElement, test));
  const read = s => {
    const lines = [], at = new Map(s.items.map(i => [i.el, i]));
    for (const {root} of s.out) {
      const walk = document.createTreeWalker(root === document ? document.body || root : root.body || root,
        NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, n => n.nodeType === 1 && /^(SCRIPT|STYLE|NOSCRIPT|TEMPLATE|SVG|OPTION)$/i.test(n.tagName)
          ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT);
      for (let n = walk.nextNode(), last = null; n; n = walk.nextNode()) {
        if (n.nodeType === 1) { if (at.has(n)) { lines.push(at.get(n)); last = null; } continue; }
        const p = n.parentElement, words = flat(n.data);
        if (!p || !words || !p.checkVisibility({visibilityProperty: true})) continue;
        if (inside(n, e => at.has(e) || (e.tagName === 'LABEL' && e.control))) continue;  // on that control's line already
        let block = p; while (block.parentElement && getComputedStyle(block).display.startsWith('inline')) block = block.parentElement;
        if (last && last.block === block) last.full += ' ' + words;
        else lines.push(last = {block, full: (/^H[1-6]$/.test(block.tagName) ? '# ' : '') + words});
      }
    }
    for (const i of lines) if (i.ref) i.full = i.line + ' ' + fullName(i.el); else i.line = cut(i.full, 400);
    return lines;
  };
  H.list = (want, max, budget) => {
    const s = scan(); keep(s); know(s);
    const w = flat(want).toLowerCase();
    const all = read(s).filter(i => !w || i.full.toLowerCase().includes(w));
    // Found past the part of a long text that is shown: show the part around it.
    if (w) for (const i of all) if (!i.ref && !i.line.toLowerCase().includes(w))
      i.line = '\u2026' + cut(i.full.slice(Math.max(0, i.full.toLowerCase().indexOf(w) - 100)), 400);
    // Over the limit, what can be used now comes first: enabled before disabled, on screen before off it.
    const hits = all.filter(i => i.ref).sort((a, b) => a.off - b.off || b.near - a.near);
    const show = new Set(hits.slice(0, max));
    let left = budget, cutText = 0;
    const lines = [];
    tell([...show].map(i => i.ref));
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
  H.after = (max, id, value) => {
    const old = H.last, seen = H.notices, s = scan(); keep(s); know(s);
    const now = new Map(s.items.map(i => [i.ref, i.line]));
    // An app that redraws swaps controls for equal ones: neither new nor gone to a reader, but their refs are.
    const added = [...now].filter(([k]) => !old.has(k)), gone = [...old].filter(([k]) => !now.has(k)), redrawn = [];
    for (const g of [...gone]) {
      const n = added.findIndex(a => a[1] === g[1]);
      if (n >= 0) { redrawn.push(added.splice(n, 1)[0]); gone.splice(gone.indexOf(g), 1); }
    }
    const row = ([k, v]) => k + ' ' + v;
    const part = a => ({n: a.length, lines: a.slice(0, max).map(row)});
    const changed = [...now].filter(([k, v]) => old.has(k) && old.get(k) !== v);
    for (const a of [changed, added, redrawn]) tell(a.slice(0, max).map(([k]) => k));
    return {held: id ? held(id, value) : null, notices: [...s.notices].filter(t => !seen.has(t)),
      changed: part(changed), added: part(added), gone: part(gone), redrawn: part(redrawn)};
  };
  const off = el => el.matches(':disabled') || el.getAttribute('aria-disabled') === 'true';
  // The element a click at this point of a document reaches, through open shadow roots.
  const hit = (doc, x, y) => {
    let el = doc.elementFromPoint(x, y);
    while (el && el.shadowRoot) { const inner = el.shadowRoot.elementFromPoint(x, y); if (!inner || inner === el) break; el = inner; }
    return el; };
  // The slot of f that shows its host's bare text here: a hit test names only the host.
  const slotAt = (host, f, x, y) => host.shadowRoot && climb(f, n => n === host) && [...f.querySelectorAll('slot')].find(s =>
    s.assignedNodes({flatten: true}).some(n => { if (n.nodeType !== 3) return false;
      const range = n.ownerDocument.createRange(); range.selectNodeContents(n);
      return [...range.getClientRects()].some(r => x >= r.left && x <= r.right && y >= r.top && y <= r.bottom); }));
  // Where input to this control lands, or why it must not be sent. The one check before every click and fill.
  // With own, another control inside this one counts as in the way: it would get the click.
  const reach = (id, own, scroll = true) => {
    const el = find(id); if (!el) return {error: 'stale'};
    const no = other(id, el); if (no) return no;
    const f = face(el); if (!f) return {error: 'hidden'};
    if (off(el)) return {error: 'disabled'};
    if (scroll) f.scrollIntoView({block: 'center', inline: 'center', behavior: 'instant'});
    // The first line box: the middle of a link that wraps can lie outside it.
    const box = [...f.getClientRects()].find(r => r.width > 0 && r.height > 0);
    if (!box) return {error: 'hidden'};
    let first;
    for (const [u, v] of [[.5, .5], [.15, .5], [.85, .5], [.5, .15], [.5, .85]]) {
      const at = land(el, f, box.left + box.width * u, box.top + box.height * v, own);
      if (!at.error) return at;
      first ||= at;
    }
    return first;
  };
  const land = (el, f, x, y, own) => {
    let doc = f.ownerDocument, top = hit(doc, x, y);
    const by = e => ({error: 'covered', by: cut((e.id ? '#' + e.id + ' ' : '') + (name(e) || e.tagName.toLowerCase()), 80)});
    if (!top) return {error: 'hidden'};
    const labels = [...(el.labels || [])], mine = n => n === f || n === el || labels.includes(n);
    const got = climb(slotAt(top, f, x, y) || top, n => mine(n) || (own && (n.matches(SEL) || (n.tagName === 'LABEL' && n.control))));
    if (!got || !mine(got)) return by(got || top);
    // Out through the frames around it: each may be scaled, and something in the page above may cover it.
    for (let frame = doc.defaultView.frameElement; frame; frame = doc.defaultView.frameElement) {
      const r = frame.getBoundingClientRect(), css = getComputedStyle(frame);
      x = r.left + (frame.clientLeft + parseFloat(css.paddingLeft) + x) * (r.width / frame.offsetWidth);
      y = r.top + (frame.clientTop + parseFloat(css.paddingTop) + y) * (r.height / frame.offsetHeight);
      doc = frame.ownerDocument; top = hit(doc, x, y);
      if (!top) return {error: 'hidden'};
      if (top !== frame) return by(top);
    }
    return {x, y};
  };
  H.aim = id => reach(id, true);
  // The same, watched for a while: two looks alone can both find a moving control in the same place.
  H.still = (id, ms) => new Promise(done => {
    const first = reach(id, true), end = performance.now() + ms;
    if (first.error) return done(first);
    const look = () => {
      const at = reach(id, true, false);
      if (at.error || Math.abs(at.x - first.x) >= 1 || Math.abs(at.y - first.y) >= 1) done({moved: true});
      // The wait for an answer to the click starts here, not before the wait for it to stop.
      else if (performance.now() >= end) { H.at = performance.now(); H.moved = false; done(at); }
      else setTimeout(look, 8); };
    look(); });
  const focused = el => { let a = document.activeElement;
    for (;;) { let inner = a?.shadowRoot?.activeElement;
      if (!inner && a?.tagName === 'IFRAME') try { inner = a.contentDocument?.activeElement; } catch {}
      // Focus in a frame this one cannot read: what has it there is unknown.
      if (!inner) return !!a && !/^I?FRAME$/.test(a.tagName) && climb(a, n => n === el || n.matches(SEL)) === el;
      a = inner; } };
  const locked = el => off(el) || el.readOnly;
  // Page handlers run after this call returns: one that opens a dialog would hold the call until it is answered.
  const fire = el => setTimeout(() => { for (const t of ['input', 'change']) el.dispatchEvent(new Event(t, {bubbles: true})); }, 0);
  // What an input or textarea makes of a value, or why it would not keep it. Asked of a copy: the page's own must keep
  // its value, and fire no event, if not.
  const taken = (el, value) => {
    const kind = el.tagName === 'TEXTAREA' ? 'textarea' : el.type, copy = el.cloneNode(false);
    copy.value = value;
    const kept = copy.value;
    if (kind === 'range') return value.trim() !== '' && Number(kept) === Number(value) ? {kept}
      : {error: 'range', min: el.min || '0', max: el.max || '100', step: el.step || '1'};
    if (kind === 'color') return kept === value.toLowerCase() ? {kept} : {error: 'format', kind};
    if (/^(date|time|datetime-local|month|week|number)$/.test(kind)) return kept || !value ? {kept} : {error: 'format', kind};
    if (kind !== 'textarea' && /[\r\n]/.test(value)) return {error: 'line'};
    // Typed text is cut to maxlength before its blanks go: a stray one would cost the address its end.
    if (/^(email|url)$/.test(kind) && kept !== value) return {error: 'trim'};
    return el.maxLength >= 0 && kept.length > el.maxLength ? {error: 'length', max: el.maxLength, given: kept.length} : {kept}; };
  // The option a text names, as the page shows it or as this list prints it: blanks made one, a long one cut short.
  const option = (el, value) => {
    const all = [...el.options], v = flat(value), low = v.toLowerCase();
    const o = all.find(o => flat(o.label) === v) || all.find(o => flat(o.label).toLowerCase() === low) ||
      all.find(o => flat(o.value).toLowerCase() === low);
    if (o) return {o};
    const long = v.length > 1 && v.endsWith('\u2026') ? all.filter(o => flat(o.label).startsWith(v.slice(0, -1))) : [];
    return long.length === 1 ? {o: long[0]}
      : {error: 'option', options: (long.length ? long : all).slice(0, 40).map(o => cut(o.label, 200))}; };
  // After a fill: null if the control holds what was asked for, else what it holds. Pages reformat, shorten and undo.
  const held = (id, value) => {
    const el = find(id); if (!el) return null;
    if (el.tagName === 'SELECT') { if (option(el, value).o?.selected) return null; }
    else if (field(el) ? el.value === taken(el, value).kept : flat(text(el)) === flat(value)) return null;
    return secret(el) ? {} : {value: el.tagName === 'SELECT' ? chosen(el) : cut(field(el) ? el.value : text(el), 60)}; };
  H.fill = (id, value) => {
    const at = reach(id); if (at.error) return at;
    const el = find(id), select = el.tagName === 'SELECT', input = el.tagName === 'INPUT';
    if (locked(el)) return {error: 'disabled'};
    if (input && /^(checkbox|radio|submit|reset|button|image|file)$/.test(el.type)) return {error: 'kind', kind: el.type};
    if (!field(el) && !el.isContentEditable) return {error: 'kind', kind: role(el)};
    const start = performance.now();
    el.focus();  // its handlers may redraw, lock or rebuild the control: nothing read before this counts
    if (performance.now() - start > 2000) return {error: 'focus'};  // a dialog held it, and the caller has gone
    if (!el.isConnected) return {error: 'stale'};
    const no = other(id, el); if (no) return no;
    if (locked(el)) return {error: 'disabled'};
    if (select) {
      const {o, ...none} = option(el, value);
      if (!o) return none;
      if (o.disabled || o.parentElement.disabled) return {error: 'disabled'};
      o.selected = true; fire(el); return {done: true};  // where several are allowed, the others stay chosen
    }
    if (field(el)) { const t = taken(el, value); if (t.error) return t; }
    if (input && /^(date|time|datetime-local|month|week|color|range)$/.test(el.type)) {
      const proto = el.ownerDocument.defaultView.HTMLInputElement.prototype;
      Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, value); fire(el); return {done: true};
    }
    if (el.select) el.select(); else el.ownerDocument.getSelection().selectAllChildren(el);
    return {type: true, empty: !(el.value ?? el.textContent)};
  };
  // Asked again right before the keys: they go to whatever has the focus.
  H.ready = id => { const at = reach(id); if (at.error) return at;
    const el = find(id); return locked(el) ? {error: 'disabled'} : focused(el) ? {} : {error: 'focus'}; };
})()
"""

_FORMATS = {"date": "2026-12-31", "time": "14:30", "datetime-local": "2026-12-31T14:30", "month": "2026-12",
            "week": "2026-W52", "color": "#3366ff", "number": "12.5"}
_ACT_ERRORS = {
    "stale": "is gone: the page changed. Call page_list() for current refs",
    "hidden": "is not visible. Open whatever contains it first, then call page_list()",
    "disabled": "is disabled or read-only",
    "trim": "was not changed: the field would drop the extra spaces in it. Leave them out",
    "line": "was not changed: it holds one line, and the text has a line break. To submit, use press_key('Enter')",
    "focus": "did not keep the focus: the page moved it elsewhere. Nothing was typed; call page_list() to see the page now",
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
        self._evaluate(context, _SETUP_JS.replace("tag: 'e'", f"tag: '{_document_tag(frame['loaderId'])}'")
                       .replace("SECRET_WORDS", json.dumps(_SECRET_WORDS), 1))
        return context

    def _evaluate(self, context: int, expression: str, timeout: float | None = None) -> Any:
        reply = self._h.cdp("Runtime.evaluate", _response_timeout=timeout, expression=expression, contextId=context,
                            returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in reply:
            details = reply["exceptionDetails"]
            raise RuntimeError((details.get("exception") or {}).get("description") or details.get("text"))
        return reply.get("result", {}).get("value")

    def _call(self, fn: str, *args: Any, timeout: float | None = None) -> Any:
        """``H.fn(*args)``, once more in the new document if a navigation ended the one it started in."""
        expression = f"H.{fn}({', '.join(json.dumps(a) for a in args)})"
        for attempt in (0, 1):
            try:
                return self._evaluate(self._context(), expression, timeout)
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
        try:
            page = self._call("list", find, max_items, _MAX_TEXT)
        except TimeoutError:  # one opened just now, such as a second one after the first was answered
            if dialog := self._dialog():
                return _dialog_line(dialog)
            raise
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
        self._checked(ref, self._call("aim", ref))
        # Scrolling to it may make the page redraw or load more above it: wait until it stays where it is.
        start = time.monotonic()
        while (aim := self._call("still", ref, _STILL_MS)).get("moved"):
            if time.monotonic() - start > _SETTLE_S:  # the click would go to whatever is there by then
                raise RuntimeError(f"{ref} keeps moving. Nothing was clicked; stop what moves it, or try again later")
        if "error" in aim:
            raise RuntimeError(f"{ref} was there, but the page changed when it was scrolled into view. Nothing was "
                               "clicked; call page_list() to see the page now")
        return self._act(f"clicked {ref}", before, self._h.click_at_xy, aim["x"], aim["y"])

    def fill_ref(self, ref: str, text: Any) -> str:
        """Replace a field's text, or choose a select's option by its label, added to the others where
        several are allowed. Returns what changed."""
        text = str(text)
        before = {**self._start(), "fill": (ref, text)}
        try:
            target = self._checked(ref, self._call("fill", ref, text, timeout=5))
        except TimeoutError:  # moving the focus opened a dialog
            if dialog := self._dialog():
                return f"{ref} was not filled\n{_dialog_line(dialog)}"
            raise
        if target.get("type"):
            self._checked(ref, self._call("ready", ref))
            # Over the selection, in one step: a page that moves the focus between two would get half of it elsewhere.
            if text:
                return self._act(f"filled {ref}", before, self._h.type_text, text)
            if not target["empty"]:
                return self._act(f"filled {ref}", before, self._h.press_key, "Backspace")
        return self._act(f"filled {ref}", before)

    def _checked(self, ref: str, answer: dict) -> dict:
        """``answer``, or RuntimeError with the reason nothing was sent to ``ref``."""
        error = answer.get("error")
        if not error:
            return answer
        if error == "covered":
            raise RuntimeError(f"{ref} is covered by {answer['by']!r}. Nothing was done; close or finish that first")
        if error == "other":
            raise RuntimeError(f"{ref} was listed as {answer['was']} and is now {answer['now']}: the page uses it for something "
                               "else. Nothing was done; call page_list() again before using it")
        if error == "range":
            raise RuntimeError(f"{ref} was not changed: it takes a number from {answer['min']} to {answer['max']}, "
                               + ("any step" if answer["step"] == "any" else f"in steps of {answer['step']}"))
        if error == "length":
            raise RuntimeError(f"{ref} was not changed: it takes at most {answer['max']} characters, not {answer['given']}")
        if error == "option":
            raise RuntimeError(f"{ref} has no such option. Options: {' | '.join(answer['options'])}")
        if error == "kind":
            raise RuntimeError(f"{ref} is a {answer['kind']}, not a text field"
                               + (": use upload_file()" if answer["kind"] == "file" else ": use click_ref()"))
        if error == "format":
            raise RuntimeError(f"{ref} was not changed: a {answer['kind']} field takes a value such as "
                               + _FORMATS[answer["kind"]])
        raise RuntimeError(f"{ref} {_ACT_ERRORS[error]}")

    def _act(self, did: str, before: dict, send: Callable[..., Any] | None = None, *args: Any) -> str:
        """Send one input event, if any is left to send, and report ``did`` with what changed. A dialog may hold the
        event until it is answered, and the tab may close: neither must read as a failure to be tried again."""
        try:
            if send:
                try:
                    send(*args)
                except TimeoutError:
                    if not self._dialog():
                        raise
            return self._changes(did, before)
        except RuntimeError as exc:
            # Told once: the next call would already be about another tab.
            if not str(exc).startswith("tab-closed:"):
                raise
            return f"{did}\nthis tab closed: list_tabs() and switch_tab() to go on in another"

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
            try:
                now = self._where()
                quiet = self._call("quiet")
            except TimeoutError:  # one opened just now
                if dialog := self._dialog():
                    return f"{did}\n{_dialog_line(dialog)}"
                raise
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
        changes = self._call("after", _MAX_CHANGES, *before.get("fill", ()))
        if (held := changes["held"]) is not None:
            out.append("but the page changed the value: it is not what was given" if "value" not in held
                       else f"but the page changed the value: it holds {held['value']!r}")
        out += [f"notice: {n}" for n in changes["notices"]]
        for kind in ("changed", "added", "gone", "redrawn"):
            part = changes[kind]
            out += [f"{'new ref' if kind == 'redrawn' else kind}: {line}" for line in part["lines"]]
            if (more := part["n"] - len(part["lines"])) > 0:
                out.append(f"({more} more {kind}: page_list() shows the page now)")
        if len(out) == 1:
            out.append("no control, notice or url changed")
        return "\n".join(out)


def _document_tag(loader_id: str) -> str:
    """Five letters that start every ref of one document, so a ref kept from an earlier page is refused as gone
    instead of naming another control on this one."""
    n = int.from_bytes(hashlib.sha256(loader_id.encode()).digest()[:4])
    return "".join(chr(97 + n // 26**i % 26) for i in range(5))


def _dialog_line(dialog: dict) -> str:
    return (f"a {dialog.get('type', 'native')} dialog is open: {dialog.get('message', '')!r}. Answer it with "
            "cdp('Page.handleJavaScriptDialog', accept=True or False)")


def install(helpers: Any) -> None:
    """Add the helpers to the harness's own; one of the same name from the workspace's agent_helpers.py stays."""
    page = _Page(helpers)
    for name in ("page_list", "click_ref", "fill_ref"):
        if not hasattr(helpers, name):
            setattr(helpers, name, getattr(page, name))
