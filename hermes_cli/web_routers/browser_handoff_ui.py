"""Self-contained, mobile-first HTML/CSS/JS views for Live Browser Takeover & Blind Secret Fill.

Styled directly on Hermes's Portal Design System (``apps/desktop/src/app/redesign/tokens/``):
- Dark navy canvas (``#0b0b24``) & solid elevated surfaces (``#0d0d1e`` / ``#111129``), with
  automatic ``prefers-color-scheme: light`` support (``#f2f2f2`` / ``#ffffff``).
- Nous/Hermes brand blue primary CTA & active tab underline (``#0000f2`` / ``#8585ff`` on dark),
  live indicator green (``#00f279`` dark / ``#0f6d4a`` light), and AA status chips.
- Flat-over-boxed structure with crisp ``1px`` ink hairlines and sharp Portal radii
  (``2px`` chips, ``3px`` controls/inputs/keycaps, ``4px`` panels, ``8px`` floating modals).
- Monochrome inline SVG icons (zero external CDNs, zero emojis), uppercase monospace signal chips,
  and ``16px`` touch-input sizing so iOS Safari never auto-zooms.
"""
from __future__ import annotations

import html
import json
import re

from browser.handoff import SECURITY_DISCLOSURE, HandoffSession

_SAFE_B64_RE = re.compile(r"^[A-Za-z0-9+/=\s]+$")

_ICON_BACK = (
    '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" '
    'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M10 3.5L5.5 8 10 12.5"/></svg>'
)
_ICON_RELOAD = (
    '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" '
    'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M13 8a5 5 0 1 1-1.35-3.42"/><path d="M13 3v2.5h-2.5"/></svg>'
)
_ICON_LOCK = (
    '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" '
    'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<rect x="3.5" y="7" width="9" height="6.5" rx="1.2"/><path d="M5.5 7V5a2.5 2.5 0 0 1 5 0v2"/></svg>'
)
_ICON_EYE = (
    '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" '
    'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M1.5 8s2.4-4 6.5-4 6.5 4 6.5 4-2.4 4-6.5 4-6.5-4-6.5-4Z"/>'
    '<circle cx="8" cy="8" r="1.8"/></svg>'
)

_PAGE_CSS = """
  :root {
    --canvas:#0b0b24; --elevated:#0d0d1e; --surface:#111129; --control:#181834; --control-hover:#202040;
    --viewport:#07071a; --ink:#f2f2f2; --ink-muted:rgba(242,242,242,0.74); --ink-faint:rgba(242,242,242,0.48);
    --line:rgba(242,242,242,0.12); --line-strong:rgba(242,242,242,0.24);
    --brand:#0000f2; --brand-hover:#1a1aff; --brand-ink:#5c5cff; --on-brand:#f2f2f2;
    --brand-tint:rgba(0,0,242,0.18); --brand-stroke:rgba(133,133,255,0.45);
    --live:#00f279; --chip-good-bg:#005a2e; --chip-good-fg:#e2f5ea;
    --chip-warn-bg:#6b4000; --chip-warn-fg:#fdf0dc; --danger-fg:#ff7373;
    --r-chip:2px; --r-ctrl:3px; --r-card:4px; --r-float:8px;
    --font-sans:'Mona Sans',-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
    --font-mono:'JetBrains Mono',ui-monospace,SFMono-Regular,Menlo,monospace;
  }
  @media (prefers-color-scheme: light) {
    :root {
      --canvas:#f2f2f2; --elevated:#ffffff; --surface:#f7f7fa; --control:#ffffff; --control-hover:#ececf2;
      --viewport:#e8e8ef; --ink:#0b0b24; --ink-muted:rgba(11,11,36,0.64); --ink-faint:rgba(11,11,36,0.44);
      --line:rgba(11,11,36,0.10); --line-strong:rgba(11,11,36,0.22);
      --brand:#0000f2; --brand-hover:#0000cc; --brand-ink:#0000f2; --on-brand:#f2f2f2;
      --brand-tint:rgba(0,0,242,0.08); --brand-stroke:rgba(0,0,242,0.35);
      --live:#0f6d4a; --chip-good-bg:#e6f4ec; --chip-good-fg:#007a3d;
      --chip-warn-bg:#fff4e0; --chip-warn-fg:#8a4b00; --danger-fg:#b42318;
    }
  }
  * { box-sizing:border-box; -webkit-tap-highlight-color:transparent; }
  html, body { margin:0; padding:0; height:100%; background:var(--canvas); color:var(--ink);
                font-family:var(--font-sans); font-size:14px; -webkit-font-smoothing:antialiased; }
  .shell { display:flex; flex-direction:column; height:100dvh; max-width:1080px; margin:0 auto;
            background:var(--elevated); }
  .topbar { display:flex; align-items:center; gap:8px; padding:9px 12px; background:var(--elevated);
             border-bottom:1px solid var(--line); flex-shrink:0; }
  body.embedded .brandmark, body.embedded .donebtn, body.embedded .banner { display:none; }
  .brandmark { display:inline-flex; align-items:center; gap:7px; flex-shrink:0; white-space:nowrap; }
  .sigil { font-size:15px; line-height:1; color:var(--brand-ink); }
  .wordmark { font-family:var(--font-mono); font-size:11px; font-weight:600; letter-spacing:0.06em;
               text-transform:uppercase; color:var(--ink); }
  .livedot { width:6px; height:6px; border-radius:999px; background:var(--live); flex-shrink:0; }
  .urlpill { flex:1; min-width:0; background:var(--surface); border:1px solid var(--line);
              border-radius:var(--r-ctrl); padding:5px 9px; font-family:var(--font-mono); font-size:11.5px;
              color:var(--ink-muted); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .iconbtn { display:inline-flex; align-items:center; justify-content:center; width:30px; height:30px;
              background:var(--control); color:var(--ink); border:1px solid var(--line);
              border-radius:var(--r-ctrl); cursor:pointer; flex-shrink:0; }
  .iconbtn:hover { background:var(--control-hover); }
  .iconbtn:focus-visible, .donebtn:focus-visible, .keybtn:focus-visible, .submitbtn:focus-visible {
    outline:2px solid var(--brand-ink); outline-offset:1px;
  }
  .donebtn { background:var(--brand); color:var(--on-brand); border:1px solid var(--brand);
              border-radius:var(--r-ctrl); padding:6px 12px; font-weight:600; font-size:12.5px;
              cursor:pointer; flex-shrink:0; white-space:nowrap; }
  .donebtn:hover { background:var(--brand-hover); }
  .donebtn:disabled { opacity:0.4; cursor:default; }
  .banner { padding:8px 12px; background:var(--surface); border-bottom:1px solid var(--line);
             font-size:12.5px; color:var(--ink-muted); flex-shrink:0; line-height:1.42; }
  .banner-row { display:flex; align-items:baseline; gap:8px; flex-wrap:wrap; }
  .chip { display:inline-flex; align-items:center; gap:4px; border-radius:var(--r-chip);
           padding:2px 6px; font-family:var(--font-mono); font-size:10px; font-weight:600;
           letter-spacing:0.05em; text-transform:uppercase; flex-shrink:0; }
  .chip.warn { background:var(--chip-warn-bg); color:var(--chip-warn-fg); }
  .chip.good { background:var(--chip-good-bg); color:var(--chip-good-fg); }
  .reason-txt { color:var(--ink); }
  .banner details { margin-top:4px; }
  .banner summary { display:inline-flex; align-items:center; gap:5px; cursor:pointer; color:var(--brand-ink);
                     font-family:var(--font-mono); font-size:11px; letter-spacing:0.02em; list-style:none; }
  .banner summary::-webkit-details-marker { display:none; }
  .banner details p { margin:5px 0 0; font-size:11.5px; color:var(--ink-muted); }
  .tabs { display:flex; gap:0; padding:0 12px; background:var(--elevated);
           border-bottom:1px solid var(--line); flex-shrink:0; }
  .tab { position:relative; padding:9px 14px; border:none; border-bottom:2px solid transparent;
          background:transparent; color:var(--ink-muted); font-family:var(--font-mono); font-size:11.5px;
          font-weight:600; letter-spacing:0.05em; text-transform:uppercase; cursor:pointer; }
  .tab:hover { color:var(--ink); }
  .tab.active { color:var(--ink); border-bottom-color:var(--brand-ink); }
  .pane { flex:1; min-height:0; display:none; flex-direction:column; background:var(--elevated); }
  .pane.active { display:flex; }
  .viewport-wrap { flex:1; min-height:0; overflow:auto; display:flex; align-items:center;
                    justify-content:center; padding:10px; background:var(--viewport); position:relative;
                    touch-action:manipulation; }
  #screen { max-width:100%; max-height:100%; width:auto; height:auto; object-fit:contain; display:block;
             border-radius:var(--r-card); border:1px solid var(--line);
             box-shadow:0 8px 24px rgba(0,0,0,0.42); cursor:crosshair; user-select:none; -webkit-user-select:none; }
  .kbdbar { display:flex; flex-direction:column; gap:7px; padding:9px 12px; background:var(--elevated);
             border-top:1px solid var(--line); flex-shrink:0; padding-bottom:max(9px, env(safe-area-inset-bottom)); }
  .kbd-input-row { display:flex; gap:6px; align-items:center; }
  .kbd-input-row input { flex:1; min-width:0; background:var(--surface); color:var(--ink);
                          border:1px solid var(--line-strong); border-radius:var(--r-ctrl);
                          padding:8px 10px; font-size:16px; outline:none; font-family:var(--font-sans); }
  .kbd-input-row input::placeholder { color:var(--ink-faint); font-size:13.5px; }
  .kbd-input-row input:focus { border-color:var(--brand-ink); }
  .kbd-keys-row { display:grid; grid-template-columns:repeat(5, 1fr); gap:6px; }
  .keybtn { display:inline-flex; align-items:center; justify-content:center; background:var(--control);
             color:var(--ink); border:1px solid var(--line); border-radius:var(--r-ctrl);
             padding:7px 8px; font-family:var(--font-mono); font-size:11.5px; font-weight:600;
             letter-spacing:0.03em; cursor:pointer; white-space:nowrap; }
  .keybtn:hover { background:var(--control-hover); }
  .keybtn.primary { background:var(--brand); border-color:var(--brand); color:var(--on-brand);
                     font-family:var(--font-sans); font-size:13px; padding:9px 15px; }
  .keybtn.primary:hover { background:var(--brand-hover); }
  .keybtn.icon { width:38px; height:38px; padding:0; }
  .secret-wrap { flex:1; overflow:auto; padding:16px 14px; display:flex; flex-direction:column; gap:14px;
                  max-width:500px; width:100%; margin:0 auto; }
  .privacy-note { display:flex; align-items:flex-start; gap:8px; padding:10px 12px;
                   background:var(--brand-tint); border-left:2px solid var(--brand-ink);
                   border-radius:var(--r-chip); font-size:12px; line-height:1.45; color:var(--ink); }
  .privacy-note svg { flex-shrink:0; margin-top:2px; color:var(--brand-ink); }
  .subtabs { display:grid; grid-template-columns:repeat(3, 1fr); gap:4px; padding:3px;
              background:var(--surface); border:1px solid var(--line); border-radius:var(--r-ctrl); }
  .subtab { background:transparent; color:var(--ink-muted); border:none; border-radius:var(--r-chip);
             padding:7px 6px; font-family:var(--font-mono); font-size:11px; font-weight:600;
             letter-spacing:0.04em; text-transform:uppercase; cursor:pointer; text-align:center; }
  .subtab.active { background:var(--control-hover); color:var(--ink); }
  .card { display:none; flex-direction:column; gap:12px; padding-top:4px; }
  .card.active { display:flex; }
  .card h2 { margin:0; font-size:14px; font-weight:600; color:var(--ink); }
  .field { display:flex; flex-direction:column; gap:5px; }
  .field label { font-family:var(--font-mono); font-size:11px; letter-spacing:0.04em;
                  text-transform:uppercase; color:var(--ink-muted); }
  .field input { background:var(--surface); color:var(--ink); border:1px solid var(--line-strong);
                  border-radius:var(--r-ctrl); padding:9px 11px; font-size:16px; outline:none;
                  font-family:var(--font-sans); }
  .field input:focus { border-color:var(--brand-ink); }
  .row { display:flex; gap:10px; }
  .row > .field { flex:1; min-width:0; }
  .checkrow { display:flex; align-items:center; gap:9px; font-size:13px; color:var(--ink-muted); cursor:pointer; }
  .checkrow input[type=checkbox] { appearance:none; -webkit-appearance:none; width:16px; height:16px; margin:0;
                                    flex-shrink:0; background:var(--surface); border:1px solid var(--line-strong);
                                    border-radius:var(--r-ctrl); cursor:pointer; position:relative; }
  .checkrow input[type=checkbox]:checked { background:var(--brand); border-color:var(--brand); }
  .checkrow input[type=checkbox]:checked::after { content:''; position:absolute; left:4px; top:1px; width:5px;
                                                   height:9px; border:solid var(--on-brand); border-width:0 2px 2px 0;
                                                   transform:rotate(45deg); }
  .submitbtn { background:var(--brand); color:var(--on-brand); border:1px solid var(--brand);
                border-radius:var(--r-ctrl); padding:10px 14px; font-weight:600; font-size:13.5px; cursor:pointer; }
  .submitbtn:hover { background:var(--brand-hover); }
  .statusmsg { font-family:var(--font-mono); font-size:11.5px; min-height:18px; color:var(--live); }
  .statusmsg.err { color:var(--danger-fg); }
  .done-overlay { position:fixed; inset:0; background:rgba(11,11,36,0.92); display:none;
                   align-items:center; justify-content:center; padding:24px; z-index:99; }
  .done-overlay.show { display:flex; }
  .done-box { max-width:360px; width:100%; background:var(--elevated); border:1px solid var(--line-strong);
               border-radius:var(--r-float); padding:22px; text-align:left;
               box-shadow:0 8px 24px rgba(0,0,0,0.5); }
  .done-box h2 { margin:8px 0 6px; font-size:16px; font-weight:600; }
  .done-box p { margin:0; color:var(--ink-muted); font-size:13px; line-height:1.5; }
"""

_PAGE_JS = r"""
// Derive BASE from the current pathname so reverse-proxy subpaths (X-Forwarded-Prefix / public_url)
// keep /ws, /frame, /input, /secret, and /done under the exact mounted prefix.
const BASE = (location.pathname && location.pathname.includes('/api/browser-handoff/'))
  ? location.pathname.replace(/\/+$/, '')
  : ('/api/browser-handoff/' + encodeURIComponent(TOKEN));
if (new URLSearchParams(location.search).get('embed') === '1') {
  document.body.classList.add('embedded');
}
let pageW = 1280, pageH = 720, ws = null, pollTimer = null, settled = false;

try {
  if (window.Telegram && window.Telegram.WebApp) {
    window.Telegram.WebApp.ready();
    window.Telegram.WebApp.expand();
  }
} catch (_) {}

function switchTab(name) {
  for (const t of ['live', 'secret']) {
    document.getElementById('tab-' + t).classList.toggle('active', t === name);
    document.getElementById('pane-' + t).classList.toggle('active', t === name);
  }
}
switchTab(INITIAL_TAB);

function switchSecretKind(kind) {
  for (const k of ['login', 'code', 'card']) {
    document.getElementById('sub-' + k).classList.toggle('active', k === kind);
    document.getElementById('form-' + k).classList.toggle('active', k === kind);
  }
}
switchSecretKind('login');

function showDone() {
  settled = true;
  if (pollTimer) clearInterval(pollTimer);
  try { if (ws) ws.close(); } catch (_) {}
  document.getElementById('donebtn').disabled = true;
  document.getElementById('doneOverlay').classList.add('show');
  try {
    if (window.Telegram && window.Telegram.WebApp) {
      setTimeout(() => window.Telegram.WebApp.close(), 700);
    }
  } catch (_) {}
}

function applyFrame(msg) {
  if (msg.width) pageW = msg.width;
  if (msg.height) pageH = msg.height;
  if (msg.url) document.getElementById('urlpill').textContent = msg.url;
  if (msg.jpeg_b64) document.getElementById('screen').src = 'data:image/jpeg;base64,' + msg.jpeg_b64;
}

function sendWsOrHttp(payload) {
  if (settled) return;
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  } else {
    fetch(BASE + '/input', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload)
    }).then(() => fetchFrameOnce()).catch(() => {});
  }
}

function connectWs() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  try {
    ws = new WebSocket(proto + '//' + location.host + BASE + '/ws');
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === 'frame') applyFrame(msg);
        else if (msg.type === 'ended') showDone();
      } catch (_) {}
    };
    ws.onclose = () => { if (!settled && !pollTimer) startHttpPolling(); };
    ws.onerror = () => { if (!settled && !pollTimer) startHttpPolling(); };
  } catch (_) {
    startHttpPolling();
  }
}

function fetchFrameOnce() {
  if (settled) return;
  fetch(BASE + '/frame').then(async (r) => {
    if (r.status === 410 || r.status === 403) { showDone(); return; }
    if (!r.ok) return;
    applyFrame(await r.json());
  }).catch(() => {});
}

function startHttpPolling() {
  fetchFrameOnce();
  pollTimer = setInterval(fetchFrameOnce, 500);
}

const imgEl = document.getElementById('screen');
function toPageCoords(ev) {
  const rect = imgEl.getBoundingClientRect();
  if (!rect.width || !rect.height) return { x: 0, y: 0 };
  const rx = (ev.clientX - rect.left) / rect.width;
  const ry = (ev.clientY - rect.top) / rect.height;
  return { x: Math.max(0, Math.min(pageW, rx * pageW)), y: Math.max(0, Math.min(pageH, ry * pageH)) };
}

imgEl.addEventListener('pointerdown', (ev) => {
  ev.preventDefault();
  const pt = toPageCoords(ev);
  sendWsOrHttp({ type: 'mouse', event_type: 'mousePressed', x: pt.x, y: pt.y, button: 'left', click_count: 1 });
  sendWsOrHttp({ type: 'mouse', event_type: 'mouseReleased', x: pt.x, y: pt.y, button: 'left', click_count: 1 });
});

imgEl.addEventListener('wheel', (ev) => {
  ev.preventDefault();
  const pt = toPageCoords(ev);
  sendWsOrHttp({ type: 'mouse', event_type: 'mouseWheel', x: pt.x, y: pt.y, delta_x: ev.deltaX, delta_y: ev.deltaY });
}, { passive: false });

function scrollPage(dy) {
  sendWsOrHttp({ type: 'mouse', event_type: 'mouseWheel', x: pageW / 2, y: pageH / 2, delta_x: 0, delta_y: dy });
}

const kbdInput = document.getElementById('kbdInput');
kbdInput.addEventListener('keydown', (ev) => {
  if (ev.key === 'Enter') {
    ev.preventDefault();
    if (kbdInput.value) sendTyped();
    sendSpecialKey('Enter', 13);
  }
});

function toggleMask() { kbdInput.type = kbdInput.type === 'password' ? 'text' : 'password'; }

function sendTyped() {
  const val = kbdInput.value;
  if (!val) return;
  kbdInput.value = '';
  sendWsOrHttp({ type: 'text', text: val });
}

function sendSpecialKey(key, code) {
  sendWsOrHttp({ type: 'key', event_type: 'keyDown', key, code: key, key_code: code });
  sendWsOrHttp({ type: 'key', event_type: 'keyUp', key, code: key, key_code: code });
}

function navAction(action) { sendWsOrHttp({ type: 'nav', action }); }

async function submitSecret(ev, kind) {
  ev.preventDefault();
  const st = document.getElementById('st-' + kind);
  st.className = 'statusmsg';
  st.textContent = 'Injecting directly into browser…';
  const body = {};
  if (kind === 'login') {
    body.identifier = document.getElementById('sec-id').value;
    body.password = document.getElementById('sec-pw').value;
    body.save_to_vault = document.getElementById('sec-save').checked;
  } else if (kind === 'code') {
    body.code = document.getElementById('sec-code').value;
  } else if (kind === 'card') {
    body.card_number = document.getElementById('sec-cn').value;
    body.card_exp = document.getElementById('sec-exp').value;
    body.card_cvc = document.getElementById('sec-cvc').value;
  }
  try {
    const r = await fetch(BASE + '/secret', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
    });
    const data = await r.json();
    if (r.ok && data.ok) {
      st.textContent = 'Filled: ' + (data.filled_fields || []).join(', ') +
        (data.saved_to_vault ? ' · saved to Vault' : '') + ' (never seen by agent)';
      for (const id of ['sec-pw', 'sec-code', 'sec-cn', 'sec-cvc']) {
        const el = document.getElementById(id);
        if (el) el.value = '';
      }
      fetchFrameOnce();
    } else {
      st.className = 'statusmsg err';
      st.textContent = data.error || 'No matching field found on this page — switch to Live browser to tap the field.';
    }
  } catch (_) {
    st.className = 'statusmsg err';
    st.textContent = 'Could not reach gateway.';
  }
}

async function finishHandoff() {
  const btn = document.getElementById('donebtn');
  btn.disabled = true;
  try { await fetch(BASE + '/done', { method: 'POST' }); } catch (_) {}
  showDone();
}

connectWs();
"""


def render_expired_page(status: str = "ended") -> str:
    safe_status = html.escape(status)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1">
<title>Hermes Computer — {safe_status.title()}</title>
<style>
  body {{ margin:0; font-family:'Mona Sans',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
         background:#0b0b24; color:#f2f2f2; display:flex; align-items:center; justify-content:center;
         min-height:100vh; padding:24px; box-sizing:border-box; }}
  .box {{ max-width:380px; width:100%; background:#0d0d1e; border:1px solid rgba(242,242,242,0.14);
          border-radius:8px; padding:22px; box-shadow:0 8px 24px rgba(0,0,0,0.5); }}
  .eyebrow {{ font-family:'JetBrains Mono',ui-monospace,monospace; font-size:10.5px; letter-spacing:0.06em;
              text-transform:uppercase; color:#8585ff; margin-bottom:8px; }}
  h1 {{ margin:0 0 8px; font-size:16px; font-weight:600; }}
  p {{ margin:0; color:rgba(242,242,242,0.62); font-size:13px; line-height:1.5; }}
</style></head><body><div class="box">
  <div class="eyebrow">☤ Hermes · Computer</div>
  <h1>Handoff {safe_status}</h1>
  <p>Control has returned to the agent and this temporary link is no longer active. You can close this window.</p>
</div></body></html>"""


def render_completed_readonly_page(site: str, frame: dict) -> str:
    raw_b64 = str(frame.get("jpeg_b64") or "")
    safe_b64 = raw_b64 if raw_b64 and _SAFE_B64_RE.fullmatch(raw_b64) else ""
    img_html = (
        '<div class="snap-wrap">'
        f'<div class="snap-bar">{_ICON_LOCK}<span>FROZEN SNAPSHOT · NON-INTERACTIVE</span></div>'
        f'<img src="data:image/jpeg;base64,{safe_b64}" alt="Completed browser state" />'
        '</div>'
        if safe_b64
        else ""
    )
    cur_url = html.escape(str(frame.get("url") or site))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1">
<title>Hermes Computer · Done</title>
<style>
  :root {{
    --canvas:#0b0b24; --elevated:#0d0d1e; --surface:#111129; --ink:#f2f2f2;
    --ink-muted:rgba(242,242,242,0.62); --line:rgba(242,242,242,0.12);
    --brand-ink:#8585ff; --chip-bg:#005a2e; --chip-fg:#e2f5ea;
  }}
  @media (prefers-color-scheme: light) {{
    :root {{
      --canvas:#f2f2f2; --elevated:#ffffff; --surface:#f7f7fa; --ink:#0b0b24;
      --ink-muted:rgba(11,11,36,0.64); --line:rgba(11,11,36,0.12);
      --brand-ink:#0000f2; --chip-bg:#e6f4ec; --chip-fg:#007a3d;
    }}
  }}
  body {{ margin:0; font-family:'Mona Sans',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
         background:var(--canvas); color:var(--ink); padding:14px; box-sizing:border-box; min-height:100dvh;
         display:flex; flex-direction:column; justify-content:center; overflow-x:hidden; }}
  .box {{ max-width:min(720px, 100%); width:100%; margin:0 auto; background:var(--elevated);
          border:1px solid var(--line); border-radius:8px; padding:18px; box-sizing:border-box;
          overflow:hidden; box-shadow:0 8px 24px rgba(0,0,0,0.45); }}
  .hdr {{ display:flex; align-items:center; justify-content:space-between; gap:10px; }}
  .title {{ display:inline-flex; align-items:center; gap:7px; font-family:'JetBrains Mono',ui-monospace,monospace;
            font-size:11.5px; font-weight:600; letter-spacing:0.06em; text-transform:uppercase; }}
  .sigil {{ color:var(--brand-ink); font-size:15px; }}
  .pill {{ background:var(--chip-bg); color:var(--chip-fg); border-radius:2px; padding:3px 7px;
           font-family:'JetBrains Mono',ui-monospace,monospace; font-size:10px; font-weight:600;
           letter-spacing:0.05em; text-transform:uppercase; white-space:nowrap; }}
  .url {{ margin-top:10px; color:var(--ink); font-size:12px; word-break:break-all;
          font-family:'JetBrains Mono',ui-monospace,monospace; }}
  p {{ color:var(--ink-muted); font-size:13px; line-height:1.45; margin:6px 0 0; }}
  .snap-wrap {{ margin-top:14px; border-radius:4px; overflow:hidden; border:1px solid var(--line);
                background:#07071a; }}
  .snap-bar {{ display:flex; align-items:center; gap:6px; padding:6px 10px; background:var(--surface);
               border-bottom:1px solid var(--line); color:var(--ink);
               font-family:'JetBrains Mono',ui-monospace,monospace; font-size:10.5px; font-weight:600;
               letter-spacing:0.05em; }}
  .snap-bar svg {{ color:var(--brand-ink); flex-shrink:0; }}
  .snap-wrap img {{ display:block; max-width:100%; width:100%; max-height:60dvh; object-fit:contain;
                    opacity:0.90; pointer-events:none; }}
</style></head><body><div class="box">
  <div class="hdr"><span class="title"><span class="sigil">☤</span>Hermes · Computer</span><span class="pill">Done (read-only)</span></div>
  <div class="url">{cur_url}</div>
  <p>Control has returned to the agent and write access for this handoff link is closed.</p>
  {img_html}
</div></body></html>"""


def render_handoff_page(sess: HandoffSession, raw_token: str) -> str:
    """Self-contained, mobile-first Live Takeover + Blind Secret Fill UI on Hermes Portal tokens."""
    summary = sess.public_summary()
    site = html.escape(summary["site"])
    reason = html.escape(summary["reason"])
    disclosure = html.escape(SECURITY_DISCLOSURE)
    initial_tab = "secret" if summary["mode"] == "secret" else "live"
    token_json = json.dumps(raw_token)
    initial_tab_json = json.dumps(initial_tab)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no,viewport-fit=cover">
<title>Hermes Computer — {site}</title>
<style>{_PAGE_CSS}</style>
</head>
<body>
<div class="shell">
  <div class="topbar">
    <span class="brandmark"><span class="sigil">☤</span><span class="wordmark">Computer</span><span class="livedot"></span></span>
    <span class="urlpill" id="urlpill">{site}</span>
    <button class="iconbtn" type="button" onclick="navAction('back')" title="Back" aria-label="Back">{_ICON_BACK}</button>
    <button class="iconbtn" type="button" onclick="navAction('reload')" title="Reload" aria-label="Reload">{_ICON_RELOAD}</button>
    <button class="donebtn" id="donebtn" type="button" onclick="finishHandoff()">I'm done</button>
  </div>
  <div class="banner">
    <div class="banner-row"><span class="chip warn">Action needed</span><span class="reason-txt">{reason}</span></div>
    <details>
      <summary>{_ICON_LOCK}<span>Model-blind privacy note ▾</span></summary>
      <p>{disclosure}</p>
    </details>
  </div>
  <div class="tabs">
    <button class="tab" id="tab-live" type="button" onclick="switchTab('live')">Live browser</button>
    <button class="tab" id="tab-secret" type="button" onclick="switchTab('secret')">Secret fill (blind)</button>
  </div>

  <div class="pane" id="pane-live">
    <div class="viewport-wrap" id="vpwrap">
      <img id="screen" alt="Live browser view" draggable="false" />
    </div>
    <div class="kbdbar">
      <div class="kbd-input-row">
        <input id="kbdInput" type="text" placeholder="Type into focused field…"
               autocomplete="off" autocorrect="off" autocapitalize="off" spellcheck="false" />
        <button class="keybtn icon" type="button" id="maskToggle" onclick="toggleMask()" title="Hide/show typed text" aria-label="Toggle password mask">{_ICON_EYE}</button>
        <button class="keybtn primary" type="button" onclick="sendTyped()">Type</button>
      </div>
      <div class="kbd-keys-row">
        <button class="keybtn" type="button" onclick="sendSpecialKey('Backspace', 8)">DEL</button>
        <button class="keybtn" type="button" onclick="sendSpecialKey('Tab', 9)">TAB</button>
        <button class="keybtn" type="button" onclick="sendSpecialKey('Enter', 13)">ENTER</button>
        <button class="keybtn" type="button" onclick="scrollPage(-260)">↑ UP</button>
        <button class="keybtn" type="button" onclick="scrollPage(260)">↓ DOWN</button>
      </div>
    </div>
  </div>

  <div class="pane" id="pane-secret">
    <div class="secret-wrap">
      <div class="privacy-note">
        {_ICON_LOCK}
        <div><strong>Model-blind injection:</strong> values go straight into the active tab and are
        redacted from all future snapshots. The agent never sees your password, code, or card.</div>
      </div>
      <div class="subtabs">
        <button class="subtab" id="sub-login" type="button" onclick="switchSecretKind('login')">Sign-in</button>
        <button class="subtab" id="sub-code" type="button" onclick="switchSecretKind('code')">2FA Code</button>
        <button class="subtab" id="sub-card" type="button" onclick="switchSecretKind('card')">Card</button>
      </div>
      <form class="card" id="form-login" onsubmit="submitSecret(event, 'login')">
        <h2>Sign-in credentials</h2>
        <div class="field"><label for="sec-id">Email or username (optional)</label>
          <input id="sec-id" type="text" autocomplete="username" placeholder="you@example.com" /></div>
        <div class="field"><label for="sec-pw">Password</label>
          <input id="sec-pw" type="password" autocomplete="current-password" placeholder="••••••••••••" /></div>
        <label class="checkrow"><input id="sec-save" type="checkbox" /> Save login to encrypted Hermes Vault</label>
        <button class="submitbtn" type="submit">Fill into browser (blind)</button>
        <div class="statusmsg" id="st-login"></div>
      </form>
      <form class="card" id="form-code" onsubmit="submitSecret(event, 'code')">
        <h2>One-time verification code</h2>
        <div class="field"><label for="sec-code">Verification code</label>
          <input id="sec-code" type="password" inputmode="numeric" autocomplete="one-time-code" placeholder="123456" /></div>
        <button class="submitbtn" type="submit">Fill code into browser (blind)</button>
        <div class="statusmsg" id="st-code"></div>
      </form>
      <form class="card" id="form-card" onsubmit="submitSecret(event, 'card')">
        <h2>One-time payment card</h2>
        <div class="field"><label for="sec-cn">Card number</label>
          <input id="sec-cn" type="password" inputmode="numeric" autocomplete="cc-number" placeholder="•••• •••• •••• ••••" /></div>
        <div class="row">
          <div class="field"><label for="sec-exp">Expiry (MM/YY)</label>
            <input id="sec-exp" type="text" inputmode="numeric" autocomplete="cc-exp" placeholder="08/28" /></div>
          <div class="field"><label for="sec-cvc">CVC</label>
            <input id="sec-cvc" type="password" inputmode="numeric" autocomplete="cc-csc" placeholder="•••" /></div>
        </div>
        <button class="submitbtn" type="submit">Fill card into browser (blind)</button>
        <div class="statusmsg" id="st-card"></div>
      </form>
    </div>
  </div>
</div>

<div class="done-overlay" id="doneOverlay">
  <div class="done-box">
    <span class="chip good">Done</span>
    <h2>Control returned</h2>
    <p>The agent has resumed on this browser tab and this temporary link is revoked. You can close this window.</p>
  </div>
</div>

<script>
const TOKEN = {token_json};
const INITIAL_TAB = {initial_tab_json};
{_PAGE_JS}
</script>
</body>
</html>"""
