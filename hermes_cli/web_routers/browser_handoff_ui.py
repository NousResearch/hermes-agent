"""Self-contained, mobile-first HTML/CSS/JS views for Live Browser Takeover & Blind Secret Fill."""
from __future__ import annotations

import html
import json
import re

from browser.handoff import SECURITY_DISCLOSURE, HandoffSession

_SAFE_B64_RE = re.compile(r"^[A-Za-z0-9+/=\s]+$")

_PAGE_CSS = """
  :root {
    --bg:#0d1015; --card:#161b23; --card-2:#1d2430; --border:#2a3342;
    --text:#eef2f7; --muted:#97a3b6; --accent:#22c55e; --accent-2:#3b82f6; --danger:#ef4444;
  }
  * { box-sizing:border-box; -webkit-tap-highlight-color:transparent; }
  html, body { margin:0; padding:0; height:100%; background:var(--bg); color:var(--text);
                font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,sans-serif; }
  .shell { display:flex; flex-direction:column; height:100dvh; max-width:1080px; margin:0 auto; }
  .topbar { display:flex; align-items:center; gap:8px; padding:10px 12px; background:var(--card);
             border-bottom:1px solid var(--border); flex-shrink:0; }
  body.embedded .badge, body.embedded .donebtn, body.embedded .banner { display:none; }
  .badge { display:inline-flex; align-items:center; gap:6px; font-weight:600; font-size:14px; white-space:nowrap; }
  .dot { width:8px; height:8px; border-radius:999px; background:var(--accent); box-shadow:0 0 8px var(--accent); }
  .urlpill { flex:1; min-width:0; background:var(--card-2); border:1px solid var(--border); border-radius:10px;
              padding:6px 10px; font-size:12px; color:var(--muted); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .iconbtn { background:var(--card-2); color:var(--text); border:1px solid var(--border); border-radius:10px;
              padding:6px 10px; font-size:13px; cursor:pointer; flex-shrink:0; }
  .iconbtn:active { opacity:0.75; }
  .donebtn { background:var(--accent); color:#04130a; border:none; border-radius:10px; padding:7px 14px;
              font-weight:700; font-size:13px; cursor:pointer; flex-shrink:0; }
  .donebtn:disabled { opacity:0.5; cursor:default; }
  .banner { padding:8px 12px; background:#121720; border-bottom:1px solid var(--border); font-size:12px;
             color:var(--muted); display:flex; flex-direction:column; gap:3px; flex-shrink:0; }
  .banner strong { color:var(--text); font-weight:600; }
  .tabs { display:flex; gap:6px; padding:8px 12px 0; background:var(--bg); flex-shrink:0; }
  .tab { flex:1; padding:8px 10px; border-radius:10px 10px 0 0; border:1px solid var(--border);
          border-bottom:none; background:var(--card); color:var(--muted); font-weight:600; font-size:13px; cursor:pointer; }
  .tab.active { background:var(--card-2); color:var(--text); border-color:#3a465b; }
  .pane { flex:1; min-height:0; display:none; flex-direction:column; background:var(--card-2);
           border-top:1px solid #3a465b; }
  .pane.active { display:flex; }
  .viewport-wrap { flex:1; min-height:0; overflow:auto; display:flex; align-items:flex-start;
                    justify-content:center; padding:8px; background:#090b0f; position:relative; touch-action:manipulation; }
  #screen { max-width:100%; height:auto; border-radius:8px; border:1px solid var(--border);
             box-shadow:0 8px 24px rgba(0,0,0,0.45); cursor:crosshair; user-select:none; -webkit-user-select:none; }
  .kbdbar { display:flex; flex-wrap:wrap; gap:6px; padding:8px 10px; background:var(--card);
             border-top:1px solid var(--border); flex-shrink:0; padding-bottom:max(8px, env(safe-area-inset-bottom)); }
  .kbdbar input { flex:1; min-width:160px; background:var(--bg); color:var(--text); border:1px solid var(--border);
                   border-radius:10px; padding:9px 11px; font-size:15px; outline:none; }
  .kbdbar input:focus { border-color:var(--accent-2); }
  .keybtn { background:var(--card-2); color:var(--text); border:1px solid var(--border); border-radius:10px;
             padding:8px 11px; font-size:13px; font-weight:600; cursor:pointer; }
  .keybtn.primary { background:var(--accent-2); border-color:var(--accent-2); color:#fff; }
  .secret-wrap { flex:1; overflow:auto; padding:14px; display:flex; flex-direction:column; gap:12px;
                  max-width:560px; width:100%; margin:0 auto; }
  .privacy-pill { background:rgba(34,197,94,0.12); border:1px solid rgba(34,197,94,0.35); color:#86efac;
                   padding:9px 12px; border-radius:10px; font-size:12px; line-height:1.45; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px;
           display:flex; flex-direction:column; gap:10px; }
  .card h2 { margin:0; font-size:14px; }
  .field { display:flex; flex-direction:column; gap:4px; }
  .field label { font-size:12px; color:var(--muted); }
  .field input { background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:10px;
                  padding:10px 12px; font-size:15px; outline:none; }
  .field input:focus { border-color:var(--accent-2); }
  .row { display:flex; gap:8px; }
  .row > .field { flex:1; min-width:0; }
  .checkrow { display:flex; align-items:center; gap:8px; font-size:13px; color:var(--muted); }
  .submitbtn { background:var(--accent-2); color:#fff; border:none; border-radius:10px; padding:10px 14px;
                font-weight:700; font-size:14px; cursor:pointer; }
  .statusmsg { font-size:12px; min-height:18px; color:#86efac; }
  .statusmsg.err { color:#fca5a5; }
  .done-overlay { position:fixed; inset:0; background:rgba(13,16,21,0.92); display:none;
                   align-items:center; justify-content:center; padding:24px; z-index:99; }
  .done-overlay.show { display:flex; }
  .done-box { max-width:360px; width:100%; background:var(--card); border:1px solid var(--border);
               border-radius:16px; padding:24px; text-align:center; }
  .done-box h2 { margin:0 0 8px; font-size:18px; }
  .done-box p { margin:0; color:var(--muted); font-size:14px; line-height:1.5; }
"""

_PAGE_JS = r"""
const BASE = '/api/browser-handoff/' + encodeURIComponent(TOKEN);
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
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
         background:#0f1115; color:#eef1f6; display:flex; align-items:center; justify-content:center;
         min-height:100vh; padding:24px; box-sizing:border-box; }}
  .box {{ max-width:380px; width:100%; background:#181c23; border:1px solid #2a3140;
          border-radius:16px; padding:24px; text-align:center; }}
  h1 {{ margin:0 0 8px; font-size:18px; }}
  p {{ margin:0; color:#9aa4b2; font-size:14px; line-height:1.5; }}
</style></head><body><div class="box">
  <h1>Computer handoff {safe_status}</h1>
  <p>Control has returned to the agent and this temporary link is no longer active. You can close this window.</p>
</div></body></html>"""


def render_completed_readonly_page(site: str, frame: dict) -> str:
    raw_b64 = str(frame.get("jpeg_b64") or "")
    safe_b64 = raw_b64 if raw_b64 and _SAFE_B64_RE.fullmatch(raw_b64) else ""
    img_html = (
        f'<img src="data:image/jpeg;base64,{safe_b64}" '
        'style="max-width:100%;border-radius:10px;border:1px solid #2a3342;margin-top:12px" '
        'alt="Completed browser state" />'
        if safe_b64
        else ""
    )
    cur_url = html.escape(str(frame.get("url") or site))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1">
<title>Computer · Done</title>
<style>
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
         background:#0d1015; color:#eef2f7; padding:20px; box-sizing:border-box; }}
  .box {{ max-width:760px; margin:0 auto; background:#161b23; border:1px solid #2a3342;
          border-radius:16px; padding:20px; }}
  .hdr {{ display:flex; align-items:center; justify-content:space-between; gap:10px; }}
  .pill {{ background:rgba(34,197,94,0.16); color:#86efac; border:1px solid rgba(34,197,94,0.4);
           border-radius:999px; padding:3px 10px; font-size:12px; font-weight:700; }}
  .url {{ margin-top:8px; color:#97a3b6; font-size:12px; word-break:break-all; }}
  p {{ color:#97a3b6; font-size:13px; line-height:1.5; margin:10px 0 0; }}
</style></head><body><div class="box">
  <div class="hdr"><strong>🖥 Computer</strong><span class="pill">Done (read-only)</span></div>
  <div class="url">{cur_url}</div>
  <p>Control has returned to the agent and write access for this handoff link is closed.</p>
  {img_html}
</div></body></html>"""


def render_handoff_page(sess: HandoffSession, raw_token: str) -> str:
    """Self-contained, mobile-first Live Takeover + Blind Secret Fill UI (zero external CDNs)."""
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
<title>Computer — {site}</title>
<style>{_PAGE_CSS}</style>
</head>
<body>
<div class="shell">
  <div class="topbar">
    <span class="badge"><span class="dot"></span>Computer</span>
    <span class="urlpill" id="urlpill">{site}</span>
    <button class="iconbtn" type="button" onclick="navAction('back')" title="Back">←</button>
    <button class="iconbtn" type="button" onclick="navAction('reload')" title="Reload">↻</button>
    <button class="donebtn" id="donebtn" type="button" onclick="finishHandoff()">I'm done</button>
  </div>
  <div class="banner">
    <div><strong>Action needed:</strong> {reason}</div>
    <div>{disclosure}</div>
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
      <input id="kbdInput" type="text" placeholder="Tap a field above, then type here (phone keyboard)…"
             autocomplete="off" autocorrect="off" autocapitalize="off" spellcheck="false" />
      <button class="keybtn" type="button" id="maskToggle" onclick="toggleMask()" title="Hide/show typed text">👁</button>
      <button class="keybtn primary" type="button" onclick="sendTyped()">Type</button>
      <button class="keybtn" type="button" onclick="sendSpecialKey('Backspace', 8)">⌫</button>
      <button class="keybtn" type="button" onclick="sendSpecialKey('Tab', 9)">Tab</button>
      <button class="keybtn" type="button" onclick="sendSpecialKey('Enter', 13)">↵</button>
      <button class="keybtn" type="button" onclick="scrollPage(260)">↓</button>
      <button class="keybtn" type="button" onclick="scrollPage(-260)">↑</button>
    </div>
  </div>

  <div class="pane" id="pane-secret">
    <div class="secret-wrap">
      <div class="privacy-pill">
        <strong>Model-blind injection:</strong> values typed below go straight into the active browser page
        and are redacted from all future snapshots. The agent never sees your password, code, or card.
      </div>
      <form class="card" onsubmit="submitSecret(event, 'login')">
        <h2>Sign-in / Password</h2>
        <div class="field"><label>Email or username (optional)</label>
          <input id="sec-id" type="text" autocomplete="username" placeholder="you@example.com" /></div>
        <div class="field"><label>Password</label>
          <input id="sec-pw" type="password" autocomplete="current-password" placeholder="••••••••••••" /></div>
        <label class="checkrow"><input id="sec-save" type="checkbox" /> Save login to encrypted Hermes Vault</label>
        <button class="submitbtn" type="submit">Fill into browser (blind)</button>
        <div class="statusmsg" id="st-login"></div>
      </form>
      <form class="card" onsubmit="submitSecret(event, 'code')">
        <h2>One-time 2FA / Email / SMS code</h2>
        <div class="field"><label>Verification code</label>
          <input id="sec-code" type="password" inputmode="numeric" autocomplete="one-time-code" placeholder="123456" /></div>
        <button class="submitbtn" type="submit">Fill code into browser (blind)</button>
        <div class="statusmsg" id="st-code"></div>
      </form>
      <form class="card" onsubmit="submitSecret(event, 'card')">
        <h2>Payment card (one-time fill)</h2>
        <div class="field"><label>Card number</label>
          <input id="sec-cn" type="password" inputmode="numeric" autocomplete="cc-number" placeholder="•••• •••• •••• ••••" /></div>
        <div class="row">
          <div class="field"><label>Expiry (MM/YY)</label>
            <input id="sec-exp" type="text" inputmode="numeric" autocomplete="cc-exp" placeholder="08/28" /></div>
          <div class="field"><label>CVC</label>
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
