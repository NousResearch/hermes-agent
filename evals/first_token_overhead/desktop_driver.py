"""Native-Electron Hermes Desktop surface for overhead.py (``run --surface desktop``).

Self-contained rig, started and torn down (by PID / process group) inside ``drive_desktop``:

  private Xvnc display -> worktree Vite renderer (dev React) -> native Electron 44 (arm64 dist unzipped
  from ~/.cache/electron) with HOME/HERMES_HOME = the run's probe home, so the app's ``gateway ensure``
  ATTACHES to the gateway ``overhead.py gateway start`` launched (gateway.pid is checked before and after).

The driver talks raw CDP (sync ``websockets``) to the main page target:
  * typing = real mouse click into ``[data-slot=composer-rich-input]`` + ``Input.insertText``;
  * t_enter = ``time.time()`` right before ``Input.dispatchKeyEvent`` keyDown Enter;
  * in-page instrumentation (installed on every document) wraps ``WebSocket.prototype.send``: the frame
    carrying ``"prompt.submit"`` stamps ``desktop.submit``; the first ``"message.delta"`` frame after it
    (``MessageEvent.timeStamp``, i.e. dispatch time, before the app's handler runs) stamps
    ``desktop.recv_delta``; times are ``performance.timeOrigin + performance.now()`` (epoch ms, same host);
  * a ``requestAnimationFrame`` sampler stamps ``screen`` = the first frame in which an '@' is visible
    in the NEW assistant message after the user bubble carrying the tag (reasoning / loading / activity
    rows excluded; the user's own bubble never counts).

Yields ``(i, tag, t_enter, screen)`` like ``overhead.drive_tmux`` and appends ``desktop.submit`` /
``desktop.recv_delta`` lines to the run's witness file.
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

import overhead

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- in-page instrumentation
INSTRUMENT = r"""
(() => {
  if (window.__fto) return 'already';
  const now = () => performance.timeOrigin + performance.now();
  const S = window.__fto = { armed: false, submit: null, delta: null, screen: null, screenPerf: null,
                             tag: null, sampling: false, frames: 0, sockets: 0, submitUrl: null };
  const proto = WebSocket.prototype;
  const origSend = proto.send;
  const onMsg = (ev) => {
    if (!S.armed) return;
    const d = ev.data;
    if (typeof d === 'string' && d.indexOf('"message.delta"') >= 0) {
      S.armed = false;
      S.delta = performance.timeOrigin + ev.timeStamp;   // dispatch time, ahead of the app's own handler
      S.deltaHandled = now();
    }
  };
  proto.send = function (data) {
    if (!this.__ftoListen) {
      this.__ftoListen = true; S.sockets++;
      this.addEventListener('message', onMsg);
    }
    if (typeof data === 'string' && data.indexOf('"prompt.submit"') >= 0 && S.tag && data.indexOf(S.tag) >= 0) {
      const t = now();
      const r = origSend.call(this, data);
      S.submit = t; S.submitUrl = this.url.replace(/\?.*$/, ''); S.armed = true;
      try { S.sid = JSON.parse(data).params.session_id || null; } catch (e) { S.sid = null; }
      return r;
    }
    return origSend.call(this, data);
  };
  const SKIP = '[data-slot="aui_thinking-disclosure"],[data-slot="aui_reasoning-text"],[data-slot="aui_thinking-body"],' +
               '[data-slot="aui_response-loading"],[data-slot="aui_turn-activity"],[data-slot="aui_msg-actions"],' +
               '[data-slot="aui_turn-work-summary"]';
  const visible = (node) => {
    const el = node.parentElement;
    if (!el) return false;
    const r = document.createRange(); r.selectNodeContents(node);
    const rect = r.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return false;
    if (rect.bottom < 0 || rect.top > innerHeight) return false;
    for (let e = el; e; e = e.parentElement) {
      const cs = getComputedStyle(e);
      if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) === 0) return false;
    }
    return true;
  };
  S.replyRoot = (tag) => {
    const users = [...document.querySelectorAll('[data-slot="aui_user-message-root"]')]
      .filter(u => (u.textContent || '').includes(tag));
    if (!users.length) return null;
    const u = users[users.length - 1];
    const roots = [...document.querySelectorAll('[data-slot="aui_assistant-message-root"]')];
    return roots.find(r => u.compareDocumentPosition(r) & Node.DOCUMENT_POSITION_FOLLOWING) || null;
  };
  S.replyText = (tag, needVisible) => {
    const root = S.replyRoot(tag);
    if (!root) return '';
    let out = '';
    const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let n = w.nextNode(); n; n = w.nextNode()) {
      const p = n.parentElement;
      if (!p || p.closest(SKIP)) continue;
      if (!n.nodeValue) continue;
      if (needVisible && n.nodeValue.indexOf('@') >= 0 && !visible(n)) continue;
      out += n.nodeValue;
    }
    return out;
  };
  S.arm = (tag) => {
    S.tag = tag; S.armed = false; S.submit = S.delta = S.screen = S.screenPerf = null; S.frames = 0;
    S.sampling = true;
    const tick = (ts) => {
      if (!S.sampling) return;
      S.frames++;
      if (S.replyText(tag, true).indexOf('@') >= 0) {
        S.screen = now(); S.screenPerf = performance.timeOrigin + ts; S.sampling = false; return;
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
    return true;
  };
  return 'installed';
})()
"""


# ---------------------------------------------------------------- CDP (sync websockets)
class CDP:
    def __init__(self, ws_url):
        from websockets.sync.client import connect
        self.ws = connect(ws_url, max_size=64 * 2**20, open_timeout=20)
        self.n = 0

    def send(self, method, timeout=60, **params):
        self.n += 1
        mid = self.n
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        deadline = time.time() + timeout
        while True:
            msg = json.loads(self.ws.recv(timeout=max(0.1, deadline - time.time())))
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def eval(self, expr, timeout=60):
        r = self.send("Runtime.evaluate", timeout=timeout, expression=expr, returnByValue=True, awaitPromise=True)
        if r.get("exceptionDetails"):
            raise RuntimeError(f"eval failed: {r['exceptionDetails'].get('exception', {}).get('description') or r['exceptionDetails']}")
        return r.get("result", {}).get("value")

    def click(self, x, y):
        for t in ("mouseMoved", "mousePressed", "mouseReleased"):
            kw = {"button": "left", "clickCount": 1} if t != "mouseMoved" else {}
            self.send("Input.dispatchMouseEvent", type=t, x=x, y=y, **kw)

    def close(self):
        try:
            self.ws.close()
        except Exception:  # health: allow BLE001,S110 -- best-effort close of a CDP socket during teardown
            pass


# ---------------------------------------------------------------- rig helpers
def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def free_display(start=150):
    for n in range(start, start + 200):
        if not os.path.exists(f"/tmp/.X{n}-lock") and not os.path.exists(f"/tmp/.X11-unix/X{n}"):
            return n
    raise RuntimeError("no free X display")


def node_bin(tree):
    """The worktree's pinned node (via ./activate in a clean subshell; never exported into ours)."""
    out = subprocess.run(["bash", "-c", "unset PYTHONPATH VIRTUAL_ENV HERMES_PYTHON __HERMES_ACTIVATED; "
                          "source ./activate >/dev/null 2>&1; dirname \"$(command -v node)\""],
                         cwd=tree, capture_output=True, text=True, timeout=120, check=False).stdout.strip().splitlines()
    if not out or not os.path.exists(os.path.join(out[-1], "node")):
        raise RuntimeError("could not resolve the worktree's pinned node via ./activate")
    return out[-1]


def electron_dist(tree, scratch):
    """Unzip the pinned electron-v<ver>-linux-<arch> zip from ~/.cache/electron into scratch (once)."""
    ver = json.load(open(Path(tree) / "apps/desktop/node_modules/electron/package.json", encoding="utf-8"))["version"]
    arch = {"aarch64": "arm64", "x86_64": "x64"}.get(os.uname().machine, os.uname().machine)
    dist = Path(scratch) / f"electron-v{ver}-linux-{arch}"
    if (dist / "electron").exists():
        return dist
    zips = glob.glob(os.path.expanduser(f"~/.cache/electron/*/electron-v{ver}-linux-{arch}.zip"))
    if not zips:
        raise RuntimeError(f"no cached electron-v{ver}-linux-{arch}.zip under ~/.cache/electron")
    tmp = dist.with_name(dist.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(tmp)
    for f in ("electron", "chrome_crashpad_handler", "chrome-sandbox"):
        if (tmp / f).exists():
            os.chmod(tmp / f, 0o755)
    tmp.rename(dist)
    return dist


def owned_tree_root(a, p):
    """Trees the harness may write into (copy pty.node, run tsc/bundle): only those under ``<run>/trees``,
    unless ``--owned-root`` names another root explicitly."""
    return Path(getattr(a, "owned_root", None) or p["run"] / "trees").resolve()


def require_owned(tree, owned_root, what):
    tree = Path(tree).resolve()
    if not tree.is_relative_to(owned_root):
        raise RuntimeError(f"refusing to {what} in {tree}: not under the harness-owned {owned_root}. Prepare "
                           "that tree yourself, put a copy under <run>/trees, or pass --owned-root explicitly")


def ensure_pty(tree, owned_root, pty_node=None):
    """node-pty before 1.2 ships no Linux prebuild. If ``tree`` has no pty.node, copy the one at ``pty_node``
    (``--pty-node``: same node-pty version, this host's arch), only into a tree under ``owned_root``."""
    tree = Path(tree).resolve()
    for m in glob.glob(str(tree / "node_modules/.pnpm/node-pty@*/node_modules/node-pty")):
        dst = Path(m) / "build/Release/pty.node"
        if dst.exists() or glob.glob(f"{m}/prebuilds/linux-*/pty.node"):
            continue
        require_owned(tree, owned_root, "copy pty.node")
        if not pty_node or not Path(pty_node).is_file():
            raise RuntimeError(f"{dst} is missing: pass --pty-node <pty.node built for {Path(m).parts[-3]}>")
        head = open(pty_node, "rb").read(20)
        if os.uname().machine == "aarch64" and b"\xb7\x00" not in head:  # ELF e_machine 0xb7 = aarch64
            raise RuntimeError(f"{pty_node} is not an aarch64 build")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pty_node, dst)


def build_main(tree, nodedir, log, owned_root):
    require_owned(tree, owned_root, "run tsc/bundle")
    desk = Path(tree) / "apps/desktop"
    env = {**os.environ, "PATH": f"{nodedir}:/usr/bin:/bin"}
    for k in ("PYTHONPATH", "VIRTUAL_ENV", "HERMES_PYTHON", "__HERMES_ACTIVATED"):
        env.pop(k, None)
    for cmd in (["./node_modules/.bin/tsc", "--build", "tsconfig.electron.json"],
                [f"{nodedir}/node", "scripts/bundle-electron-main.mjs", "--dev"]):
        subprocess.run(cmd, cwd=desk, env=env, stdout=log, stderr=log, check=True, timeout=600)


def wait_until(pred, timeout, step=0.25, what="condition"):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            v = pred()
        except Exception:  # health: allow BLE001,S110 -- polling a page that may be mid-reload: retry until the deadline
            v = None
        if v:
            return v
        time.sleep(step)
    raise TimeoutError(f"timed out waiting for {what}")


def http_json(url):
    with urllib.request.urlopen(url, timeout=3) as r:
        return json.load(r)


def descendants(pid):
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        for f in glob.glob(f"/proc/{p}/task/*/children"):
            try:
                kids = [int(x) for x in open(f, encoding="utf-8").read().split()]
            except OSError:
                continue
            out += kids
            todo += kids
    return out


def proc_env(pid):
    try:
        raw = open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
    except OSError:
        return {}
    return dict(x.decode(errors="replace").split("=", 1) for x in raw if b"=" in x)


def proc_cmd(pid):
    try:
        return open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        return ""


class Rig:
    """Xvnc + Vite + Electron, each its own process group; stopped by PID/pgid only."""

    def __init__(self, a, p):
        self.a, self.p = a, p
        self.tree = str(Path(a.tree).resolve())
        self.scratch = Path(getattr(a, "desktop_scratch", None) or p["run"] / "desktop")
        self.scratch.mkdir(parents=True, exist_ok=True)
        overhead.record_outside_dir(p, self.scratch)  # --desktop-scratch may live outside the run
        self.procs = {}
        self.info = {}
        (self.scratch / "rig.pids").write_text("")

    def spawn(self, name, cmd, env, cwd):
        log = open(self.scratch / f"{name}.log", "ab")
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                start_new_session=True)
        self.procs[name] = proc
        (self.scratch / "rig.pids").open("a").write(f"{name} {proc.pid}\n")
        return proc

    def start(self):
        a, p = self.a, self.p
        disp = getattr(a, "display", 0) or free_display()
        vite = getattr(a, "vite_port", 0) or free_port()
        cdp = a.cdp_port or free_port()
        self.info.update(display=disp, vite_port=vite, cdp_port=cdp, scratch=str(self.scratch))
        nodedir = node_bin(self.tree)
        owned = owned_tree_root(a, p)
        ensure_pty(self.tree, owned, getattr(a, "pty_node", None))
        cache = Path(getattr(a, "electron_cache", None) or p["run"].parent / "electron")
        overhead.record_outside_dir(p, cache)  # forget scans it
        dist = electron_dist(self.tree, cache)
        desk = Path(self.tree) / "apps/desktop"
        if getattr(a, "desktop_build", False) or not (desk / "dist/electron-main.mjs").exists():
            build_main(self.tree, nodedir, open(self.scratch / "build.log", "ab"), owned)
        base = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": str(p["home"])}
        # Short private dir (0700) directly under the scratch root: sockets must fit sockaddr_un (108 bytes).
        # Chromium's SingletonSocket and the VNC socket live here; removed at teardown.
        self.short_tmp = overhead.source_home() / "cache" / "scratch" / f"fto-{os.getpid()}"
        self.short_tmp.mkdir(mode=0o700, exist_ok=True)
        os.chmod(self.short_tmp, 0o700)
        overhead.record_outside_dir(p, self.short_tmp)
        # 1. private X display: no RFB TCP port at all (-rfbport -1); RFB only on a 0600 unix socket
        self.spawn("xvnc", ["/usr/bin/Xvnc", f":{disp}", "-geometry", "1400x1000", "-depth", "24",
                            "-SecurityTypes", "None", "-rfbport", "-1",
                            "-rfbunixpath", str(self.short_tmp / "vnc.sock"), "-rfbunixmode", "0600",
                            "-nolisten", "tcp"], base, str(self.scratch))
        wait_until(lambda: os.path.exists(f"/tmp/.X11-unix/X{disp}"), 20, what=f"Xvnc :{disp}")
        # 2. the worktree's renderer (dev React)
        venv = {**base, "PATH": f"{nodedir}:/usr/bin:/bin", "CHOKIDAR_USEPOLLING": "1"}
        self.spawn("vite", ["./node_modules/.bin/vite", "--host", "127.0.0.1", "--port", str(vite), "--strictPort",
                            "--clearScreen", "false"], venv, str(desk))
        # the first request after a cold start waits for Vite's dependency optimizer (can take minutes)
        wait_until(lambda: b"/@vite/client" in urllib.request.urlopen(f"http://127.0.0.1:{vite}/", timeout=30).read(),
                   300, step=1, what=f"vite on :{vite} (see vite.log)")
        # 3. python shim: whatever Desktop spawns with HERMES_DESKTOP_PYTHON (gateway ensure, and a backend if
        #    it ever started one) gets the witness env, because Desktop scrubs PYTHONPATH for its children.
        shim = self.scratch / "pyw"
        shim.write_text("#!/bin/sh\n"
                        f"export PYTHONPATH='{self.tree}:{overhead.WITNESS}'\n"
                        f"export FTO_WITNESS='{p['witness']}' FTO_BODIES='{p['bodies']}'\n"
                        f"export HERMES_GATEWAY_LOCK_DIR='{p['locks']}' HERMES_RUNTIME_DIR='{p['tools']}'\n"
                        f"exec '{a.python}' \"$@\"\n")
        shim.chmod(0o755)
        ud = self.scratch / "ud"
        ud.mkdir(exist_ok=True)
        env = overhead.hermes_env(p, self.tree)
        env.pop("PYTHONPATH")
        env.update({"DISPLAY": f":{disp}", "XDG_SESSION_TYPE": "x11", "ELECTRON_OVERRIDE_DIST_PATH": str(dist),
                    "HERMES_DESKTOP_USER_DATA_DIR": str(ud), "HERMES_DESKTOP_IGNORE_EXISTING": "1",
                    "HERMES_DESKTOP_APP_NAME": f"HermesFTO{os.getpid()}",
                    "HERMES_DESKTOP_HERMES_ROOT": self.tree, "HERMES_DESKTOP_PYTHON": str(shim),
                    "HERMES_DESKTOP_DEV_SERVER": f"http://127.0.0.1:{vite}", "HERMES_DESKTOP_CDP_PORT": str(cdp),
                    "XDG_RUNTIME_DIR": str(self.scratch / "xdg-run")})
        (self.scratch / "xdg-run").mkdir(mode=0o700, exist_ok=True)
        # Chromium's SingletonSocket lives in TMPDIR and must fit sockaddr_un (108 bytes): the run's tmp is too
        # deep, so Electron gets a short dir directly under the scratch root (removed at teardown).
        env.update({"TMPDIR": str(self.short_tmp), "HERMES_DESKTOP_TMPDIR": str(p["tmp"])})
        gw_before = self.gateway_pid()
        self.spawn("electron", [str(dist / "electron"), str(desk), "--no-sandbox", "--ozone-platform=x11",
                                f"--user-data-dir={ud}", "--disable-renderer-backgrounding",
                                "--disable-background-timer-throttling", "--disable-backgrounding-occluded-windows"],
                   env, str(desk))
        target = wait_until(lambda: next((t for t in http_json(f"http://127.0.0.1:{cdp}/json/list")
                                          if t.get("type") == "page" and f":{vite}" in t.get("url", "")), None),
                            120, step=0.5, what="Electron page target on CDP")
        self.info.update(gateway_pid_before=gw_before, target_url=target["url"])
        return target

    def gateway_pid(self):
        try:
            return json.loads((self.p["hh"] / "gateway.pid").read_text())["pid"]
        except (OSError, ValueError, KeyError):
            return None

    def backend_proof(self):
        """Which gateway did the Desktop attach to? (pid files + desktop.log + spawned children)."""
        ours = overhead.read_pids(self.p["pid"])[0][0]
        proof = {"overhead_gateway_pid": ours, "home_gateway_pid_file": self.gateway_pid(),
                 "gateway_pid_before_launch": self.info.get("gateway_pid_before")}
        logs = [str(self.p["hh"] / "logs" / "desktop.log")]
        lines = []
        for f in logs:
            for ln in open(f, encoding="utf-8", errors="replace"):
                if re.search(r"gateway|backend|attach|ensure|api_origin|ws://", ln, re.IGNORECASE):
                    lines.append(ln.strip()[:240])
        proof["desktop_log_files"] = logs
        proof["desktop_log_gateway_lines"] = lines[-12:]
        e = self.procs.get("electron")
        kids = descendants(e.pid) if e else []
        # process identity via the canonical token matchers on the FULL command line (AGENTS.md HX003)
        overhead.tree_on_path()
        from gateway.status import looks_like_gateway_runtime_command_line
        from hermes_cli.update_cmd_windows import _hermes_holder_subcommand
        hermes_kids = [(k, proc_cmd(k)) for k in kids]
        hermes_kids = [(k, c, _hermes_holder_subcommand(c)) for k, c in hermes_kids if _hermes_holder_subcommand(c)]
        backends = [(k, c) for k, c, sub in hermes_kids
                    if looks_like_gateway_runtime_command_line(c) or sub == "serve"]
        proof["electron_hermes_descendants"] = [(k, sub, c[:160]) for k, c, sub in hermes_kids]
        # socket-level proof: Electron-tree TCP connections whose peer is a port OUR gateway pid listens on
        gw_tree = {ours, *descendants(ours)}
        el_tree = {e.pid, *kids} if e else set()
        listen, conns = set(), []
        for ln in subprocess.run(["ss", "-ltnpH"], capture_output=True, text=True, check=False, timeout=30).stdout.splitlines():
            if any(f"pid={x}," in ln for x in gw_tree):
                listen.add(ln.split()[3].rsplit(":", 1)[1])
        for ln in subprocess.run(["ss", "-tnpH", "state", "established"], capture_output=True, text=True, check=False, timeout=30).stdout.splitlines():
            f_ = ln.split()
            if len(f_) >= 4 and f_[3].rsplit(":", 1)[-1] in listen and any(f"pid={x}," in ln for x in el_tree):
                pids = re.findall(r"pid=(\d+)", ln)
                conns.append(f"{f_[2]} -> {f_[3]} pids={','.join(pids)}")
        proof["gateway_listen_ports"] = sorted(listen)
        proof["electron_conns_to_our_gateway"] = conns
        proof["attached_to_ours"] = proof["home_gateway_pid_file"] == ours and bool(conns) and not backends
        return proof

    def stop(self):
        for name in ("electron", "vite", "xvnc"):
            proc = self.procs.get(name)
            if not proc or proc.poll() is not None:
                continue
            kids = descendants(proc.pid)
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass
            try:
                proc.wait(8)
            except subprocess.TimeoutExpired:
                overhead.with_suppress(lambda: os.killpg(proc.pid, signal.SIGKILL))
            for k in kids:  # anything that left our process group (e.g. reparented helpers)
                if overhead.alive(k) and f"{self.scratch}" in " ".join(proc_env(k).values()):
                    overhead.with_suppress(lambda: os.kill(k, signal.SIGKILL))
        if getattr(self, "short_tmp", None):
            shutil.rmtree(self.short_tmp, ignore_errors=True)


# ---------------------------------------------------------------- page driving
FIRST_RUN_BUTTONS = ["i'll choose a provider later", "make it yours", "let's get to work", "no thanks",
                     "not now", "skip", "dismiss"]


def page_setup(c):
    c.send("Page.enable")
    c.send("Runtime.enable")
    c.send("Emulation.setFocusEmulationEnabled", enabled=True)
    c.send("Page.bringToFront")
    try:
        c.send("Page.setWebLifecycleState", state="active")
    except RuntimeError:
        pass
    c.send("Page.addScriptToEvaluateOnNewDocument", source=INSTRUMENT)
    c.eval(INSTRUMENT)


def click_selector_center(c, js_find):
    r = c.eval(f"""(() => {{ const el = ({js_find}); if (!el) return null; el.scrollIntoView({{block:'center'}});
        const b = el.getBoundingClientRect(); return [b.left + b.width/2, b.top + b.height/2, b.width, b.height]; }})()""")
    if not r or r[2] <= 0:
        return False
    c.click(r[0], r[1])
    return True


def dismiss_first_run(c, timeout=150):
    """Clear onboarding / consent overlays through their real buttons until the composer is hit-testable."""
    deadline = time.time() + timeout
    clicked, clear_since = [], None
    while time.time() < deadline:
        state = c.eval("""(() => {
            const comp = document.querySelector('[data-slot="composer-rich-input"]');
            let hit = false;
            if (comp) { const b = comp.getBoundingClientRect();
              const el = document.elementFromPoint(b.left + b.width/2, b.top + b.height/2);
              hit = !!el && (comp.contains(el) || el.contains(comp)); }
            const btns = [...document.querySelectorAll('button,[role=button]')].filter(b => {
              const r = b.getBoundingClientRect(); return r.width > 0 && r.height > 0; })
              .map(b => (b.innerText || b.getAttribute('aria-label') || '').trim().toLowerCase().replace(/[\u2018\u2019]/g, "'"))
              .filter(Boolean);
            return {comp: !!comp, hit, btns: btns.slice(0, 80), title: document.title};
        })()""") or {}
        target = next((lbl for want in FIRST_RUN_BUTTONS for lbl in state.get("btns", []) if lbl.startswith(want)), None)
        if target:
            ok = click_selector_center(c, f"""[...document.querySelectorAll('button,[role=button]')].find(b =>
                (b.innerText || b.getAttribute('aria-label') || '').trim().toLowerCase().replace(/[\u2018\u2019]/g, "'")
                === {json.dumps(target)}
                && b.getBoundingClientRect().width > 0)""")
            clicked.append(target if ok else f"(miss) {target}")
            clear_since = None
            time.sleep(1.0)
            continue
        if state.get("comp") and state.get("hit"):
            clear_since = clear_since or time.time()
            if time.time() - clear_since > 3:  # a late splash can still cover the composer
                return clicked
        else:
            clear_since = None
        time.sleep(0.5)
    raise TimeoutError(f"composer never became usable; clicked={clicked}; last buttons={state.get('btns')}")


def type_prompt(c, text, tag):
    for _ in range(3):
        if not click_selector_center(c, "document.querySelector('[data-slot=\"composer-rich-input\"]')"):
            time.sleep(0.5)
            continue
        c.eval("""(() => { const el = document.querySelector('[data-slot="composer-rich-input"]');
            const s = getSelection(); s.removeAllRanges(); const r = document.createRange();
            r.selectNodeContents(el); r.collapse(false); s.addRange(r); })()""")
        c.send("Input.insertText", text=text)
        try:
            wait_until(lambda: tag in (c.eval("""(() => { const el = document.querySelector('[data-slot="composer-rich-input"]');
                return el && (el.contains(document.activeElement) || el === document.activeElement) ? el.textContent : '' })()""")
                                       or ""), 5, step=0.05, what="prompt in composer")
            return True
        except TimeoutError:
            c.eval("""(() => { const el = document.querySelector('[data-slot="composer-rich-input"]');
                if (el) { el.focus(); document.execCommand('selectAll'); document.execCommand('delete'); } })()""")
    raise RuntimeError("could not type the prompt into the composer")


def press_enter(c):
    c.send("Input.dispatchKeyEvent", type="keyDown", key="Enter", code="Enter", windowsVirtualKeyCode=13,
           nativeVirtualKeyCode=13, text="\r", unmodifiedText="\r")
    c.send("Input.dispatchKeyEvent", type="keyUp", key="Enter", code="Enter", windowsVirtualKeyCode=13,
           nativeVirtualKeyCode=13)


def new_chat(c):
    """Fresh chat for the first turn when the shell opened on something other than an empty composer."""
    n = c.eval("document.querySelectorAll('[data-slot=\"aui_user-message-root\"]').length") or 0
    if n == 0:
        return False
    for _ in range(2):
        c.send("Input.dispatchKeyEvent", type="rawKeyDown", key="n", code="KeyN", modifiers=2, windowsVirtualKeyCode=78)
        c.send("Input.dispatchKeyEvent", type="keyUp", key="n", code="KeyN", modifiers=2, windowsVirtualKeyCode=78)
        time.sleep(1.5)
        if (c.eval("document.querySelectorAll('[data-slot=\"aui_user-message-root\"]').length") or 0) == 0:
            return True
    return False


def emit(p, ev, t, **fields):
    with open(p["witness"], "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ev": ev, "t": t, "pid": os.getpid(), "src": "desktop-renderer", **fields}) + "\n")


def settle(c, tag, timeout=90):
    """Reply complete: >=12 '@' in the new assistant row and the row unchanged for 1.5 s with no busy marker."""
    last, quiet, deadline = None, time.time(), time.time() + timeout
    while time.time() < deadline:
        s = c.eval(f"""(() => {{ const t = window.__fto.replyText({json.dumps(tag)}, false);
            const busy = !!document.querySelector('[data-slot="aui_response-loading"],[data-status="running"]');
            return {{t, busy}}; }})()""") or {}
        txt = s.get("t", "")
        if txt != last:
            last, quiet = txt, time.time()
        elif txt.count("@") >= 12 and not s.get("busy") and time.time() - quiet > 1.5:
            return txt
        elif txt and not s.get("busy") and time.time() - quiet > 6:
            return txt  # a short / odd reply: still settled
        time.sleep(0.1)
    return last


def _sigterm(*_):
    raise SystemExit(143)  # so `timeout`/kill still runs the finally that tears the rig down


def drive_desktop(a, p):
    rig = Rig(a, p)
    c = None
    prev = signal.signal(signal.SIGTERM, _sigterm)
    try:
        target = rig.start()
        c = CDP(target["webSocketDebuggerUrl"])
        page_setup(c)
        time.sleep(max(0.0, a.boot - 10))
        clicked = dismiss_first_run(c)
        rig.info["first_run_clicked"] = clicked
        rig.info["new_chat"] = new_chat(c)
        rig.info["backend_proof_boot"] = rig.backend_proof()
        print(json.dumps({"desktop_rig": rig.info}), flush=True)
        for i in range(a.n + a.warmup):
            tag = f"R{int(time.time() * 1000) % 10**9}"
            if not c.eval("!!window.__fto"):
                c.eval(INSTRUMENT)
            dismiss_first_run(c, timeout=30)
            type_prompt(c, overhead.prompt_for(tag), tag)
            c.eval(f"window.__fto.arm({json.dumps(tag)})")
            time.sleep(0.3)
            t_enter = time.time()
            press_enter(c)
            st = {}
            deadline = t_enter + 120
            while time.time() < deadline:
                st = c.eval("(() => { const S = window.__fto; return {submit: S.submit, delta: S.delta, screen: S.screen,"
                            " screenPerf: S.screenPerf, frames: S.frames, deltaHandled: S.deltaHandled,"
                            " url: S.submitUrl, sid: S.sid}; })()") or {}
                if st.get("screen"):
                    break
                if time.time() - t_enter > 3 and not st.get("submit") and \
                        tag in (c.eval("document.querySelector('[data-slot=\"composer-rich-input\"]')?.textContent || ''") or ""):
                    # Enter was eaten (consent strip, focus): clear the overlay and press again once
                    dismiss_first_run(c, timeout=20)
                    click_selector_center(c, "document.querySelector('[data-slot=\"composer-rich-input\"]')")
                    t_enter = time.time()
                    press_enter(c)
                time.sleep(0.02)
            screen = st["screen"] / 1000 if st.get("screen") else None
            if st.get("submit"):
                emit(p, "desktop.submit", st["submit"] / 1000, tag=tag, ws=st.get("url"), session=st.get("sid"))
            if st.get("delta"):
                emit(p, "desktop.recv_delta", st["delta"] / 1000, tag=tag,
                     handled=st["deltaHandled"] / 1000 if st.get("deltaHandled") else None)
            if screen:
                emit(p, "desktop.screen", screen, tag=tag, frame_start=st["screenPerf"] / 1000, frames=st.get("frames"))
            reply = settle(c, tag)
            emit(p, "desktop.settled", time.time(), tag=tag, reply_ats=(reply or "").count("@"))
            yield i, tag, t_enter, screen
            time.sleep(a.gap)
        proof = rig.backend_proof()
        (p["runs"] / "desktop-backend-proof.json").write_text(json.dumps({**rig.info, "backend_proof_end": proof},
                                                                         indent=1))
        print(json.dumps({"desktop_backend": {k: proof[k] for k in ("overhead_gateway_pid", "home_gateway_pid_file",
                                                                     "gateway_listen_ports", "electron_conns_to_our_gateway",
                                                                     "attached_to_ours", "electron_hermes_descendants")}}),
              flush=True)
    finally:
        if c is not None:
            try:
                shot = c.send("Page.captureScreenshot", timeout=10, format="png")
                import base64
                (p["runs"] / "desktop-last.png").write_bytes(base64.b64decode(shot["data"]))
            except Exception:  # health: allow BLE001,S110 -- teardown must reach every rig process even if one step fails
                pass
            c.close()
        rig.stop()
        signal.signal(signal.SIGTERM, prev)
