#!/usr/bin/env python3
"""First-token overhead harness: Hermes (classic CLI, --tui, Desktop) vs a direct call with the same bytes.

overhead = (Enter -> first reply characters drawn) - (direct POST of the byte-identical request body Hermes
sent, on a warm keep-alive connection -> first output byte). Every Hermes turn is followed by direct
replays of the body it actually put on the wire (captured by witness/sitecustomize.py inside the gateway),
so provider drift cancels. Each Hermes turn is also split into stages on one wall clock:

  enter -> client_submit -> received -> <every Turn timing hop> -> http_send -> resp_headers
  -> first_output (provider) -> first_delta (gateway) -> client_recv -> client_cb -> screen

Subcommands (see README.md):
  home      make a probe home under --run (real config.yaml, model block -> Nous, key read read-only)
  gateway   start|stop|status the run's OWN gateway (pid file; nothing else is ever signalled)
  load      start|stop N background sessions looping `hermes -z` against that gateway
  run       drive --surface cli|tui|desktop for --n turns, replaying each captured body --replays times
  report    per-stage median/p90 table + ranking + overhead + TLS reuse, from runs/*.jsonl
  forget    delete the probe home's key copy (.env) and scan the run dir for the key bytes
"""
from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import importlib.util
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
import itertools

HERE = Path(__file__).resolve().parent
WITNESS = HERE / "witness"
DEFAULT_PY = os.environ.get("FTO_PYTHON") or sys.executable
NOUS = "https://inference-api.nousresearch.com/v1"
MODEL = "anthropic/claude-opus-5.5"
LOAD_MODEL = "google/gemini-3.8-flash"
CLI_STAGES = ["enter", "client_submit", "received", "admitted", "claimed", "inbound", "resolved", "session_loaded",
              "prepared", "worker_start", "agent_ready", "prompt_start", "prompt_built", "http_send",
              "send_headers", "resp_headers", "first_output", "first_delta", "client_recv", "client_cb", "screen", "screen_body"]
TURN_HOPS = CLI_STAGES[2:14] + ["headers", "first_chunk", "first_delta"]


# ---------------------------------------------------------------- probe home / env
def auth_key():
    """The Nous Portal agent key, read read-only from the real auth store (never refreshed, never copied)."""
    a = json.load(open(os.path.expanduser("~/.hermes/auth.json"), encoding="utf-8"))["providers"]["nous"]
    return a["agent_key"], a.get("agent_key_expires_at", "")


def run_paths(run):
    run = Path(run).resolve()
    home = run / "home"
    return {"run": run, "home": home, "hh": home / ".hermes", "work": run / "work", "locks": run / "locks",
            "tmp": run / "tmp", "witness": run / "witness.jsonl", "bodies": run / "bodies", "runs": run / "runs",
            "pid": run / "gateway.pid", "loadpid": run / "load.pids", "tools": run / "tools"}


# Top-level config.yaml sections copied into the probe home: only what shapes the request bytes and the
# clients' rendering. Everything else (credentials, providers, platforms, MCP, webapp, ...) never leaves.
CONFIG_ALLOW = ("toolsets", "agent", "display", "streaming", "skills", "memory", "compression", "prompt_caching",
                "context", "tool_output", "platform_toolsets")
KEY_MIN_LIFETIME_S = 30 * 60


def allowlisted_config(text, allow=CONFIG_ALLOW):
    """The ``allow`` top-level blocks of a config.yaml text, verbatim and in order (nothing else is read)."""
    out, keep = [], False
    for ln in text.splitlines():
        m = re.match(r"^([A-Za-z_][\w-]*):", ln)
        if m:
            keep = m.group(1) in allow
        elif ln and not ln.startswith((" ", "\t", "-")):
            keep = False  # top-level comment or anything else that is not inside a kept block
        if keep:
            out.append(ln)
    return "\n".join(out) + "\n"


def write_private(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, text.encode())
    finally:
        os.close(fd)
    os.chmod(path, 0o600)


def cmd_home(a):
    p = run_paths(a.run)
    if p["hh"].exists():
        sys.exit(f"{p['hh']} exists")
    p["run"].mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(p["run"], 0o700)
    for k in ("hh", "work", "locks", "tmp", "bodies", "runs", "tools"):
        p[k].mkdir(mode=0o700, parents=True)
    (p["home"] / ".config").mkdir(mode=0o700)
    text = allowlisted_config(open(os.path.expanduser("~/.hermes/config.yaml"), encoding="utf-8").read())
    if a.reasoning != "keep":  # one knob, both legs: the replay sends whatever Hermes sent
        if re.search(r"(?m)^agent:\n(?:[ ].*\n|\n)*?  reasoning_effort: ", text):
            text = re.sub(r"(?m)^(agent:\n(?:[ ].*\n|\n)*?)  reasoning_effort: .*\n",
                          rf"\1  reasoning_effort: {a.reasoning}\n", text, count=1)
        elif re.search(r"(?m)^agent:", text):
            text = re.sub(r"(?m)^agent:\n", f"agent:\n  reasoning_effort: {a.reasoning}\n", text, count=1)
        else:
            text += f"agent:\n  reasoning_effort: {a.reasoning}\n"
    head = (f"model:\n  provider: custom\n  base_url: {NOUS}\n  api_key: \"${{NOUS_PROBE_KEY}}\"\n"
            f"  default: {MODEL}\n")
    write_private(p["hh"] / "config.yaml", head + text)
    write_key(p)
    print(p["hh"])


def key_fingerprint(key):
    return hashlib.sha256(key.encode()).hexdigest()


def write_key(p):
    """Copy the current agent key into the probe home's .env (0600), refusing a key that expires within
    30 min (the live gateway refreshes it; a run must not outlive its copy). Only a sha256 fingerprint of
    each copied key is kept, for ``forget`` to find leftovers later."""
    key, exp = auth_key()
    try:
        left = (datetime.datetime.fromisoformat(exp) - datetime.datetime.now(datetime.UTC)).total_seconds()
    except (TypeError, ValueError):
        sys.exit(f"agent_key_expires_at unreadable ({exp!r}); refusing to copy the key")
    if left < KEY_MIN_LIFETIME_S:
        sys.exit(f"agent key expires in {left / 60:.0f} min (< 30): wait for the live gateway to refresh it")
    write_private(p["hh"] / ".env", f"NOUS_PROBE_KEY={key}\n")
    (p["run"] / "key_expires_at").write_text(exp, encoding="utf-8")
    with open(p["run"] / "key_fingerprints", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"sha256": key_fingerprint(key), "len": len(key)}) + "\n")
    os.chmod(p["run"] / "key_fingerprints", 0o600)


def hermes_env(p, tree, extra=None):
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "TERM": "xterm-256color", "LANG": "C.UTF-8",
           "HOME": str(p["home"]), "HERMES_HOME": str(p["hh"]), "XDG_CONFIG_HOME": str(p["home"] / ".config"),
           "HERMES_GATEWAY_LOCK_DIR": str(p["locks"]), "TMPDIR": str(p["tmp"]),
           "HERMES_RUNTIME_DIR": str(p["tools"]),  # the run's own tool store, never the real ~/.hermes/tools
           "PYTHONPATH": f"{tree}:{WITNESS}", "FTO_WITNESS": str(p["witness"]), "FTO_BODIES": str(p["bodies"])}
    env.update(extra or {})
    return env


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


# ---------------------------------------------------------------- gateway / load
def cmd_gateway(a):
    p = run_paths(a.run)
    if a.action == "stop":
        return stop_pidfile(p["pid"])
    if a.action == "status":
        pid = int(p["pid"].read_text()) if p["pid"].exists() else 0
        print(json.dumps({"pid": pid, "alive": bool(pid and alive(pid))}))
        return
    stop_pidfile(p["pid"])
    write_key(p)
    log = open(p["run"] / "gateway.out", "ab")
    proc = subprocess.Popen([a.python, "-m", "hermes_cli.main", "gateway", "run", "--force"], cwd=p["work"],
                            env=hermes_env(p, a.tree), stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                            start_new_session=True)
    p["pid"].write_text(str(proc.pid))
    deadline = time.time() + 120
    agent_log = p["hh"] / "logs" / "gateway.log"
    while time.time() < deadline:
        if proc.poll() is not None:
            sys.exit(f"gateway exited rc={proc.returncode}; see {p['run'] / 'gateway.out'}")
        if agent_log.exists() and re.search(r"ready|listening|Gateway running", agent_log.read_text(errors="replace"), re.IGNORECASE):
            break
        time.sleep(1)
    time.sleep(3)
    print(json.dumps({"pid": proc.pid, "tree": a.tree}))


def stop_pidfile(path):
    if not path.exists():
        return
    for tok in path.read_text().split():
        pid = int(tok)
        if alive(pid):
            try:
                os.killpg(pid, signal.SIGTERM)  # our own session leader (start_new_session) and its children
            except OSError:
                os.kill(pid, signal.SIGTERM)
    time.sleep(2)
    for tok in path.read_text().split():
        if alive(int(tok)):
            with_suppress(lambda: os.killpg(int(tok), signal.SIGKILL))
    path.unlink()


def with_suppress(fn):
    try:
        fn()
    except OSError:
        pass


LOAD_PROMPT = "Write about 300 words on the history of maritime navigation. Plain prose, no tools."


def cmd_load(a):
    p = run_paths(a.run)
    if a.action == "stop":
        return stop_pidfile(p["loadpid"])
    pids = []
    loop = (f"while true; do {a.python} -m hermes_cli.main -z {json.dumps(LOAD_PROMPT)} -m {a.load_model} --reasoning low "
            f">/dev/null 2>&1; done")
    env = hermes_env(p, a.tree, {"FTO_WITNESS": "", "FTO_BODIES": ""})
    for _ in range(a.sessions):
        proc = subprocess.Popen(["bash", "-c", loop], cwd=p["work"], env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        pids.append(proc.pid)
    p["loadpid"].write_text(" ".join(map(str, pids)))
    time.sleep(a.settle)
    print(json.dumps({"load_pids": pids}))


# ---------------------------------------------------------------- witness reading / replay
def witness_since(p, t):
    out = []
    if p["witness"].exists():
        for ln in open(p["witness"], encoding="utf-8", errors="replace"):
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            if e.get("t", 0) >= t:
                out.append(e)
    return out


def trace_time(trace, name):
    for n, t in trace or []:
        if n == name:
            return t
    return None


def connection_state(trace):
    names = {n for n, _ in trace or []}
    return "fresh" if any(n.startswith("connection.start_tls") or n.startswith("connection.connect_tcp")
                          for n in names) else "reused"


def witness_module():
    """witness/sitecustomize.py loaded under its own name (never as this process's ``sitecustomize``)."""
    mod = sys.modules.get("fto_witness")
    if mod is None:
        spec = importlib.util.spec_from_file_location("fto_witness", WITNESS / "sitecustomize.py")
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {WITNESS / 'sitecustomize.py'}")
        mod = importlib.util.module_from_spec(spec)
        held = os.environ.pop("FTO_WITNESS", None)  # inert here: the harness itself must never be witnessed
        try:
            spec.loader.exec_module(mod)
        finally:
            if held is not None:
                os.environ["FTO_WITNESS"] = held
        sys.modules["fto_witness"] = mod
    return mod


class Replayer:
    """Direct replays over ONE warm keep-alive httpx client (HTTP/1.1: the venv has no h2), same headers."""

    def __init__(self):
        import httpx
        self.httpx = httpx
        self.client = httpx.Client(timeout=120, http2=False)

    def warm(self):
        key, _ = auth_key()
        self.client.get(f"{NOUS}/models", headers={"Authorization": f"Bearer {key}"})

    def replay(self, rid, bodies):
        meta = json.load(open(bodies / f"{rid}.json", encoding="utf-8"))
        body = (bodies / f"{rid}.body").read_bytes()
        key, _ = auth_key()
        headers = {k: v for k, v in meta["headers"].items() if k.lower() not in ("content-length", "host")}
        for k in list(headers):
            if headers[k] == "<redacted>":
                headers[k] = f"Bearer {key}" if k.lower() == "authorization" else key
        self.warm()
        trace = []
        req = self.client.build_request(meta["method"], meta["url"], content=body, headers=headers,
                                        extensions={"trace": lambda n, i: trace.append((n, time.time()))})
        t0 = time.time()
        resp = self.client.send(req, stream=True)
        t_resp = time.time()
        _has_output = witness_module()._has_output  # same output detector as the Hermes side
        first = out = None
        n = 0
        for chunk in resp.iter_raw():
            now = time.time()
            n += len(chunk)
            first = first or now
            if out is None and _has_output(chunk):
                out = now
        resp.close()
        sent = trace_time(trace, "http11.send_request_headers.started") or t0
        return {"status": resp.status_code, "conn": connection_state(trace), "bytes": len(body),
                "send_headers": sent, "resp_headers_ms": ms(t_resp - sent),
                "first_chunk_ms": ms(first - sent) if first else None,
                "first_output_ms": ms(out - sent) if out else None, "resp_bytes": n}


def ms(x):
    return round(x * 1000, 1)


# ---------------------------------------------------------------- surfaces
def prompt_for(tag):
    # The reply is a run of at-signs: a glyph the prompt, the echo and the chrome never contain, so the
    # first one on screen is the first reply character. The tag (in the body) pairs the turn with its capture.
    return f"Reply with exactly twelve at-sign characters and nothing else. Reference {tag}."


class Tmux:
    def __init__(self, name, cmd, env):
        self.name = name
        self.tmux = ["tmux", "-L", name]  # a private server: another session's `tmux kill-server` can't reach it
        subprocess.run([*self.tmux, "kill-session", "-t", name], capture_output=True, check=False, timeout=30)
        envargs = [x for k, v in env.items() for x in ("-e", f"{k}={v}")]
        subprocess.run([*self.tmux, "new-session", "-d", "-s", name, "-x", "160", "-y", "50", *envargs,
                        f"{cmd}; sleep 900"], check=True, timeout=30)

    def pane(self):
        return subprocess.run([*self.tmux, "capture-pane", "-p", "-t", self.name], capture_output=True,
                              text=True, check=False, timeout=30).stdout

    def keys(self, *k, literal=False):
        subprocess.run([*self.tmux, "send-keys", "-t", self.name, *(["-l"] if literal else []), *k], check=True, timeout=30)

    def kill(self):
        subprocess.run([*self.tmux, "kill-server"], capture_output=True, check=False, timeout=30)


def reply_ats(pane, tag, body_only=False):
    """At-signs drawn below the echoed prompt line carrying ``tag`` (this turn's reply region).

    Any line counts (the classic CLI previews the first tokens inside its spinner row, ``⠦ … @@@@ · 2s``);
    the chrome's own ``@ files`` hint is subtracted. ``body_only`` counts only lines that are nothing but
    at-signs and gutter glyphs: the reply body proper."""
    lines = pane.splitlines()
    idx = max((i for i, ln in enumerate(lines) if tag in ln), default=None)
    if idx is None:
        return 0
    if body_only:
        return sum(len(m.group(1)) for ln in lines[idx + 1:] if (m := re.match(r"^[^\w@]*(@+)[^\w@]*$", ln)))
    return sum(ln.count("@") - ln.count("@ files") for ln in lines[idx + 1:])


screen_body = {}  # tag -> first frame showing the reply body itself (tmux surfaces)


def drive_tmux(a, p, surface):
    env = hermes_env(p, a.tree)
    args = "chat"
    if surface == "tui":
        env["HERMES_TUI_DIR"] = str(Path(a.tree) / "ui-tui")
        env["NODE_OPTIONS"] = f"--require {WITNESS / 'ws_witness.cjs'}"
        args = "chat --tui"
    cmd = f"cd {p['work']} && {a.python} -m hermes_cli.main {args}"
    t = Tmux(f"fto-{surface}-{os.getpid()}", cmd, env)
    try:
        time.sleep(a.boot)
        for i in range(a.n + a.warmup):
            tag = f"R{int(time.time() * 1000) % 10**9}"
            t.keys(prompt_for(tag), literal=True)
            deadline = time.time() + 10
            while tag not in t.pane() and time.time() < deadline:
                time.sleep(0.05)
            time.sleep(0.4)
            t_enter = time.time()
            t.keys("Enter")
            screen = body = None
            deadline = t_enter + 120
            frames, prev = [], None
            while time.time() < deadline:
                s = t.pane()
                now = time.time()
                if a.pane_log and s != prev:
                    frames.append({"t": now, "pane": s})
                    prev = s
                if screen is None and reply_ats(s, tag) > 0:
                    screen = now
                if body is None and reply_ats(s, tag, body_only=True) > 0:
                    body = now
                if screen and body:
                    break
                time.sleep(0.004)
            screen_body[tag] = body
            if a.pane_log:  # every distinct frame from Enter to the first reply char, for "what did the user see"
                with open(p["runs"] / f"{a.label}.frames.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"turn": i, "tag": tag, "enter": t_enter, "frames": frames}) + "\n")
            # let the turn settle (full reply drawn, pane quiet) so the next Enter never lands mid-turn
            last, quiet_since, deadline = None, time.time(), time.time() + 60
            while time.time() < deadline:
                s = "\n".join(t.pane().splitlines()[:-4])  # the status line ticks every second
                if s != last:
                    last, quiet_since = s, time.time()
                elif reply_ats(s, tag, body_only=True) >= 12 and time.time() - quiet_since > 1.5:
                    break
                time.sleep(0.1)
            yield i, tag, t_enter, screen
            time.sleep(a.gap)
    finally:
        (p["runs"] / f"{surface}-last.pane.txt").write_text(t.pane())
        subprocess.run([*t.tmux, "send-keys", "-t", t.name, "C-c"], capture_output=True, check=False, timeout=30)
        time.sleep(0.5)
        t.kill()


def last_user_text(path):
    """The newest user message of a captured body (earlier turns' tags ride along in the history)."""
    try:
        msgs = json.loads(path.read_bytes()).get("messages") or []
    except (OSError, ValueError):
        return ""
    for m in reversed(msgs):
        if m.get("role") == "user":
            c = m.get("content")
            return c if isinstance(c, str) else json.dumps(c)
    return ""


def assemble(p, surface, tag, t_enter, screen, extra=None, settle=1.0):
    """One Hermes turn's stage timeline (epoch seconds) from the witness lines after ``t_enter``."""
    time.sleep(settle)
    ev = witness_since(p, t_enter - 0.05)
    rec = {"enter": t_enter, "screen": screen}
    calls = []
    for e in ev:
        if e["ev"] == "http.call":
            if tag in last_user_text(p["bodies"] / f"{e['rid']}.body"):
                calls.append(e)
    if not calls:
        return None
    # the attempt that delivered (a provider 5xx / empty stream makes Hermes retry the same body)
    ok = [c for c in calls if c.get("status") == 200 and c.get("first_output")]
    call = ok[0] if ok else calls[-1]
    rec["provider_attempts"] = len(calls)
    rec["provider_failed_statuses"] = [c.get("status") for c in calls if c is not call]
    rec["rid"] = call["rid"]
    rec["conn"] = connection_state(call["trace"])
    c0, c1 = trace_time(call["trace"], "connection.connect_tcp.started"), trace_time(call["trace"], "connection.start_tls.complete")
    rec["connect_ms"] = ms(c1 - c0) if c0 and c1 else 0.0
    rec["send_headers"] = trace_time(call["trace"], "http11.send_request_headers.started") or call["t_call"]
    rec["resp_headers"] = trace_time(call["trace"], "http11.receive_response_headers.complete") or call.get("t_resp")
    rec["first_output"] = call.get("first_output")
    rec["provider_first_chunk"] = call.get("first_chunk")
    pre = {"cli": "cli", "tui": "tui", "desktop": "desktop"}[surface]
    sub = [e for e in ev if e["ev"] == f"{pre}.submit" and e["t"] >= t_enter - 0.01]
    recv = [e for e in ev if e["ev"] == f"{pre}.recv_delta" and e["t"] >= t_enter]
    cb = [e for e in ev if e["ev"] == "cli.on_delta" and e["t"] >= t_enter]
    # this turn's gateway trace: the first one received after the client's submit (other sessions' turns
    # interleave under load, so never match on http_send alone)
    anchor = sub[0]["t"] if sub else t_enter
    turns = [e for e in ev if e["ev"] == "turn" and e["marks"].get("received", 0) >= anchor - 0.005]
    if turns:
        turn = min(turns, key=lambda e: e["marks"]["received"])
        if turn["marks"]["received"] - anchor < 1.0:
            for h in TURN_HOPS:
                if h in turn["marks"]:
                    rec[h] = turn["marks"][h]
            rec["turn_notes"] = turn.get("notes")
            rec["session"] = turn.get("session")
    if sub:
        rec["client_submit"] = sub[0]["t"]
    if recv:
        rec["client_recv"] = recv[0]["t"]
    if cb and surface == "cli":
        rec["client_cb"] = cb[0]["t"]
    rec.update(extra or {})
    return rec


def cmd_run(a):
    p = run_paths(a.run)
    pid = int(p["pid"].read_text()) if p["pid"].exists() else 0
    if not (pid and alive(pid)):
        sys.exit("start this run's gateway first: overhead.py gateway start")
    if a.surface == "desktop":
        from desktop_driver import drive_desktop
        turns = drive_desktop(a, p)
    else:
        turns = drive_tmux(a, p, a.surface)
    rep = Replayer()
    out = p["runs"] / f"{a.label}.jsonl"
    load = len(p["loadpid"].read_text().split()) if p["loadpid"].exists() else 0
    for i, tag, t_enter, screen in turns:
        rec = assemble(p, a.surface, tag, t_enter, screen, {"screen_body": screen_body.get(tag)})
        if rec is None:
            print(json.dumps({"turn": i, "error": "no captured request carrying the tag"}), flush=True)
            continue
        direct = [rep.replay(rec["rid"], p["bodies"]) for _ in range(a.replays)]
        row = {"label": a.label, "surface": a.surface, "load_sessions": load, "turn": i, "warmup": i < a.warmup,
               "loadavg": os.getloadavg()[0], "tag": tag, "hermes": rec, "direct": direct}
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        d = [x["first_output_ms"] for x in direct if x.get("first_output_ms")]
        e2e = ms(screen - t_enter) if screen else None
        print(json.dumps({"turn": i, "enter_to_screen_ms": e2e, "direct_ms": d, "conn": rec["conn"],
                          "stages": len([k for k in CLI_STAGES if k in rec])}), flush=True)


def cmd_reassemble(a):
    """Rebuild each row's Hermes timeline from the run's witness (after a matcher fix); direct replays kept."""
    p = run_paths(a.run)
    for f in a.files:
        rows = [json.loads(ln) for ln in open(f, encoding="utf-8")]
        for r in rows:
            h = r["hermes"]
            extra = {k: h[k] for k in ("client_submit", "client_recv") if r["surface"] == "desktop" and k in h}
            rec = assemble(p, r["surface"], r["tag"], h["enter"], h.get("screen"), extra, settle=0)
            if rec:
                r["hermes"] = rec
        Path(f).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(f, len(rows))


# ---------------------------------------------------------------- report
def pct(vals, q):
    vals = sorted(vals)
    if not vals:
        return None
    k = (len(vals) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def cmd_report(a):
    rows = []
    for f in a.files:
        for ln in open(f, encoding="utf-8"):
            r = json.loads(ln)
            if not r.get("warmup"):
                rows.append(r)
    groups, retried = {}, []
    for r in rows:
        if r["hermes"].get("provider_attempts", 1) > 1:  # a provider 5xx + Hermes retry: not overhead, listed apart
            retried.append(r)
            continue
        groups.setdefault((r["surface"], "loaded" if r["load_sessions"] else "quiet"), []).append(r)
    md = []
    for (surface, cond), rs in sorted(groups.items()):
        stages = {}
        e2e, direct, overhead, conns, own = [], [], [], {}, []
        for r in rs:
            h = r["hermes"]
            present = [s for s in CLI_STAGES if h.get(s)]
            for x, y in itertools.pairwise(present):
                stages.setdefault(f"{x}->{y}", []).append((h[y] - h[x]) * 1000)
            d = [x["first_output_ms"] for x in r["direct"] if x.get("first_output_ms") is not None]
            if h.get("screen") and d:
                tot = (h["screen"] - h["enter"]) * 1000
                e2e.append(tot)
                direct.append(statistics.median(d))
                overhead.append(tot - statistics.median(d))
            if h.get("screen") and h.get("first_output") and h.get("send_headers"):
                own.append((h["screen"] - h["enter"] - (h["first_output"] - h["send_headers"])) * 1000)
            if h.get("first_output") and h.get("send_headers"):
                stages.setdefault("[hermes provider ttft] send_headers->first_output", []).append(
                    (h["first_output"] - h["send_headers"]) * 1000)
            conns[h.get("conn")] = conns.get(h.get("conn"), 0) + 1
            if h.get("conn") == "fresh":
                stages.setdefault("[fresh conn only] TCP+TLS handshake inside http_send->send_headers", []).append(
                    h.get("connect_ms") or 0)
        md.append(f"\n### {surface} / {cond} (n={len(rs)}, loadavg median "
                  f"{statistics.median([r['loadavg'] for r in rs]):.1f}, Hermes provider conn {conns}, "
                  f"direct conn {sorted({x['conn'] for r in rs for x in r['direct']})})\n")
        md.append("| quantity | median ms | p90 ms |\n|---|---:|---:|")
        for name, vals in (("Enter -> first reply char on screen (Hermes)", e2e),
                           ("direct replay: send -> first output byte", direct),
                           ("**overhead** (Hermes - direct)", overhead),
                           ("**Hermes-side ms** (Enter->screen minus its own provider send->first output)", own)):
            if vals:
                md.append(f"| {name} | {pct(vals, .5):.0f} | {pct(vals, .9):.0f} |")
        md.append("\n| stage | median ms | p90 ms | n |\n|---|---:|---:|---:|")
        order = [s for s in stages if not s.startswith("[")]
        for s in order + [s for s in stages if s.startswith("[")]:
            v = stages[s]
            md.append(f"| {s} | {pct(v, .5):.1f} | {pct(v, .9):.1f} | {len(v)} |")
        md.append("\nHermes stages before the first reply char, ranked by median ms (provider legs and the "
                  "after-first-char screen->screen_body excluded):")
        ranked = sorted(((pct(stages[s], .5), s) for s in order if s.split("->")[0] not in
                         ("send_headers", "resp_headers", "screen")), reverse=True)
        md.append(", ".join(f"{s} {m:.0f}" for m, s in ranked[:10]))
    for r in retried:
        h = r["hermes"]
        md.append(f"\nExcluded (provider retry): {r['surface']} turn {r['turn']} statuses "
                  f"{h.get('provider_failed_statuses')} -> 200, Enter->screen "
                  f"{(h['screen'] - h['enter']) * 1000 if h.get('screen') else float('nan'):.0f} ms")
    text = "\n".join(md)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")


def cmd_forget(a):
    """Delete the probe home's key copy, then scan the run dir for any key copied into it (matched by the
    sha256 fingerprints recorded at write time: the scan never needs the key itself, or today's key)."""
    p = run_paths(a.run)
    env = p["hh"] / ".env"
    if env.exists():
        env.unlink()
    fp_file = p["run"] / "key_fingerprints"
    fps = [json.loads(ln) for ln in open(fp_file, encoding="utf-8")] if fp_file.exists() else []
    wanted = {(f["len"], f["sha256"]) for f in fps}
    hits = []
    for length in sorted({n for n, _ in wanted}):
        token = re.compile(rb"[A-Za-z0-9._-]{%d,}" % length)
        for f in glob.glob(str(p["run"] / "**" / "*"), recursive=True):
            if f == str(fp_file) or not os.path.isfile(f) or os.path.getsize(f) > 50_000_000:
                continue
            try:
                data = open(f, "rb").read()
            except OSError:
                continue
            found = False
            for m in token.finditer(data):
                run_ = m.group(0)
                for i in range(min(len(run_) - length + 1, 20_000)):
                    if (length, hashlib.sha256(run_[i:i + length]).hexdigest()) in wanted:
                        found = True
                        break
                if found:
                    break
            if found:
                hits.append(f)
    print(json.dumps({"env_removed": True, "fingerprints": len(fps), "files_still_holding_key": sorted(set(hits))}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("home")
    s.add_argument("--run", required=True)
    s.add_argument("--reasoning", default="none", help="agent.reasoning_effort for the probe home, or 'keep'")
    for name in ("gateway", "load"):
        s = sub.add_parser(name)
        s.add_argument("action", choices=["start", "stop", "status"])
        s.add_argument("--run", required=True)
        s.add_argument("--tree", default=str(HERE.parents[1]))
        s.add_argument("--python", default=DEFAULT_PY)
        s.add_argument("--sessions", type=int, default=8)
        s.add_argument("--load-model", default=LOAD_MODEL)
        s.add_argument("--settle", type=float, default=20)
    s = sub.add_parser("run")
    s.add_argument("--run", required=True)
    s.add_argument("--surface", choices=["cli", "tui", "desktop"], required=True)
    s.add_argument("--label", required=True)
    s.add_argument("--n", type=int, default=10)
    s.add_argument("--warmup", type=int, default=1)
    s.add_argument("--replays", type=int, default=2)
    s.add_argument("--gap", type=float, default=1.5)
    s.add_argument("--boot", type=float, default=15)
    s.add_argument("--tree", default=str(HERE.parents[1]))
    s.add_argument("--python", default=DEFAULT_PY)
    s.add_argument("--pane-log", action="store_true", help="tmux: keep every distinct pane frame until the reply")
    s.add_argument("--cdp-port", type=int, default=0, help="desktop: the renderer's CDP port (0 = pick a free one)")
    s.add_argument("--vite-port", type=int, default=0, help="desktop: Vite renderer port (0 = pick a free one)")
    s.add_argument("--display", type=int, default=0, help="desktop: private Xvnc display number (0 = first free)")
    s.add_argument("--desktop-build", action="store_true", help="desktop: rebuild the Electron main bundle first")
    s.add_argument("--pty-node", help="desktop: a pty.node to copy into a harness-owned --tree that lacks one")
    s.add_argument("--owned-root", help="desktop: only trees under this dir may be written (default: the run's parent)")
    s.add_argument("--desktop-scratch", help="desktop: rig dir (default <run>/desktop)")
    s.add_argument("--electron-cache", help="desktop: where the pinned Electron zip is unzipped "
                                            "(default <run>/../electron)")
    s = sub.add_parser("report")
    s.add_argument("files", nargs="+")
    s.add_argument("--out")
    s = sub.add_parser("reassemble")
    s.add_argument("--run", required=True)
    s.add_argument("files", nargs="+")
    s = sub.add_parser("forget")
    s.add_argument("--run", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    {"home": cmd_home, "gateway": cmd_gateway, "load": cmd_load, "run": cmd_run, "report": cmd_report,
     "reassemble": cmd_reassemble, "forget": cmd_forget}[a.cmd](a)


if __name__ == "__main__":
    main()
