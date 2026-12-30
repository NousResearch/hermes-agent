#!/usr/bin/env python3
"""Offline self-test of the harness's own logic (no gateway, no provider, no spend):

  SSE output detector: whitespace, split reads, role-only opener, tool calls
  turn matcher: a load session's turn received first must not win; session id join; http_send fallback
  config allowlist: comments, aliases, inline mappings, reasoning override
  forget: hidden files, keys split across chunks, outside dirs (with spaces), legacy sha-only fingerprints
  pid records: a reused PID (different start time) is never "ours"

Run with the Hermes env python: ``python selftest.py``. Exits non-zero on the first failure.
"""
import contextlib
import io
import json
import os
import random
import shutil
import string
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import overhead as o

W = o.witness_module()


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        sys.exit(1)


def detect(*reads):
    d = W.OutputDetector()
    return [d.feed(r) for r in reads]


# ---- SSE detector
opener = b'data: {"choices":[{"delta":{"content":"","role":"assistant"}}]}\n\n'
check("role-only opener is not output", detect(opener) == [False])
check("compact content", detect(opener + b'data: {"choices":[{"delta":{"content":"@@"}}]}\n\n') == [True])
check("spaced JSON", detect(b'data: {"choices": [{"delta": {"content": "@"}}]}\n\n') == [True])
check("event split across reads", detect(b'data: {"choices":[{"delta":{"cont', b'ent":"@"}}]}\n', b"\n")
      == [False, True, True])
check("tool call", detect(b'data: {"choices":[{"delta":{"tool_calls":[{"index":0}]}}]}\n\n') == [True])
check("reasoning", detect(b'data: {"choices":[{"delta":{"reasoning":"hm"}}]}\n\n') == [True])
check("[DONE] / usage only", detect(b"data: [DONE]\n\n", b'data: {"choices":[],"usage":{}}\n\n') == [False, False])

# ---- turn matcher
def turn(sess, received, http_send):
    return {"ev": "turn", "session": sess, "marks": {"received": received, "http_send": http_send}}


load = turn("load", 1000.000, 1000.321)
mine = turn("mine", 1000.002, 1000.143)
attempts = [{"t_call": 1000.144}]
got, how = o.match_turn([load, mine], {"t": 1000.001, "session": "mine"}, 999.9, attempts)
check("session join beats an earlier load turn", got is mine and how == "session")
got, how = o.match_turn([load, mine], {"t": 1000.001}, 999.9, attempts)
check("no session id: http_send fallback picks the right turn", got is mine and how == "http_send")
got, how = o.match_turn([load], {"t": 1000.001}, 999.9, attempts)
check("no plausible turn: no match rather than a wrong one", got is None)
got, how = o.match_turn([load], {"t": 1000.001, "session": "mine"}, 999.9, attempts)
check("session id with no turn of that session: no match", got is None)

# ---- config allowlist
y = """# top comment
base: &b {x: 1, secret: s}
agent: {reasoning_effort: low, max_turns: 3}
# column-0 comment inside
display:
  <<: *b
  streaming: true
platforms: {telegram: {token: T}}
auth: {k: v}
"""
out = o._hermes_yaml().safe_load(o.allowlisted_config(y, reasoning="none"))
check("allowlist keeps only allowed keys", sorted(out) == ["agent", "display"])
check("reasoning override", out["agent"] == {"reasoning_effort": "none", "max_turns": 3})
check("alias resolved, no secrets leak", out["display"]["x"] == 1 and "token" not in json.dumps(out))

# ---- forget
alpha = string.ascii_letters + string.digits + "._-"
key = "".join(random.choice(alpha) for _ in range(2223))
key2 = "".join(random.choice(alpha) for _ in range(2223))
scratch = Path(tempfile.mkdtemp())
try:
    run, outside = scratch / "run", scratch / "outside dir with spaces"
    p = o.run_paths(run)
    p["hh"].mkdir(parents=True)
    outside.mkdir()
    fp2 = o.key_fingerprint(key2)
    legacy = {"sha256": fp2["sha256"], "len": fp2["len"]}  # the pre-rolling-hash record format
    (run / "key_fingerprints").write_text(json.dumps(o.key_fingerprint(key)) + "\n" + json.dumps(legacy) + "\n")
    (p["home"] / ".config").mkdir(parents=True)
    (p["home"] / ".config" / ".hidden").write_text("Bearer " + key)
    (run / "big.bin").write_bytes(os.urandom(3000) + b" " + key.encode() + b"\n" + b"z" * 9_000_000)
    (run / "near.txt").write_text(key[:-1] + "!")
    (run / "legacy.txt").write_text("k=" + key2)
    (outside / "x.log").write_text("k=" + key)
    o.record_outside_dir(p, outside)
    old_chunk, o._CHUNK = o._CHUNK, 1000
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        o.cmd_forget(types.SimpleNamespace(run=str(run)))
    o._CHUNK = old_chunk
    hits = sorted(Path(h).name for h in json.loads(buf.getvalue())["files_still_holding_key"])
    check("forget: hidden, split-chunk, outside-with-spaces, legacy; near miss ignored",
          hits == [".hidden", "big.bin", "legacy.txt", "x.log"])
finally:
    shutil.rmtree(scratch)

# ---- pid records
check("own pid is ours", o.ours_alive(os.getpid(), o.proc_start_time(os.getpid())))
check("same pid, other start time is not ours", not o.ours_alive(os.getpid(), "1"))
check("bare-pid legacy record is never signalled", not o.ours_alive(os.getpid(), None))
print("selftest: all passed")
