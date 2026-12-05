#!/usr/bin/env python3
"""One-off: which files did the ablation runs actually touch, per condition?

Reads both run homes' state.db and prints, per session: skill_view calls, reads of any
skills/ path, reads of any AGENTS.md, and whether the root AGENTS.md reached the prompt.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path("/home/ubuntu/.hermes/hermes-agent/evals/instruction_ablation")
DBs = [Path("/tmp/ablate/home/state.db"), Path("/tmp/ablate/scratch/home/state.db"), Path("/tmp/ablate/config_key/home/state.db")]

conns = [sqlite3.connect(f"file:{p}?mode=ro", uri=True) for p in DBs if p.exists()]
for c in conns:
    c.row_factory = sqlite3.Row

for task in ("scratch", "config_key"):
    rp = ROOT / "out" / task / "runs.json"
    if not rp.exists():
        continue
    runs = json.loads(rp.read_text())
    print(f"== {task}")
    for key, info in sorted(runs.items()):
        sid = info.get("session_id")
        row = None
        for c in conns:
            row = c.execute("select 1 from sessions where id=?", (sid,)).fetchone()
            if row:
                break
        if not row:
            print(f"  {key}: session not found")
            continue
        c = [x for x in conns if x.execute("select 1 from sessions where id=?", (sid,)).fetchone()][0]
        msgs = c.execute("select tool_calls, content from messages where session_id=?", (sid,)).fetchall()
        skills, agents, n = 0, set(), 0
        for m in msgs:
            try:
                calls = json.loads(m["tool_calls"] or "[]")
            except Exception:
                calls = []
            for call in calls:
                n += 1
                fn = call.get("function", {})
                name, raw = fn.get("name", ""), fn.get("arguments", "") or "{}"
                if name == "skill_view":
                    skills += 1
                try:
                    a = json.loads(raw)
                except Exception:
                    a = {}
                p = str(a.get("path") or a.get("file_path") or "")
                if "/skills/" in p or p.startswith("skills/"):
                    skills += 1
                if p.endswith("AGENTS.md"):
                    agents.add(p.split("/")[-2] if "/" in p else p)
        print(f"  {key}: calls={n} skill_touches={skills} agents_md_opened={sorted(agents)}")
