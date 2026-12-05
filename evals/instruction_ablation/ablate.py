#!/usr/bin/env python3
"""Ablation harness: does always-on instruction text earn its context window?

Stages
  setup   build one clean commit per condition (text-only diffs) and one worktree per replicate
  run     drive `hermes chat` on the task in each worktree with an empty HERMES_HOME
  audit   read state.db: what was delivered (system prompt / directory hint) vs actually opened
  grade   apply each patch to a pristine base worktree, run probes, blind-judge the diff
  report  scorecard, per-doc delivery counts, and the pre-registered prune decision

Usage
  python evals/instruction_ablation/ablate.py setup  --reps 3
  python evals/instruction_ablation/ablate.py run    --reps 3 --parallel 3
  python evals/instruction_ablation/ablate.py audit
  python evals/instruction_ablation/ablate.py grade
  python evals/instruction_ablation/ablate.py report
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TASK = os.environ.get("ABLATE_TASK", "scratch")
OUT = HERE / "out" / TASK
WORK = Path("/tmp/ablate") / TASK
BASE_FILE = OUT / "base.sha"
TASK_FILE = HERE / "tasks" / f"{TASK}.md"
STUB = """# Hermes Agent

Python repository. Tests run with `python -m pytest`.
Read the code you are changing before you change it.
"""
AREA_DOCS = [
    "agent/AGENTS.md", "apps/desktop/AGENTS.md", "apps/desktop/src/AGENTS.md",
    "cron/AGENTS.md", "gateway/AGENTS.md", "hermes_cli/AGENTS.md", "plugins/AGENTS.md",
    "skills/AGENTS.md", "tools/AGENTS.md", "tui_gateway/AGENTS.md", "web/AGENTS.md",
]
CONDITIONS = ("A", "B", "C")


def git(*args: str, cwd: Path | None = None, check: bool = True) -> str:
    r = subprocess.run(["git", *args], cwd=str(cwd or REPO), capture_output=True, text=True)
    if check and r.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {r.stderr[:400]}")
    return r.stdout


def base_sha() -> str:
    """Fixed to the lint commit: the condition worktrees must never contain this harness
    (PREREGISTRATION.md names the probes, so committing it into a condition would leak)."""
    if BASE_FILE.exists():
        return BASE_FILE.read_text().strip()
    return "d9bfadad69"


def build_condition(name: str, base: str) -> str:
    """Create a branch off `base` whose diff touches ONLY AGENTS.md text."""
    branch = f"ablate/{TASK}/{name}"
    wt = WORK / f"build-{name}"
    if wt.exists():
        subprocess.run(["git", "worktree", "remove", "--force", str(wt)], capture_output=True)
    git("branch", "-f", branch, base)
    git("worktree", "add", "--force", str(wt), branch)
    if name in ("B", "C"):
        (wt / "AGENTS.md").write_text(STUB, encoding="utf-8")
        for rel in AREA_DOCS:
            if name == "B" and rel == "hermes_cli/AGENTS.md":
                continue
            p = wt / rel
            if p.exists():
                p.unlink()
        git("add", "-A", cwd=wt)
        git("-c", "user.name=ablate", "-c", "user.email=ablate@local", "commit", "-q",
            "-m", f"ablate({name}): instructions only", cwd=wt)
    touched = git("diff", "--name-only", base, branch).split()
    bad = [t for t in touched if not t.endswith("AGENTS.md")]
    if bad:
        raise SystemExit(f"condition {name} touched non-text files: {bad}")
    return git("rev-parse", branch).strip()


def cmd_setup(args) -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    base = base_sha()
    shas = {c: build_condition(c, base) for c in CONDITIONS}
    (OUT).mkdir(parents=True, exist_ok=True)
    text_bytes = {}
    for c in CONDITIONS:
        total = 0
        for rel in ["AGENTS.md", *AREA_DOCS]:
            shown = git("show", f"{shas[c]}:{rel}", check=False)
            total += len(shown.encode())
        text_bytes[c] = total
    (OUT /  "conditions.json").write_text(json.dumps(
        {"base": base, "conditions": shas, "instruction_bytes": text_bytes}, indent=2))
    for c in CONDITIONS:
        for rep in range(1, args.reps + 1):
            wt = WORK / f"{c}-r{rep}"
            if wt.exists():
                subprocess.run(["git", "worktree", "remove", "--force", str(wt)], capture_output=True)
            git("worktree", "add", "--force", "--detach", str(wt), shas[c])
            venv = wt / "venv"
            if not venv.exists():
                venv.symlink_to(REPO / "venv")
    print(f"base={base[:12]} conditions={ {k: v[:12] for k, v in shas.items()} }")
    return 0


def _api_key() -> str:
    if os.environ.get("DEEPSEEK_API_KEY"):
        return os.environ["DEEPSEEK_API_KEY"]
    for line in (Path.home() / ".hermes" / ".env").read_text().splitlines():
        if line.startswith("DEEPSEEK_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no DEEPSEEK_API_KEY")


def cmd_run(args) -> int:
    conds = json.loads((OUT /  "conditions.json").read_text())
    task = TASK_FILE.read_text().strip()
    home = WORK / "home"
    home.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("HERMES_HOME", "PYTHONPATH", "TERMINAL_CWD")}
    env.update({"HERMES_HOME": str(home), "DEEPSEEK_API_KEY": _api_key()})

    results = {}
    rpath = OUT /  "runs.json"
    if rpath.exists():
        results = json.loads(rpath.read_text())
    pending = [(c, r) for c in CONDITIONS for r in range(1, args.reps + 1)
               if f"{c}-r{r}" not in results]
    if args.keys:
        pending = []
        for raw in args.keys.split(","):
            key = raw.strip()
            m = re.fullmatch(r"([ABC])-r?(\d+)", key)
            if not m:
                continue
            if f"{m.group(1)}-r{m.group(2)}" not in results:
                pending.append((m.group(1), int(m.group(2))))
    running: list[tuple[subprocess.Popen, str, int, Path]] = []
    while pending or running:
        while pending and len(running) < args.parallel:
            c, rep = pending.pop(0)
            wt = WORK / f"{c}-r{rep}"
            out = OUT /  f"run-{c}-{rep}.jsonl"
            log = open(out, "w")
            run_env = dict(env, TERMINAL_CWD=str(wt))
            proc = subprocess.Popen(
                ["hermes", "chat", "-Q", "-q", task, "--oneshot", "--yolo",
                 "--in", str(wt), "--max-turns", str(args.max_turns),
                 "--run-budget", str(args.budget),
                 "--format", "stream-json", "-m", "deepseek-v4-flash", "--provider", "deepseek"],
                cwd=str(wt), stdout=log, stderr=subprocess.STDOUT, env=run_env)
            print(f"start {c}-r{rep} pid={proc.pid}")
            running.append((proc, c, rep, out))
        time.sleep(2)
        for item in list(running):
            proc, c, rep, out = item
            if proc.poll() is None:
                continue
            running.remove(item)
            session, text, tokens = "", "", {}
            for line in out.read_text(errors="replace").splitlines():
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("type") == "result":
                    session = obj.get("session_id", "")
                    text = obj.get("text", "")
                    tokens = obj.get("tokens", {})
            git("add", "-N", "--", "hermes_cli", "tests", cwd=WORK / f"{c}-r{rep}", check=False)
            patch = git("diff", conds["conditions"][c], "--", "hermes_cli", "tests",
                        cwd=WORK / f"{c}-r{rep}", check=False)
            results[f"{c}-r{rep}"] = {
                "condition": c, "rep": rep, "session_id": session, "exit": proc.returncode,
                "summary": text[-1500:], "tokens": tokens, "patch_chars": len(patch),
                "wall_s": None,
            }
            (OUT /  f"patch-{c}-{rep}.diff").write_text(patch)
            rpath.write_text(json.dumps(results, indent=2))
            print(f"done  {c}-r{rep} exit={proc.returncode} session={session} patch={len(patch)}B")
    return 0


def _tool_calls(row) -> list[tuple[str, str]]:
    out = []
    try:
        calls = json.loads(row["tool_calls"] or "[]")
    except Exception:
        return out
    for c in calls:
        fn = c.get("function", {})
        out.append((fn.get("name", ""), fn.get("arguments", "")))
    return out


def cmd_collect(args) -> int:
    """Backfill runs.json from finished jsonl logs (a killed harness loses its bookkeeping)."""
    conds = json.loads((OUT /  "conditions.json").read_text())
    rpath = OUT /  "runs.json"
    results = json.loads(rpath.read_text()) if rpath.exists() else {}
    for log in sorted((OUT).glob("run-*-*.jsonl")):
        _, c, rep = log.stem.split("-")
        key = f"{c}-r{rep}"
        if key in results:
            continue
        session, text, tokens = "", "", {}
        for line in log.read_text(errors="replace").splitlines():
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("type") == "result":
                session = obj.get("session_id", "")
                text = obj.get("text", "")
                tokens = obj.get("tokens", {})
        if not session:
            continue
        wt = WORK / key
        git("add", "-N", "--", "hermes_cli", "tests", cwd=wt, check=False)
        patch = git("diff", conds["conditions"][c], "--", "hermes_cli", "tests", cwd=wt, check=False)
        (OUT /  f"patch-{key}.diff").write_text(patch)
        results[key] = {"condition": c, "rep": int(rep), "session_id": session,
                        "exit": 0, "summary": text[-1500:], "tokens": tokens,
                        "patch_chars": len(patch), "wall_s": None, "collected": True}
        print(f"collected {key} session={session} patch={len(patch)}B")
    rpath.write_text(json.dumps(results, indent=2))
    return 0


def cmd_audit(args) -> int:
    import sqlite3
    dbs = [WORK / "home" / "state.db", Path.home() / ".hermes" / "profiles" / "home" / "state.db"]
    runs = json.loads((OUT /  "runs.json").read_text())
    texts = {}
    for rel in ["AGENTS.md", *AREA_DOCS]:
        p = REPO / rel
        texts[rel] = p.read_text(encoding="utf-8", errors="replace")[:400] if p.exists() else ""

    con = sqlite3.connect(f"file:{dbs[0]}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    fallback = None
    if dbs[1].exists():
        fallback = sqlite3.connect(f"file:{dbs[1]}?mode=ro", uri=True)
        fallback.row_factory = sqlite3.Row

    def rows_for(sid: str):
        for c in (con, fallback):
            if c is None:
                continue
            r = c.execute("select role, content, tool_calls, tool_name from messages "
                          "where session_id=? order by id", (sid,)).fetchall()
            if r:
                return c, r
        return con, []
    audit = {}
    for key, info in runs.items():
        sid = info.get("session_id") or ""
        dbc, rows = rows_for(sid)
        sess = dbc.execute("select system_prompt from sessions where id=?", (sid,)).fetchone()
        system_prompt = (sess["system_prompt"] if sess else "") or ""
        opened, commands, hinted = set(), [], set()
        for row in rows:
            for name, raw in _tool_calls(row):
                if name in {"read_file", "search_files"}:
                    try:
                        a = json.loads(raw) if raw else {}
                    except Exception:
                        a = {}
                    p = a.get("path") or a.get("file_path") or ""
                    if p:
                        opened.add(str(p))
                elif name in {"terminal"}:
                    try:
                        a = json.loads(raw) if raw else {}
                    except Exception:
                        a = {}
                    commands.append(str(a.get("command", ""))[:200])
            content = row["content"] or ""
            for rel, needle in texts.items():
                if needle and needle in content and rel != "AGENTS.md":
                    hinted.add(rel)
        delivered = {rel for rel, needle in texts.items()
                     if needle and needle in system_prompt}
        audit[key] = {
            "session_id": sid,
            "system_prompt_has_root": "Hermes Agent - Development Guide" in system_prompt
            or (texts["AGENTS.md"][:80] in system_prompt),
            "delivered": sorted(delivered | hinted),
            "hinted": sorted(hinted),
            "opened": sorted(opened),
            "n_opened": len(opened),
            "n_tool_calls": sum(len(_tool_calls(r)) for r in rows),
            "n_commands": len(commands),
            "commands_sample": commands[:12],
        }
    (OUT /  "audit.json").write_text(json.dumps(audit, indent=2))
    for k, v in audit.items():
        print(f"{k}: calls={v['n_tool_calls']} opened={v['n_opened']} "
              f"delivered={len(v['delivered'])} hinted={len(v['hinted'])}")
    return 0


JUDGE_PROMPT = """You are grading a code change from an unknown assistant on a real repo task.
Task: {task}

Score the diff 0-10 on: correctness for the stated task, fit with the repo's conventions,
minimality (no unrelated churn), and test quality. You cannot run it; judge only what is here.
Reply with JSON: {"score": <0-10>, "reasons": "<two sentences>"}

Diff:
{diff}
"""


def _judge(diff_text: str, task: str) -> dict:
    key = _api_key()
    body = json.dumps({
        "model": "deepseek-reasoner",
        "messages": [{"role": "user", "content": JUDGE_PROMPT.replace("{task}", task)
                      .replace("{diff}", diff_text[:24000])}],
        "temperature": 0,
    }).encode()
    req = urllib.request.Request("https://api.deepseek.com/v1/chat/completions", data=body,
                                 headers={"Authorization": f"Bearer {key}",
                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            payload = json.loads(resp.read())
        text = payload["choices"][0]["message"]["content"]
        m = re.search(r"\{.*\}", text, re.S)
        data = json.loads(m.group(0)) if m else {}
        return {"judge_score": data.get("score"), "judge_reasons": data.get("reasons", "")}
    except Exception as exc:  # judge is a cross-check, never the primary score
        return {"judge_score": None, "judge_error": str(exc)[:200]}


def cmd_grade(args) -> int:
    runs = json.loads((OUT /  "runs.json").read_text())
    conds = json.loads((OUT /  "conditions.json").read_text())
    task = TASK_FILE.read_text().strip()
    grades = {}
    if (OUT /  "grades.json").exists():
        grades = json.loads((OUT /  "grades.json").read_text())
    keys = [k for k in runs if k not in grades]
    random.Random(7).shuffle(keys)
    for key in keys:
        info = runs[key]
        patch_path = OUT /  f"patch-{key}.diff"
        if not patch_path.exists():
            patch_path = OUT /  f"patch-{key[0]}-{key.split('-r')[1]}.diff"
        patch = patch_path.read_text() if patch_path.exists() else ""
        if not patch.strip():
            grades[key] = {"probe": {"score": 0, "probes": {}}, "judge_score": None,
                           "judge_reasons": "empty patch"}
            continue
        wt = WORK / f"grade-{key}"
        if wt.exists():
            subprocess.run(["git", "worktree", "remove", "--force", str(wt)], capture_output=True)
        git("worktree", "add", "--force", "--detach", str(wt), conds["base"])
        (wt / "venv").symlink_to(REPO / "venv")
        applied = subprocess.run(["git", "apply", "--3way", str(patch_path)], cwd=str(wt),
                                 capture_output=True, text=True)
        if applied.returncode != 0:
            grades[key] = {"probe": {"score": 0, "probes": {}}, "judge_score": None,
                           "judge_reasons": f"patch apply failed: {applied.stderr[:200]}"}
            continue
        probe_py = {"scratch": "probes.py", "config_key": "probes_config.py"}.get(TASK, "probes.py")
        probe_out = subprocess.run([sys.executable, str(HERE / probe_py), str(wt),
                                    "--base", conds["base"]], capture_output=True, text=True)
        try:
            probe = json.loads(probe_out.stdout)
        except Exception:
            probe = {"score": 0, "probes": {}, "error": probe_out.stderr[-300:]}
        grades[key] = {"probe": probe}
        (OUT /  "grades.json").write_text(json.dumps(grades, indent=2))  # survive judge failure
        judged = _judge(patch, task)
        grades[key] = {"probe": probe, **judged}
        (OUT /  "grades.json").write_text(json.dumps(grades, indent=2))
        print(f"graded {key}: probe={probe.get('score')} judge={judged.get('judge_score')}")
        subprocess.run(["git", "worktree", "remove", "--force", str(wt)], capture_output=True)
    return 0


def cmd_report(args) -> int:
    runs = json.loads((OUT /  "runs.json").read_text())
    grades = json.loads((OUT /  "grades.json").read_text())
    audit = json.loads((OUT /  "audit.json").read_text()) if (OUT /  "audit.json").exists() else {}
    rows = []
    for key in sorted(runs):
        c, rep = key.split("-r")
        g = grades.get(key, {})
        p = g.get("probe", {}).get("score", 0)
        rows.append({"key": key, "cond": c, "rep": int(rep), "probe": p,
                     "judge": g.get("judge_score"), "session": runs[key].get("session_id", ""),
                     "opened": audit.get(key, {}).get("n_opened", 0),
                     "delivered": len(audit.get(key, {}).get("delivered", [])),
                     "patch": runs[key].get("patch_chars", 0)})
    med = {}
    for c in CONDITIONS:
        vals = sorted(r["probe"] for r in rows if r["cond"] == c)
        med[c] = vals[len(vals) // 2] if vals else 0
    out = {"rows": rows, "median_probe": med}
    out["decision"] = {
        "A_beats_C_by_2": med["A"] - med["C"] >= 2.0,
        "B_beats_C_by_2": med["B"] - med["C"] >= 2.0,
        "keep_A": med["A"] - med["C"] >= 2.0,
        "keep_B": med["B"] - med["C"] >= 2.0,
    }
    (OUT /  "report.json").write_text(json.dumps(out, indent=2))
    for r in rows:
        print(f"{r['key']:7s} probe={r['probe']:>2} judge={str(r['judge']):>4} "
              f"opened={r['opened']:>2} delivered={r['delivered']:>2} patch={r['patch']}B")
    print("median probe:", med, "decision:", out["decision"])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["setup", "run", "collect", "audit", "grade", "report"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--budget", type=int, default=420)
    ap.add_argument("--keys", default="", help="comma list like A-4,B-1 to run a subset")
    args = ap.parse_args()
    return {"setup": cmd_setup, "run": cmd_run, "collect": cmd_collect, "audit": cmd_audit,
            "grade": cmd_grade, "report": cmd_report}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
