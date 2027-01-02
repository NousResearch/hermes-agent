"""``hermes evidence``: one handoff manifest for a piece of software work.

``capture`` records, for one project, the plan revision (content hash), the exact code state (HEAD
plus a fingerprint of uncommitted changes and the changed files), test receipts read from JUnit
XML, and browser evidence (screenshots, videos). Evidence files are copied into the active
profile's home (``<HERMES_HOME>/evidence/<name>/``) so the manifest still opens after the test
output directory is wiped or the machine restarts, and another profile never sees it.

``show`` re-checks everything against the disk now: a stored file that is gone reads
``unavailable``, a plan or code state that moved reads ``changed since capture``. Failing tests
come first, each with its ``file:line`` and the screenshot attached to it. Evidence that was
promised but never existed (an attachment the report names, ``--expect video`` with no video) is
listed under omissions, never counted as passing.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

EXIT_OK = 0
EXIT_NOT_FOUND = 1
EXIT_BAD_INPUT = 2

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_ATTACHMENT_RE = re.compile(r"\[\[ATTACHMENT\|(.+?)\]\]")
_TRACE_LINE_RE = re.compile(r"([\w./\\-]+\.\w+):(\d+)")
_VIDEO_SUFFIXES = {".webm", ".mp4", ".mov", ".mkv"}


def _store() -> Path:
    from hermes_constants import get_hermes_home

    return get_hermes_home() / "evidence"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(project: Path, *argv: str) -> bytes | None:
    try:
        done = subprocess.run(["git", "-C", str(project), *argv], capture_output=True,
                              stdin=subprocess.DEVNULL, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def code_state(project: Path) -> dict:
    """HEAD, branch, changed files and one fingerprint covering every uncommitted byte."""
    head = _git(project, "rev-parse", "HEAD")
    if head is None:
        return {"available": False}
    branch = (_git(project, "rev-parse", "--abbrev-ref", "HEAD") or b"").decode().strip()
    diff = _git(project, "diff", "HEAD", "--binary") or b""
    untracked = (_git(project, "ls-files", "--others", "--exclude-standard", "-z") or b"").split(b"\0")
    digest = hashlib.sha256(head + diff)
    for rel in sorted(p for p in untracked if p):
        path = project / os.fsdecode(rel)
        digest.update(rel + b"\0" + (_sha256(path).encode() if path.is_file() else b"-"))
    numstat = (_git(project, "diff", "HEAD", "--numstat") or b"").decode(errors="replace")
    files = [line.split("\t", 2)[2] for line in numstat.splitlines() if line.count("\t") >= 2]
    files += [os.fsdecode(p) + " (untracked)" for p in untracked if p]
    return {"available": True, "head": head.decode().strip(), "branch": branch,
            "dirty": bool(diff or any(untracked)), "fingerprint": digest.hexdigest(), "files": files}


def _case_location(case, project: Path, detail: str) -> tuple[str, int | None]:
    file_attr, line_attr = case.get("file") or "", case.get("line") or ""
    if file_attr:
        return file_attr, int(line_attr) if line_attr.isdigit() else None
    # xunit2 (pytest's default) drops file/line: take the deepest frame inside the project.
    for path, line in reversed(_TRACE_LINE_RE.findall(detail)):
        if (project / path).is_file():
            return path, int(line)
    module = (case.get("classname") or "").rsplit(".", 1)[0].replace(".", "/") + ".py"
    return (module if (project / module).is_file() else ""), None


def read_junit(report: Path, project: Path) -> list[dict]:
    """Every test case in a JUnit XML report, with outcome, location and named attachments."""
    from defusedxml import ElementTree

    cases = []
    for case in ElementTree.parse(report).getroot().iter("testcase"):
        problem = case.find("failure")
        if problem is None:
            problem = case.find("error")
        outcome = ("failed" if problem is not None
                   else "skipped" if case.find("skipped") is not None else "passed")
        detail = "" if problem is None else f"{problem.get('message') or ''}\n{problem.text or ''}"
        logs = "".join((node.text or "") for tag in ("system-out", "system-err")
                       for node in case.iter(tag))
        path, line = _case_location(case, project, detail)
        cases.append({
            "id": f"{case.get('classname') or ''}::{case.get('name') or ''}".strip(":"),
            "outcome": outcome, "file": path, "line": line,
            "message": (problem.get("message") or "").strip()[:300] if problem is not None else "",
            "attachments": [str((report.parent / a).resolve()) if not os.path.isabs(a) else a
                            for a in _ATTACHMENT_RE.findall(logs)],
        })
    return cases


def _store_file(src: Path, dest_dir: Path, kind: str, test: str = "") -> dict:
    item = {"kind": kind, "source": str(src), "test": test}
    if not src.is_file():
        return {**item, "stored": "", "sha256": "", "bytes": 0}
    dest_dir.mkdir(parents=True, exist_ok=True)
    digest = _sha256(src)
    dest = dest_dir / f"{digest[:12]}-{src.name}"
    shutil.copy2(src, dest)
    return {**item, "stored": str(dest), "sha256": digest, "bytes": dest.stat().st_size}


def _kind(path: str) -> str:
    return "video" if Path(path).suffix.lower() in _VIDEO_SUFFIXES else "screenshot"


def _default_name(project: Path, code: dict) -> str:
    raw = f"{project.name}-{code.get('branch') or 'work'}"
    return re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-.")[:96] or "work"


def capture(project: Path, *, name: str = "", plan: Path | None = None,
            junit: Sequence[Path] = (), screenshots: Sequence[Path] = (),
            videos: Sequence[Path] = (), expect: Sequence[str] = ()) -> dict:
    project = project.expanduser().resolve()
    code = code_state(project)
    name = name or _default_name(project, code)
    if not _NAME_RE.match(name):
        raise ValueError(f"invalid name {name!r}: use letters, digits, '.', '_' or '-'")
    files_dir = _store() / name
    if files_dir.exists():
        shutil.rmtree(files_dir)
    tests, evidence = [], []
    for report in junit:
        for case in read_junit(report.expanduser().resolve(), project):
            for attached in case.pop("attachments"):
                evidence.append(_store_file(Path(attached), files_dir, _kind(attached), case["id"]))
            tests.append(case)
    evidence += [_store_file(p.expanduser().resolve(), files_dir, "screenshot") for p in screenshots]
    evidence += [_store_file(p.expanduser().resolve(), files_dir, "video") for p in videos]
    plan_rec = None
    if plan is not None:
        plan = plan.expanduser().resolve()
        plan_rec = {"path": str(plan), "sha256": _sha256(plan) if plan.is_file() else ""}
    omissions = [f"{e['kind']} not found at capture: {e['source']}" for e in evidence if not e["stored"]]
    omissions += [f"no {kind} was captured" for kind in expect
                  if not any(e["kind"] == kind and e["stored"] for e in evidence)]
    if plan_rec is not None and not plan_rec["sha256"]:
        omissions.append(f"plan not found at capture: {plan_rec['path']}")
    if not tests:
        omissions.append("no test receipts were captured")
    manifest = {"version": 1, "name": name, "captured_at": time.time(), "project": str(project),
                "plan": plan_rec, "code": code, "tests": tests, "evidence": evidence,
                "omissions": omissions}
    _store().mkdir(parents=True, exist_ok=True)
    target = _store() / f"{name}.json"
    staged = target.with_suffix(".json.tmp")
    staged.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(staged, target)
    return manifest


def load(name: str) -> dict | None:
    path = _store() / f"{name}.json"
    if not _NAME_RE.match(name) or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8-sig"))


def recheck(manifest: dict) -> dict:
    """The manifest with every pointer re-checked against the disk now."""
    for item in manifest["evidence"]:
        stored = Path(item["stored"]) if item["stored"] else None
        item["status"] = ("unavailable" if stored is None or not stored.is_file()
                          else "ok" if _sha256(stored) == item["sha256"] else "changed since capture")
    plan = manifest.get("plan")
    if plan:
        path = Path(plan["path"])
        plan["status"] = ("unavailable" if not path.is_file()
                          else "ok" if _sha256(path) == plan["sha256"] else "changed since capture")
    code = manifest["code"]
    if code.get("available"):
        now = code_state(Path(manifest["project"]))
        code["status"] = ("unavailable" if not now.get("available")
                          else "ok" if now["fingerprint"] == code["fingerprint"]
                          else "changed since capture")
        code["head_now"] = now.get("head", "")
    return manifest


def _render(manifest: dict) -> str:
    code, tests = manifest["code"], manifest["tests"]
    failed = [t for t in tests if t["outcome"] == "failed"]
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(manifest["captured_at"]))
    lines = [f"Evidence: {manifest['name']}  (captured {when})", f"Project:  {manifest['project']}"]
    if code.get("available"):
        state = f"{code['head'][:12]} on {code['branch']}" + (" + uncommitted changes" if code["dirty"] else "")
        lines.append(f"Code:     {state}  [{code['status']}]")
        lines += [f"            {f}" for f in code["files"][:20]]
    else:
        lines.append("Code:     not a git checkout  [unavailable]")
    if manifest.get("plan"):
        lines.append(f"Plan:     {manifest['plan']['path']}  [{manifest['plan']['status']}]")
    counts = {o: sum(t["outcome"] == o for t in tests) for o in ("passed", "failed", "skipped")}
    lines.append("Tests:    " + ", ".join(f"{n} {o}" for o, n in counts.items()))
    by_test: dict[str, list[dict]] = {}
    for item in manifest["evidence"]:
        by_test.setdefault(item["test"], []).append(item)
    for case in failed:
        where = f"{case['file']}:{case['line']}" if case["file"] and case["line"] else case["file"] or "?"
        lines.append(f"  FAIL {where}  {case['id']}")
        if case["message"]:
            lines.append(f"       {case['message'].splitlines()[0][:160]}")
        lines += [f"       {i['kind']}: {i['stored'] or i['source']}  [{i['status']}]"
                  for i in by_test.get(case["id"], [])]
    loose = [i for t, items in by_test.items() if t not in {c["id"] for c in failed} for i in items]
    if loose:
        lines.append("Evidence:")
        lines += [f"  {i['kind']}: {i['stored'] or i['source']}  [{i['status']}]" for i in loose]
    if manifest["omissions"]:
        lines.append("Omissions:")
        lines += [f"  - {o}" for o in manifest["omissions"]]
    return "\n".join(lines)


def _emit(args, manifest: dict) -> None:
    print(json.dumps(manifest, indent=2) if getattr(args, "json", False) else _render(manifest))


def cmd_evidence(args) -> int:
    action = args.evidence_action
    if action == "list":
        rows = []
        for path in sorted(_store().glob("*.json")) if _store().is_dir() else []:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            rows.append({"name": data["name"], "captured_at": data["captured_at"],
                         "failed": sum(t["outcome"] == "failed" for t in data["tests"]),
                         "project": data["project"]})
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for row in rows or [None]:
                print("No evidence captured in this profile." if row is None else
                      f"{row['name']}  {time.strftime('%Y-%m-%d %H:%M', time.localtime(row['captured_at']))}"
                      f"  {row['failed']} failing  {row['project']}")
        return EXIT_OK
    if action == "show":
        manifest = load(args.name)
        if manifest is None:
            print(f"No evidence named {args.name!r} in this profile. See: hermes evidence list",
                  file=sys.stderr)
            return EXIT_NOT_FOUND
        _emit(args, recheck(manifest))
        return EXIT_OK
    from xml.etree.ElementTree import ParseError

    from defusedxml.common import DefusedXmlException

    try:
        manifest = capture(Path(args.project or "."), name=args.name or "", plan=args.plan,
                           junit=args.junit or [], screenshots=args.screenshot or [],
                           videos=args.video or [], expect=args.expect or [])
    except (ValueError, OSError) as exc:
        print(f"hermes evidence capture: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except (ParseError, DefusedXmlException) as exc:
        print(f"hermes evidence capture: cannot read test report: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    _emit(args, recheck(manifest))
    return EXIT_OK
