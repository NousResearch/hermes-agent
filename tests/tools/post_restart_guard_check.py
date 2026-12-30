"""Post-restart proof for the skill write-path guards restored in 3b417076ea8 / 6343155a73e / 65cf0153637.

Run it in a FRESH process:  venv/Scripts/python.exe tests/tools/post_restart_guard_check.py

WHAT IT PROVES, and what it deliberately does not. A tool module is imported once per process, so the
guard binds processes started AFTER the module changed. A fresh interpreter reading this file's module
from disk therefore proves the DISK carries the guard and that a new process enforces it - which is
exactly the condition a restart creates. It CANNOT prove the process that spawned it is patched, and
it must not be read that way: the gateway that has been running since before the patch still holds the
old module, and only a restart changes that.

The second half is the one that matters. "The function imports and returns the right thing" is a
statement about an import; "a write the old process allowed is now refused" is a statement about the
write path. Both are checked here, the second by driving the real `_guarded_write` against a real
over-ceiling file on disk.
"""
import os
import sys
import tempfile
import pathlib

sys.path.insert(0, os.getcwd())

FAILURES = []


def check(label, ok, detail=""):
    tail = f"  {detail}" if detail else ""
    print(f"  {'PASS' if ok else 'FAIL'} {label}{tail}")
    if not ok:
        FAILURES.append(label)


print("=== 1. the module on disk carries the restored guards")
import tools.skill_manager_tool as S
import tools.skill_linter as L

check("_skill_md_ceiling_error defined", hasattr(S, "_skill_md_ceiling_error"))
check("_index_reference defined", hasattr(S, "_index_reference"))
check("MAX_SKILL_MD_BYTES == 95_000", getattr(S, "MAX_SKILL_MD_BYTES", None) == 95_000,
      f"got {getattr(S, 'MAX_SKILL_MD_BYTES', None)!r}")
check("linter hard ceiling == 95_000", getattr(L, "_BODY_HARD_CEILING_CHARS", None) == 95_000)
_linter_src = pathlib.Path(L.__file__).read_text(encoding="utf-8")
check("linter declares reference-not-indexed", "reference-not-indexed" in _linter_src)

print()
print("=== 2. the ratchet's five arms (a guard that only ever allows is not a guard)")
f = S._skill_md_ceiling_error
arms = [
    ("CREATE  (None -> 100_000) is ALLOWED", (None, 100_000), True),
    ("empty file (0 -> 100_000) is REFUSED", (0, 100_000), False),
    ("growth over cap (96k -> 97k) is REFUSED", (96_000, 97_000), False),
    ("shrink while over (97k -> 96k) is ALLOWED", (97_000, 96_000), True),
    ("under cap (50k -> 60k) is ALLOWED", (50_000, 60_000), True),
]
for label, args, expect_allowed in arms:
    allowed = f(*args) is None
    got = "" if allowed == expect_allowed else f"got {'ALLOW' if allowed else 'REFUSE'}"
    check(label, allowed == expect_allowed, got)

print()
print("=== 3. the WRITE PATH refuses it - not the predicate in isolation")
with tempfile.TemporaryDirectory() as td:
    skill_dir = pathlib.Path(td) / "postrestart-probe"
    skill_dir.mkdir()
    target = skill_dir / "SKILL.md"
    # an existing, over-ceiling body: 96,000 bytes
    target.write_bytes(b"x" * 96_000)
    before = target.stat().st_size

    err = S._guarded_write("postrestart-probe", skill_dir, target, "edit", "SKILL.md", "y" * 97_000)
    refused_growth = err is not None
    check("_guarded_write REFUSES growth of an over-ceiling SKILL.md", refused_growth,
          "" if refused_growth else "the write was ALLOWED - the guard did not bind this path")
    if refused_growth:
        print(f"       refusal: {str(err)[:96]}")
    check("the refusal left the file untouched", target.stat().st_size == before)

    err2 = S._guarded_write("postrestart-probe", skill_dir, target, "edit", "SKILL.md", "z" * 10_000)
    detail = "" if err2 is None else f"refused: {str(err2)[:72]}"
    check("_guarded_write ALLOWS a shrink while still over", err2 is None, detail)

print()
print("=== verdict")
if FAILURES:
    print(f"  {len(FAILURES)} FAILED: {', '.join(FAILURES)}")
    print("  The guard is NOT in force on this disk. Do not report the restart as activating it.")
    sys.exit(1)
print("  ALL PASS - a fresh process on this disk enforces the guards.")
print("  This proves the DISK and a NEW process. It does NOT prove the gateway is patched:")
print("  this script passes identically BEFORE and AFTER a restart, because it always spawns a")
print("  new interpreter. Re-running it post-restart answers nothing the restart changed.")
print()
print("  THE DISCRIMINATOR is a write driven BY THE GATEWAY, which is a tool call and not a script.")
print("  The agent's skill_manage is SERVED BY the gateway process, so its verdict reflects the")
print("  module that process holds:")
print("    1. create a skill whose SKILL.md is ~96,000 bytes   - ALWAYS allowed (create has no prior")
print("       file, and MAX_SKILL_CONTENT_CHARS bounds it at 100,000)")
print("    2. attempt to EDIT that same skill to ~97,000 bytes")
print("         REFUSED  -> the gateway holds the patched module: the restart took effect")
print("         ALLOWED  -> the gateway is still running pre-patch code; the restart did not take")
print("  Step 2 is the only observation that distinguishes the two states. Delete the fixture after.")
