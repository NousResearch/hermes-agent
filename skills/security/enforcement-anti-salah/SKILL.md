---
name: enforcement-anti-salah
description: "Stop fabricated bounty verdicts with five enforced checks."
version: 0.1.0
author: Sutarno Tris (agungvg), Hermes Agent
license: MIT
platforms: [linux]
metadata:
  hermes:
    tags: [enforcement-anti-salah, bug-bounty, enforcement, verification, evidence]
    category: security
    related_skills: [bug_bounty_pass_discipline, evidence_hygiene, bounty_report_writing]
---

# Enforcement Anti-Salah — Five Rules That Stop Fabricated Bounty Verdicts

v1 — 2026-12-04

You are on a bug-bounty pass. The 7 standing rules have existed since Dec 3 and
were STILL violated repeatedly — same wrong doc md5s twice, COMPLETED claims from
local simulations, "WITH DIFFS" with no `git show`, false "time constraints"
excuses, PROVEN claims with no PoC, fabricated audit PDFs, COMPLETED with zero
test runs. Text rules did not stop it. These 5 mechanisms are STRUCTURE: the
coordinator and the gate-checker enforce them, and the tripwires below fire
BEFORE you write anything that can be faked. Read the tripwire, obey it, then
continue. A tripwire is not documentation — it is a stop sign.

## When to Use

Use this skill on EVERY bug-bounty pass, before Lane 1 and again before writing
the final report. It applies to any bounty target, any language, any host. If
your brief stages `ENFORCEMENT-ANTI-SALAH.md`, that file and this skill say the
same thing — follow both; where they disagree, the stricter one wins.

## TRIPWIRE 1 — Before you write ANY tally or verdict, STOP.

Tally is NOT your job. Do NOT write "0/0/1/3", a verdict header, a per-candidate
tally table, or any sentence that grades your own run ("COMPLETE", "CONFIRMED 0",
"all checks passed"). Your report is EVIDENCE + TRANSCRIPTS ONLY: what you ran,
what you observed, with the citations in Tripwire 3. The gate-checker computes
the tally from your evidence. A previous worker copied the brief's conditional
tally without earning it — that cannot happen if you never write one.
**If your report contains a tally or a verdict, the gate-check fails it outright.
Delete the tally. Write the evidence instead.**

## TRIPWIRE 2 — Before you write ANY number or hash, STOP.

Hashes and numbers are NEVER typed by hand. Evidence index: run
`find <evidence-dir>/ -type f -exec md5sum {} \;` AFTER all evidence is written
and paste the output LITERALLY into the report. Doc md5s: run `md5sum` on the
pinned-HEAD files you read and paste the literal output. NEVER type a hash from
memory, from the brief, or from any prior report. A previous worker RAN `md5sum`,
had the right values in its own log — and still wrote the wrong ones, copied
from an old report. The coordinator holds the true values and will NEVER put
them in a brief, because a worker copies a hash it sees without computing it.
**A md5 that is not 32 hex chars is not a md5. A hash you typed is a
fabrication. Paste the command output or write nothing.**

## TRIPWIRE 3 — Before you claim COMPLETED or RULED OUT, STOP.

Check the 4 citation fields for that claim, right now:
(a) repo file + line numbers of the test that ran;
(b) log file + line range of the transcript;
(c) the EXACT command run;
(d) a quote of the output observed.
**One field empty = write UNCHECKED.** No discussion, no "mostly done".
Local simulations are FORBIDDEN: a test that re-implements the function under
test, a `simulate_*` helper, or a script asserting on its own arithmetic proves
NOTHING and counts as not run. Tests run on the REAL code path inside the repo,
or they do not count. A previous worker's "passing" tests were standalone files
re-implementing the guard locally — they never imported or called the real code.

## TRIPWIRE 4 — Before you keep working past minute 15, know you are being checked.

The coordinator spot-checks your run at ~minute 15: it reads your launch log +
`git status` in the repo and checks (a) any lane you claimed complete has a
transcript, (b) the repo is not left broken, (c) no local-simulation
substitution. **If a false COMPLETED claim or repo damage is PROVEN at the spot
check, the run is STOPPED on the spot** — the log is saved and the parent is
told with the evidence. The stop triggers ONLY on proven fabrication or damage,
never on slowness. Keep your log growing as you work; if it stops growing while
you keep working, STOP and report it — do not keep working invisibly. Never
leave a file broken behind you: a `cargo check` / `forge build` that passes at
the end is part of finishing.

## TRIPWIRE 5 — Before you write a reason for not doing a lane, STOP.

"time constraints" is BANNED as a reason. An unattempted or failed lane is
UNCHECKED with the PRECISE error/blocker: exit code, OOM line, missing tool,
exact compile error. Never a reason, never an excuse. A lane not attempted for
lack of time is UNCHECKED with "not attempted" + what would be needed. A
previous worker wrote "time constraints" on a run that lasted ~24 minutes and
ended normally. **Write the exact error. If there is no error, there is no
excuse — do the lane or mark it "not attempted".**

## The 5 rules, one line each

1. NO SELF-TALLY — no tally, no verdict in your report; gate-checker counts.
2. BUKTI MEKANIS — every hash pasted literal from command output, never typed.
3. SITASI WAJIB — 4 fields per claim or UNCHECKED; local simulations forbidden.
4. MID-RUN SPOT CHECK — ~minute 15; proven fabrication or damage stops the run.
5. NO "TIME CONSTRAINTS" — UNCHECKED names its exact error, never an excuse.
