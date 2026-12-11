# Brief for catalogue writers

You write ONE Markdown file: the catalogue of conversion routines for one **area** of Hermes data,
across the whole release chain. Research only, no code. The routines of the upgrade tool are
implemented from your file, so it must be exact and verified against the code at the tags.

## Setting

`upgrade-tool/` is a standalone data-upgrade tool with one migration per consecutive pair of the
release chain. The chain is in DATA order (`upgrade-tool/src/hermes_upgrade/__init__.py`,
`RELEASES`: 33 releases, 0.20.0 to 1.0.2, with 0.22.2 before 0.22.1). The git tag of a release is in
`_DATED_TAGS` there, else `v<release>`.

Read completely before anything else:

1. `upgrade-tool/docs/DESIGN.md`: section 1 rule 6, section 3 (the `routines/` package), section 5
   (step rules 1 to 7, verification), section 6 (markers, levels).
2. `upgrade-tool/src/hermes_upgrade/engine/api.py`.
3. `upgrade-tool/docs/research/SPEC-BRIEF.md` (what the per-pair specs contain and how a
   conversion is defined).

Then use `upgrade-tool/docs/research/INDEX.md`: a line-numbered map of all per-pair specs
(about 2 MB together: never read them all). Search the index for your area's terms, then read the
indexed line ranges of the specs. The specs are leads written by different researchers with
different names for the same routine and with gaps: specs for pairs 0.22.0 to 0.23.4 predate the
brief (their section 3 mixes introduced and carried work; they have no "dropped or narrowed" list
and no execution order). **The code at the tags is the truth.** For every routine, establish its
history yourself across all 33 tags:

```
for t in <tags in chain order>; do git show $t:<path> | sed -n '/def <function>/,/^def /p' | sha256sum; done
git log --oneline --follow <tagA>..<tagB> -- <path>      # when a hash changes
git grep -n '<function or key>' <tag> -- '*.py' ':!tests'    # when a file moved
```

A change of hash between two consecutive releases is a variant boundary only if behaviour on
persisted data changed (not a rename, comment, logging or refactor): read the diff and decide.
A routine that disappears is "dropped"; one that accepts fewer inputs is "narrowed".

Hard rules: read-only git (nothing that changes the working tree, index, branches, stash or
worktrees). Do not run Hermes. Never open or list the real `~/.hermes`. No network. Do not commit.
Other subagents work in the same checkout: the ONLY file you create or modify is the one named in
your goal. Write UNKNOWN where you could not establish something; never guess.

## What a routine is

One conversion of one datum (DESIGN rule 6): any routine that rewrites persisted data from an older
representation into the current one, whatever triggers it. One catalogue routine = one unit a
migration lists as a step: it has one `needed` predicate and one completion condition. Split a
Hermes function that performs several independent conversions; merge helper functions that only
make sense together. A numbered ladder rung is one routine. Declarative reconciliation of a store
(columns, indexes, triggers Hermes adds at open) is ONE routine per store with one variant per
release whose declared schema differs: its variant lists exactly the objects that release adds.

A routine belongs to migration FROM → TO when Hermes TO performs it (introduced at TO, or carried by
TO). It is absent from migrations whose TO no longer carries it.

## Required structure of your file

`# Catalogue: <area>`

`## 1. Data in this area`: every store, file or directory of the area: home-relative path, scope
(root | each-home), the release it first appears in, the release it stops being used (if any), and
for a family of files (per-board stores, per-session files) how its members are enumerated.

`## 2. Floor`: for each datum, how to recognise the 0.20.0 shape and how to recognise a shape
older than 0.20.0 (the tool refuses those unless forced), with `v2026.8.3:path:line`.

`## 3. Routines`: one subsection per routine, in the order Hermes 1.0.2 runs them (routines
dropped earlier go where their last release ran them):

```
### <routine-id>            kebab-case, <datum>-<change>, unique in the catalogue
- datum / scope:            home-relative path (or family pattern) / root | each-home
- trigger:                  update tail | open of <store> | start of <surface> | progressive | every load
- introduced:               <release>, or "before 0.20.0"
- last carried:             <release> (1.0.2 if still performed); if dropped or narrowed: what the
                            next release does when it meets the old shape
- needed:                   precise, cheap, read-only predicate on the datum: true exactly while
                            this routine has work, false once done and on every later shape
- completion marker:        what Hermes persists when done (the tool must leave the same)
- variants:                 table, one row per span of releases with identical behaviour:
                            | first release | last release | behaviour in this span (delta to the previous row) | source `tag:path:first-last` at the first release |
- algorithm:                numbered pseudo-code of the NEWEST variant, faithful to Hermes: order,
                            defaults, NULL handling, edge cases, what Hermes tolerates or skips, exact
                            SQL/DDL/key names (quote short ones; long ones by pointer), what to strip
                            when copying (logging, locks, config lookups). For older variants: only
                            the differences.
- order:                    routines that must run before / after this one, and why
- stopped-means-stale:      locks, leases or liveness checks the routine consults and how the tool
                            treats them (DESIGN step rule 6); "none" if none
- never-guess:              inputs not present in the installation (env, live process, plugin,
                            network) and what the tool does for affected rows (DESIGN step rule 7)
- non-determinism:          clock, random ids, hostname, platform in the output; how a test compares
- markers:                  read-only facts proving this datum is at release R or later (per variant)
- absorbs:                  every spec entry this routine covers, as `<spec file>:L<line>`
- verified:                 the commands or hash comparison that established the variant boundaries
- fixtures:                 minimal input per variant (DDL pointer, sample rows/files with the edge
                            cases) and the exact expected result
```

`## 4. Order within the area`: one total order of all routine ids valid at 1.0.2, grouped by
trigger, plus any release where the order differed.

`## 5. Membership table`: a table with one row per routine and one column per migration target
(32 columns in chain order, headed by the target release); the cell holds the variant's first
release (for example `0.21.4`) when that migration performs the routine, else is empty.

`## 6. Left to Hermes`: every data-touching routine of the area that is NOT a conversion
(recovery, in-flight reconciliation, retention, opt-in, needs network/plugins/release files,
derived/runtime data). For each: class; what it does; does it still exist at 1.0.2
(`v1.0.2:path:line`); does it still accept the oldest shape the tool can leave behind after a
full upgrade from 0.20.0; does any routine in section 3 or any surface at 1.0.2 fail or misbehave
when it has NOT run. Verdict: `leave` | `pull in` (then it must also appear in section 3) |
`notice` (owed work the tool reports: give the kind and message).

`## 7. Capabilities and engine gaps`: SQLite features needed (JSON functions, FTS5, trigram,
writable_schema), filesystem operations the HomeView cannot express, and anything in DESIGN.md
or api.py that blocks a routine.

`## 8. Unknowns`: everything you could not establish.

Every factual claim needs a `tag:path:line` pointer or the git command that shows it. Dense and
precise; no introductions.

## Final reply (plain text)

File path; line count; number of routines; the routine ids with their introduced and last-carried
releases; the section 6 verdict counts (leave / pull in / notice) naming every `pull in`; engine
gaps; the UNKNOWN list.
