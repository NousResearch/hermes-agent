# Brief for migration spec writers

You write ONE Markdown file: the migration spec for one pair FROM → TO of the release chain (and one
scope: all data, SQLite stores only, or everything except SQLite stores). Research only, no code.

## Setting

`upgrade-tool/` is a standalone data-upgrade tool with one migration per consecutive pair of the
release chain. The chain is in DATA order (`upgrade-tool/src/hermes_upgrade/__init__.py`,
`RELEASES`); the git tag of a release is in `_DATED_TAGS` there, else `v<release>`.

Read completely before anything else:

1. `upgrade-tool/docs/DESIGN.md`, especially section 1 rule 6 and section 5 "Rules for steps".
2. `upgrade-tool/src/hermes_upgrade/engine/api.py` (what a Step, Marker and HomeView can do).
3. In `upgrade-tool/docs/research/`: `inventory-stores.md`, `inventory-files.md`,
   `inventory-lifecycle.md`. They cover 0.22.0 onward and are a map, not the truth: find the rows
   for your pair and the owner files of each datum at your tags (owner files move between
   releases), then verify against the code at the tags. For a pair before 0.22.0 locate the owner
   files yourself (`git grep` at your tags for `CREATE TABLE`, `_config_version`, `SCHEMA_VERSION`,
   `.db`, `.json`).

## Scope rule (DESIGN rule 6)

Migration FROM → TO leaves every home as if Hermes TO had run over it until no conversion had work
left: update tail finished, every store opened, every surface started (gateway, cron ticker,
CLI/TUI session, dashboard and desktop backend), every background backfill run to completion.
Nothing is left for Hermes to finish.

A **conversion** is any routine that rewrites persisted data from an older representation into the
current one, whatever triggers it (update tail, first open of a store, first start of a surface, a
timer, every load) and however often Hermes re-checks whether it has work. Schema ladders,
declarative column reconciliation, table rebuilds, backfills, index rebuilds, config migrations,
file moves and renames, and load-time normalisation of legacy shapes are all conversions.

**Not conversions** (never steps; list them in section 7): crash and corruption recovery;
reconciliation of in-flight work (deliveries, leases, receipts, interrupted runs); retention and
pruning; opt-in maintenance the user must request; anything that needs the network, plugins or
TO's bundled files; derived, runtime or install data (caches, pid files, virtualenvs).

The tool keeps one catalogue of conversions, each written once with one variant per span of
releases over which Hermes's implementation is unchanged. Your spec feeds it with four lists for
your pair: conversions TO **introduced** (section 3, full detail), carried conversions whose code
**changed** (section 4, enough detail to write the new variant), conversions FROM performed that TO
**dropped or narrowed** (section 5), and TO's complete **execution order** (section 6).

## How to work

Read code AT THE TAGS with read-only git: `git diff --stat FROM TO -- <paths>`,
`git diff FROM TO -- <path>`, `git show <tag>:<path>`, `git grep -n <pattern> <tag> -- <paths>`,
`git log --oneline FROM..TO -- <path>`, `git diff -M --stat` to find renames. For a large diff do
not read every line: diff the DDL strings, the schema, migration and backfill functions, the config
migration ladder and defaults, and every function the inventories name. Then sweep the whole diff
for data effects the inventories missed:

```
git diff FROM TO --stat -- '*.py' ':!tests' ':!apps/docs'
git diff FROM TO -- '*.py' ':!tests' | grep -nE '^[+-].*(CREATE (TABLE|INDEX|TRIGGER|VIRTUAL)|ALTER TABLE|ADD COLUMN|user_version|schema_version|_config_version|_migrate|backfill|legacy|state_meta|\.json[\x27"]|\.db[\x27"]|save_env_value|rename\(|unlink\()' | head -600
```

Look at removed lines as closely as added ones: a deleted migration function or a narrowed
predicate is a section 5 finding. Remember unversioned changes: a column added to the DDL is added
to existing stores at open, new `CREATE ... IF NOT EXISTS` objects, table rebuilds, new meta keys.

Hard rules: no git command that changes the working tree, index, branches, stash or worktrees. Do
not run Hermes. Never open or list the real `~/.hermes`. No network. Do not commit. Other
subagents work in the same checkout: the ONLY file you create or modify is the one named in your
goal. Write UNKNOWN where you could not establish something; never guess.

## Required structure (exactly these headings)

`# Migration FROM -> TO (scope)`

`## 1. Verdict`: step ids introduced; names of changed and of dropped conversions; whether the
pair introduces nothing. Confidence and what it rests on. For a small pair a table commit → data
effect.

`## 2. Source and target shapes`: for every datum a section 3 or 4 entry touches: its shape at
FROM and at TO (schema version or stamp; the exact added, removed or renamed tables, columns,
indexes, triggers, keys, files) with `tag:path:line` on both sides. For each store: whether TO's
open path is a versioned ladder, declarative reconciliation, or both, and the exact version or
stamp values at FROM and TO.

`## 3. Conversions introduced`: one subsection per conversion TO introduced, each with:
- `id` (kebab-case, naming the datum and the change), `scope` (root | each-home), `title`
  (progress text), `datum` (home-relative path), other paths touched;
- `kind`: update-tail | open-time | surface-start (which surface) | progressive | every-load;
- `needed`: precise, cheap, read-only predicate, true exactly while this conversion has work on
  the datum, false once done and on every later release's shape (name any later change that could
  confuse it and how to tell them apart);
- `apply`: numbered pseudo-code faithful to TO, including ordering, defaults, NULL handling, edge
  cases and what TO tolerates or skips; exact SQL, DDL and key names (quote short ones; for long
  ones give `tag:path:first-last` to copy); source pointers for every function to copy and what to
  strip; for a progressive conversion the whole loop to completion and its termination condition;
- the completion marker TO persists (the tool must leave the same one);
- `verify` checks.
Only objects TO creates unconditionally when it opens the store belong here; say so when a table
or column is created lazily on first use of a feature.

`## 4. Carried conversions whose code changed`: for each conversion that existed at FROM and
whose implementation differs at TO: its name, datum, completion marker, exactly what changed
(algorithm, inputs accepted, columns, marker, order), `tag:path:line` on both sides, and whether
data converted by FROM's version needs re-conversion by TO's. Write "none" if none.

`## 5. Conversions dropped or narrowed`: every conversion FROM performed that TO no longer
performs, or performs for fewer input shapes (a removed ladder rung, a deleted legacy reader, a
raised minimum version, a refusal added for old shapes). For each: what FROM did, what TO does
when it meets the old shape (ignores it, refuses to start, corrupts it, deletes it), pointers on
both sides. Write "none" if none. This section decides whether old data can be lost; be thorough.

`## 6. TO's execution order`: every conversion TO performs, introduced and carried, one line
each (name, datum, completion marker, `TO-tag:path:line` of the call site), grouped by trigger
(update tail; open of each store; start of each surface; background) in the order TO runs them.
Mark each line `new`, `changed` or `unchanged` (for `unchanged`, the function is identical between
FROM and TO: say how you checked).

`## 7. Not conversions`: every other data-touching routine that changed or appeared in this
pair, one line each with its class (recovery | in-flight reconciliation | retention | opt-in |
needs network/plugins/release files: say what the tool should report as owed | derived/runtime/
install data) and a pointer. For each one that TO relies on having old-shaped input converted
first, say so.

`## 8. Markers`: cheap read-only facts proving a datum was written by TO or later (id, scope,
datum, predicate), flagging lazily written ones; "none" if FROM and TO are indistinguishable.

`## 9. Non-deterministic or environment-dependent output` of the conversions (clock, randomness,
hostname, pid, platform, env, installed plugins): how the tool should produce it and how a test
should compare it.

`## 10. Test fixtures`: for each section 3 and 4 entry, the minimal FROM-shaped input to build by
hand (DDL via `FROM-tag:path:lines`, sample rows or files covering the edge cases) and the exact
expected TO-shaped result; what a golden-home comparison should ignore.

`## 11. Unknowns and risks`: everything you could not establish; anything DESIGN.md or api.py
cannot express.

Every factual claim needs a `tag:path:line` pointer or the git command that shows it. Dense and
precise; no introductions.

## Final reply (plain text)

File path, line count, the section 3 ids, the section 4 names, the section 5 names, the count of
section 6 lines, and the UNKNOWN list.
