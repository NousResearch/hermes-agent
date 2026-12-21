# Writing a pass

A pass is one engine `Step`: what one release does to one datum in one go. A slot is one
position in its sequence, written `routine` or `routine/phase`. A variant implements one
catalogue membership cell, identified by the **first release of that implementation**, not
necessarily the migration target. Read `DESIGN.md` §§1, 5, 6 before changing data.

## 1. Find the work before writing code

From `upgrade-tool/`:

```sh
python3 docs/catalogue/check_passes.py --target 0.23.1
uv run python -c 'from hermes_upgrade.passes.plan import PLANS; print(*PLANS["0.23.1"]["state-open"], sep="\n")'
```

Read `catalogue/PASSES.md` §§1–4 and 6 for scope, order, notices and secondary outputs.
Read the floor, entry, damage rules and ordering in each slot's area catalogue. Read
`catalogue/FRESH.md` for creation conditions and `catalogue/WRITERS.md` for file bytes and modes.
Use `RELEASES` in data order, not version sorting. Check every target that shares the cell.
For example `messages-uid-backfill` at 0.23.1 uses `since_0_22_3.py`, after `state-rung-33`
and before `state-version-advance`. Do not dispatch on `target >= since`.

Follow the actual writer and its callees using `git show v0.23.1:hermes_state_schema.py`
and `git grep` at the tag (use `_DATED_TAGS` through 0.21.5). Never run or import Hermes.
The tagged code wins over prose. Report disagreements with tag, path, lines and a proposed
correction. Do not silently reorder the generated plan or invent a new membership cell.

## 2. Add files, not registry edits

Use underscores for hyphens and dots in module names. The layout is always:

```
src/hermes_upgrade/
  passes/state_open.py                     BINDING, VARIANTS, optional HOLDS and NOTICES
  passes/state_open_memory.py              Memory, State, shared pass-local helpers
  routines/messages_uid_backfill/
    __init__.py                            VARIANTS in data order, optional __all__
    since_0_22_3.py                        one variant
 tests/routines/messages_uid_backfill/     minimal fixtures
 tests/passes/state_open/                  interactions and engine tests
```

`passes/api.py` defines the contracts. `passes/plan.py` is generated from the catalogue by
`docs/catalogue/gen_plan.py`, including literal imports in `LOAD`. Do not edit the manifest,
registry, migration packages or another author's files. The pass exports a tuple combining
its routine packages' `VARIANTS`. Import only these packages' `VARIANTS` and names explicitly
exported in `__all__`, never a `since_*.py` module from a pass. Put typed shared state and
helpers in `passes/<pass_id>_memory.py`, not in a sibling routine's private implementation.
Importing a module must not read an installation or sample the machine.

Missing modules are unimplemented; errors in present modules propagate. Registration checks
ownership, types, callables and exact phases, but cannot detect a registered no-op. As soon as
all slots of a bound pass are registered at a target, registration validates the binding there,
including each later target that carries an earlier variant. An invalid binding fails the build
with the pass and target, before detection or execution. Only behavioural tests and review
certify the pass. `Registry.steps(target)`
is strict for bound passes. `Registry.complete_steps(target)` (module-level `registry.steps`)
and `Registry.holds(target)` publish only whole passes. `coverage()` counts available slots
even for incomplete passes. Registration is not evidence that a target works: test every
newly complete target. `registry.migration(source, target)` builds the executable passes with
holds and notices. Migration packages use `holds(target)` and `notices(target)` alongside
`steps(target)` and `markers(target)`.

### Notices

If `catalogue/PASSES.md` §4 assigns a notice to your pass, export a mapping from its ID to
`NoticePredicate(applies=check_home)` or `NoticePredicate(entries=check_members)` from
`passes.api`. Supply exactly one callable. `applies(home: HomeView) -> bool` selects a home.
`entries(ctx: StepContext) -> Iterable[str]` yields canonical member keys, once per physical finding;
keys are used only to deduplicate within the current notice/home, never printed. The framework uses
engine `Notice.entries` for the member form and attaches the exact catalogue kind and text; do not
supply an engine `Notice`, message, or kind. The scope comes from the pass. Callbacks see a read-only
view of the data after steps (or current data when evaluated separately). Test persisted unresolved
evidence directly, not whether `apply` ran: the callback runs even if the member or whole step was
skipped. A notice in its data-order span is wired when its pass is complete at the target, or when
the target has no sequence and the pass is complete elsewhere. Coverage reports predicates present
or missing for every in-span ID, separately from executable step coverage.

## 3. Implement a variant

Name its three input classes in the catalogue: installation data, tagged constants or inert
tables, and the precise machine facts the release uses. Nothing else is an input. Where a
fact is missing, report the gap rather than reconstruct a launch. Copy only the smallest
necessary unit (e.g. DDL, predicate, constant). Immediately above each copy use:

```
# Copied from hermes-agent <tag> <path>:<first>-<last>; changes: <what was cut or rewritten>
```

Give complete ranges, including indirect predicates. List every semantic change: removed
lock deletion, changed guards or exception boundaries, not just formatting. Every routine
function needs the comment directly above it or its decorators, or `# Original: <reason>`
for original code. Keep one canonical `Copied from` line (one contiguous range) immediately
above the definition or its decorators so the structural test can find it. Put supplemental
sources and ranges in adjacent comment lines above it. The test checks presence, not attribution.

Literal released behaviour is the default. Do not repair earlier than the release, add
conservative checks of your own, or substitute a different opener. Only a catalogue damage
rule can override it. Declare each override on the variant as
`deviations=(Deviation(id, what, why, catalogue_ref), ...)`, add a behavioural test and
report conflicts for a ruling. Review `python -m hermes_upgrade.passes --deviations`.
Modernise for Python 3.14 without changing stored SQL text, serializer behaviour or ordering.
A moved function alone does not justify another variant. Example package registration:

```python
from hermes_upgrade.passes.api import Variant
from . import since_0_22_3 as uid

VARIANTS = (Variant(uid.ROUTINE, uid.SINCE, uid.pending, run=uid.run, publishes=True),)
```

In the variant module define `ROUTINE`, `SINCE`, `pending(db: Connection, state: State) -> bool`
and `run(db: Connection, state: State) -> None` (substitute the actual work type). `State`
is `PassState[Memory]`. `state.extra` is fresh per member open; probes and writes do not share
it. Use it for the original version or a collision flag. For one scan instant or other state
that the release keeps through a whole invocation, add
`Binding(..., invocation=make_invocation)` with `make_invocation(ctx, member, machine) -> object`.
The factory is read-only. Each `needed` member probe gets a separate value; `apply` creates one
value per member before its initial probe and shares it as `state.invocation` with that probe,
all writable rounds and their post-round probes. For example, return `machine.now()` once from
this factory for a tagged single scan instant. With no factory `state.invocation` is `None`.

- `pending` is cheap and read-only. Missing structures are inputs, not exceptions. Answer for
  the data before any slot runs. Never rely on another predicate executing first.
- Supply exactly one `run` or `phases={"base": run_base, ...}`. For phases give one predicate
  covering every phase or a mapping with exactly the same keys. `needed` checks for **any**
  pending member; a member probe evaluates all its slot predicates. On apply the framework calls
  the whole sequence in plan order, not just the slots whose probes returned true. Each action
  checks current work again. An earlier slot may have supplied a missing column or removed the
  need for work.
- `convergence="standalone"` (default): alone, including all its phases, the variant settles;
  the next probe is false and rerunning changes nothing. For `convergence="coordinated"`,
  give `requires=("state-version-advance",)` or other exact later slot names. The registry
  checks presence after the variant's first occurrence in every containing sequence. Test the
  actual group: e.g. attempt title index, repair duplicates, retry. Never fake the stamp.
- Set `publishes=True` for a version, layout or done gate. This applies to every phase, not
  just the last statement. Validate damage before dependent publishers; a hold is not retroactive.
- Drain resumable work to the tagged done condition, even if the running release would yield
  or continue in the background. Preserve real cursors; detect stalls. Never run an unrelated
  optional optimizer. Use the catalogue's damage rule, not an infinite retry or a guessed zero.
- After a successful round the framework probes again and repeats the whole open with fresh
  memory and transaction groups, up to **four rounds**. Stale inline FTS recovery can leave
  trigram creation for the next ordinary open. A changed pending list or SQLite change count
  or schema cookie signals progress. For other work supply `Binding.progress_key(work)` returning
  an immutable, cheap before/after value if the same slots can make partial progress. Stalls
  and the cap produce damaged debt naming pending slots. Holds and stops prevent reopens.
  Reopens reuse the member's original progress interval; never count a member twice.

## 4. Bind the pass

`BINDING = Binding(open_work, members=_members, writes=_writes, groups=GROUPS, weights=_weights)`
shows the state-open layout. Omit optional callbacks you do not need.

1. `members(ctx)` yields `Member(home, key)` using detection's relative path or `path#member`
   spelling. Required for trees and families; fixed data default to `ctx.home` and the plan key.
   Use `HomeView` only. Detection owns levels: the framework vetoes held homes and later primary
   data even with secondary writes, and checks each member. Do not duplicate detection with
   column fingerprints. For a fixed component pass with no `members` callback, set
   `Binding(..., evidence_key="state.db:delivery_obligations")`. For an enumerated placement,
   yield `Member(home, path, evidence_key=f"{path}:hosted_rooms")` for independent authority DDL.
   Use `path#<room-id>` for independently dated projections, not for authority DDL. Keep the
   physical path in `Member.key`; a later supported session level does not block a component, and
   an absent component supplies no level. A detected below-floor or too-new physical file still
   blocks the component. Omit `evidence_key` for the existing path-level rule.
   `Binding.admit(work, state)` may enforce a supported ladder (25–33)
   from the same probe, not heuristic identity. A SQLite file at `state.db` without a version
   row takes the release's fresh branch, even with other tables; rebuilds preserve only the
   columns the release copies. The engine retains the original until `finalize`.
2. `writes(ctx, member)` yields every additional output as a `Member`, including other homes
   and side files such as `cache/schema_columns.json` on a cache miss. Enumerate read-only,
   before opening for write. A held or newer dependency vetoes the member and records owed work.
3. `@contextmanager open_work(ctx, member, write, machine)` yields `(work, Memory(...))`.
   With `write=False`, use readers only, including `home.store_reader(key)` and
   `home.read_prefix(key, 20)` for SQLite header bytes. Never read a whole store for its header.
   Use one inspection snapshot per predicate evaluation. Check the main, WAL and SHM modes
   with `home.info(..., follow_symlinks=False)`; test a sidecar-only change and a read budget.
   Represent absence explicitly; state-open uses a private empty in-memory reader. Do not stage
   or consume generators on probes. With `write=True`, yield one staged object to all slots;
   save only on successful exit. To distinguish an ordinary round from `state.stop`, use
   `Binding(..., save=save_round)` with `save_round(work, state, stopped: bool) -> None` and put
   the conditional publication there, not in the opener's teardown. The framework unwinds the
   active group and catches `StopMember`, calls `save_round` while the work is still open, then
   exits `open_work` normally; a stop does not reopen. For an unexpected error it skips the
   callback and exits `open_work` with the error. Without this callback the legacy context-exit
   behaviour is unchanged: a handled stop looks like a normal exit to `open_work`.
   The engine owns `home.store(key)` and its reader: do not close
   them, open original paths or manipulate live sidecars. `verify(ctx)` is an optional postcheck.
4. For SQLite declare `groups={target: (Group(first, last, mode, source), ...)}`. Inclusive
   spans of `routine[/phase]` must partition every complete sequence exactly in order. Cite
   `tag:path:line` at each boundary. `atomic` uses one `BEGIN IMMEDIATE` and commits on success;
   `autocommit` imposes no outer transaction. Declare `settings={target: Settings(True, source)}`
   for foreign keys ON. If `settings` is nonempty it must cover every complete target; omit it
   entirely to leave the connection defaults unchanged. `Group(..., settings=Settings(False, source))`
   requires target defaults, overrides outside
   the transaction and restores afterwards (usage rebuild). Mirror the tagged writer's
   individual DDL commits and UID chunk commits; never wrap the whole schema in one transaction.
   The engine, not SQLite, provides installation atomicity. State-open commits through `fts-stamp-layout/initial`
   before `messages-refusal-tail` (`v0.23.1:hermes_state_schema.py:986-994`). These are SQLite
   boundaries within a staged image, not the engine's installation commit.
5. Never issue transaction control or `executescript` in a routine. Use `sqlitex.statements`
   for scripts and `with sqlitex.savepoint(db):` only within one routine. Exceptions roll back
   the open atomic group and propagate. To undo just that group and continue after documented
   damage, call `state.hold(...)` then raise `RollbackGroup` (title retry). SQL rollback does not
   restore Python memory or files; keep those changes outside a failed group.
6. `weights(ctx, member)` returns nonnegative row counts keyed by slot name. These are frozen
   once for all eligible jobs before writes. UID and FTS use message counts; refusal uses
   sessions. Call `state.progress(done, total)` with `0 <= done <= total` and positive total.
   The framework scales into the slot's share, forwards only increases to `ctx.progress`, and
   completes each share on return. Unweighted slots contribute zero. Do not restart the bar.

For text use `lib.yamlio`, `lib.jsonio`, `lib.envfile` and the target's `lib.writers` recipe.
Check document kind and duplicate-key policy before treating YAML as a mapping. Preserve untouched
bytes. Use overlay copy/move methods, staged paths for file permissions and `home.chmod` for
mode-only changes. No subprocess, network, secrets service, live client or host PID probes.

## 5. Machine facts, creation and damage

`passes/machine.py` alone observes the host. `state.machine` is frozen: `family`, writers'
`platform`, aware UTC `now()`, `local_zone`, `new_uuid_hex()`, `new_uuid()`, `user_id` (UID or
SID), `hostname`, `mount_type(path)`, `sqlite_version`, `fts5`, `trigram`, `pid`. Use the
tool's SQLite library and installation mount, not the scratch mount or a conjectured old host.
Follow the release even for unreadable mount information; inherited WAL stays WAL. No direct
clock, environment, `/proc`, platform or randomness reads. Use the tagged generator where
specified (SQL `lower(hex(randomblob(16)))` is not a UUID). Inject `replace(BINDING, machine=fixed)`
with a fresh deterministic sequence per run. Windows-shaped tests on Linux are not Windows runs.

Absent, empty, unreadable and corrupt are different. Create only when `FRESH.md` and the
release's call path require it. Check generated values and their relationships: e.g. store UUID,
UTC creation time, generation token and derived application ID. Compare a removed-store run with
the target's fresh first stage, not just a fresh lineage upgraded from an existing database.

Read each `Damaged input (ID)` line. Choose the documented scope:

- **Repair/recreate** without reporting on success. Q01: move a headerless main and its sidecars
  to a collision-free backup in the overlay before creating fresh. Never discard an inaccessible
  original or restore an unverified replacement. Unresolved unreadable schemas are held; the
  tracer does not implement the release's full malformed-schema salvage machinery. A `Hold`
  callback cannot stage a repair. In particular `store()` can fail recovering the malformed WAL
  family before returning a connection and the API cannot detach an engine-owned store and reopen
  a verified replacement. Report that boundary explicitly rather than working around the overlay.
- **Continue after damage**: `state.hold("F04", "Unknown search object retained.")`
  calls `ctx.owe("damaged", ...)` once per ID per member and sets `state.held`. Remaining
  publishers are skipped automatically; safe independent work continues. Preserve unknown FTS
  objects (F04), interrupted frontiers and occupied rename targets (F06). Guard unsafe non-gate
  operations explicitly. Never catch arbitrary I/O failures as a bad cursor.
- **Stop this open**: `state.stop("S07", "Invalid UID cursor retained.")` records the same
  debt, rolls back the active group and skips *all* later slots for this member. Earlier
  commits remain; other members, passes and homes proceed. Trace the exception to the outer
  writer: if it escapes the open, stop; if caught and logged there, continue. Catch the exact
  class around the same statements. For a caught-and-ended conversion use
  `with state.suppressed(sqlite3.OperationalError, source="v0.23.1:hermes_state_schema.py:958-960"):`
  around just that release boundary. This does not return from or raise out of the action:
  statements after the context manager still run, unless the action explicitly returns as the
  release does. Later slots continue normally.
  The framework records the slot as ended for this member invocation and does not retry it on
  fixed-point reopens. A caught error is the release's normal path and is not reported by
  itself: only when such a slot is still pending at the end of the member's run (the release
  left that work undone too) the framework emits one `damaged` entry per member, giving the
  pass, slot names and exception classes only. A member that was stopped or held reports its
  own entry instead. This is not a hold; publishers are not implicitly vetoed. If the release
  retries inside the same start, reproduce those retries within the action. Never use a bare except or hide unrelated failures.
- **Home**: export `HOLDS: tuple[Hold, ...] = (Hold("Q01", _unrecoverable),)` where the read-only
  predicate takes a `HomeView` and returns a reason or `None`. To vary by target, export
  `HOLDS = {target: (Hold("Q01", predicate), ...)}`; omitted targets have no guards. Only
  complete passes publish guards. The engine evaluates before steps,
  aborts for root or withholds a profile (`ctx.held`). Do not discover a whole-home veto halfway
  through writes. Missing live inputs instead use the notices in `PASSES.md` §4.

## 6. Prove ownership and test

Read `golden/README.md`, `SUMMARY.md`, `DRIVER.md`, `COVERAGE.md`, `VOLATILE.md`, the harness
and masks. Trace the driver calls in order into the target tag. List every write by this pass,
including triggers, cascades, FTS shadows, schema objects, PRAGMAs, modes and secondary files.
Trace the other calls touching the same datum. Record ownership down to rows or columns when
necessary, with citations. A difference alone is not evidence of ownership.

For example `DRIVER.md:1630` opens SessionDB; `:1651` reaches the delivery ledger; `:1670`
runs display ordering. Hosted-room changes are not state-open writes. Prove their schema and
rows equal **FROM**, not just that they are excluded from **TO**. Where both calls write a
column, prove the exact intermediate value from tagged code: the refused head's display identity
is cleared by a trigger before a later display read restores it. Check all other columns too.

Use `pass_pairs(pass_id, target)`, `Owned`, `assert_owned_matches` and `assert_rest_untouched`
from `tests/golden/harness.py`; use `differences` for typed diagnostics, not rendered `compare`
strings. For creation use `created=True, run=(start, end)` and the harness's `generated(...)`
validators, then assert release-specific relationships such as the generation-derived application ID.
Do not add a local volatility mask. FTS5 index pages differ between SQLite versions: where this
pass creates or rebuilds an FTS5 index, pass `fts="logical"` to `assert_owned_matches` (or
`compare`/`differences`/`assert_matches`) instead of excusing the shadow tables by hand; schema,
content, `_docsize` and `_config` stay exact. Keep `assert_rest_untouched` byte-exact. Gate
file-mode expectations with `harness.compare_modes()`.

- Variant: minimal source → exact result; repeat probe and action; later shapes; absent datum,
  table or key; unsettled, damaged and capability branches. Exercise coordinated groups together.
  Build fixtures and expectations independently, never with production DDL or predicates.
  Put in rows that prove the effect: one posting must disappear and a neighbour must survive.
  Execute phases through the pass in plan order, not mapping order. Reopen with fresh memory
  for the second run. Inject actual statement failures to test exception boundaries.
- Pass: under `tmp_path`, build a restricted `Registry` with actual slots, binding, variants and
  holds. Run via real discovery, detection and engine. Test interactions for every sequence span,
  side effects, second-run skip, held data and unaffected siblings. See `tests/passes/state_open/`.
  For each ORDER dependency use a behavioural assertion that fails when the slots are swapped;
  a generated-plan comparison is not such a test. Try three mutations in disposable copies
  (e.g. skip a rebuild, swap slots, drop a guard); name the catching test or report survival.
- Golden: every pair for each target, every rich and fresh seed, every home. Compare all owned
  data against TO and the rest against FROM. Check text bytes, modes, exact SQL, rows including
  shadows and persistent settings. Classify every residual difference. With no positive witness,
  add a hand-built one from tagged preconditions and report the gap; an unchanged pair is not proof.
- Levels: target and every later stage through 1.0.2 on at least three lineages. Assert skip and
  unchanged bytes and times. Include a defensive unsupported input with false later evidence.
- Crash: once per pass kill after commit intent using the engine hook in a child, recover, and
  repeat the golden comparison. Never run Hermes, even to construct a fixture.

Run scoped Ruff, `python3 docs/catalogue/gen_plan.py --check`, pytest with `-p no:cacheprovider
-W error::DeprecationWarning` on the pass, routines, registry and independence tests, and
`python -m hermes_upgrade.passes` in the Python 3.14 project environment. Use a private basetemp.

Return: targets, slots and variants; three mutations and which test caught each; deviations;
exact vs owned results by lineage kind and residuals;
fixture, later, crash and platform coverage; command tails; tagged discrepancies and proposed
fixes; unverified targets, platforms and dependencies. Name any additional targets that became
complete incidentally. Do not claim them verified without comparisons.

Three mistakes to avoid: treating a full startup snapshot as one pass's output; using the
migration target instead of the membership cell; treating a missing or damaged checkpoint as
zero and publishing a gate before the dependent work is settled.