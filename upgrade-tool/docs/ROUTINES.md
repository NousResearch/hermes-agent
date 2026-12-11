# Writing passes and routines

Status: proposed, awaiting approval. The framework module named here (`passes/api.py`) does not
exist yet; it is the first implementation task and this document is its specification.

Read first: `DESIGN.md` (rules 1 to 7, section 5 step rules, section 6), `catalogue/PASSES.md`
(what runs on which datum, in which order, for each target) and the catalogue entry of every
routine you implement. The catalogue entry is the specification of a routine; `PASSES.md` is the
specification of a pass. Where they disagree with the code at the release tag, the code wins and
the disagreement is reported, not silently fixed.

## 1. Terms

| Term | Meaning |
|---|---|
| routine | one conversion, with one catalogue entry (`catalogue/<area>.md`, section 3) |
| variant | the implementation of a routine over a span of releases; named by its first release |
| phase | one of several places where a release performs a routine inside a pass |
| slot | one position in a pass: a routine, or `routine/phase` |
| pass | everything one release does to one datum in one go; it is one engine `Step` |
| plan | for one target: the passes in order, and the slots of each |

`python3 docs/catalogue/check_passes.py --target <release>` prints the plan of a migration.

## 2. Layout

```
src/hermes_upgrade/
  passes/
    api.py                 shapes: Variant, Pass, PassState (contract, owned by the coordinator)
    plan.py                the sequences and pass order of PASSES.md as data (generated, then tested
                           against the document; never edited by hand)
    <pass_id>.py           one module per pass: opens the datum, carries state, runs the slots
  routines/
    <routine_id>/
      __init__.py          VARIANTS: the variants of this routine, oldest first
      since_<release>.py   one variant; a release is written with underscores (since_0_22_3)
  migrations/m_<from>__<to>/__init__.py
                           MIGRATION = Migration(source, target, steps=plan.steps(target), ...)
tests/
  routines/<routine_id>/   each variant on hand-built inputs
  passes/<pass_id>/        the pass on hand-built inputs, and against golden data
  golden/data/             static reference data (compressed stages and snapshots)
```

Module names use underscores for the hyphens of catalogue ids (`state-open` is `state_open.py`).
A migration package contains no logic. It exists for every pair, including a pair whose plan
changes nothing for the data at hand.

## 3. A variant

```python
# routines/messages_uid_backfill/since_0_21_6.py
ROUTINE = "messages-uid-backfill"
SINCE = "0.21.6"

def pending(db: sqlite3.Connection, state: PassState) -> bool:
    """Whether this variant still has work on this store. Read-only."""

def run(db: sqlite3.Connection, state: PassState) -> None:
    """Do the work to completion on the staged store."""
```

- `pending` is read-only and cheap. It is false on the shape this variant leaves and on every
  later shape up to 1.0.2 (DESIGN step rule 1). It never raises on a table, column or key that is
  missing: missing structure is an answer, not an error.
- `run` re-checks its own condition, as the release's code does, and does nothing when there is
  nothing to do. It runs to completion: a release that works in bounded batches over several starts
  is looped here until its own done condition holds. No progress while work remains is an error.
- A routine with phases exports one function per phase: `run_base`, `run_deferred`. The names are
  the phase names of `PASSES.md`.
- A variant imports only `engine/api.py`, `lib`, `passes/api.py` and other routines' public
  helpers. It never opens a file or a store itself: it receives the working object from its pass.
- Code taken from Hermes carries the provenance comment of DESIGN rule 3. Copy the smallest unit
  (a function, a DDL string, a constant). Do not copy helpers "for later".
- A new variant is written only when the release's implementation changed in a way that changes
  the data it leaves. Formatting, renames and moved files are not a new variant.
- Values that are not in the data (clock, random ids, hostname, environment, working directory)
  come only from the rule the catalogue entry gives. If the entry gives none, stop and report.

## 4. A pass

A pass module builds the engine `Step` for a target:

```python
# passes/state_open.py
PASS = "state-open"
DATUM = "state.db"
SCOPE = "each-home"

def step(target: str) -> Step: ...
```

- `needed(ctx)` opens the datum read-only (`home.store_reader`, `home.read_text`) and is true when
  any slot of the target's sequence is pending on the original data. A datum that does not exist
  is created when the target release creates it on start (`catalogue/FRESH.md` lists which, under
  which condition, and with what content), and left absent otherwise.
- `apply(ctx)` opens the datum once for writing, runs the slots in the target's order on that one
  working object, and writes once. `PassState` holds what the release keeps in memory between
  routines (the stamp read at entry, the columns added on this connection, the working document).
  Nothing else is shared between slots.
- A pass over a family (board stores, rooms) leaves `Step.datum` unset, enumerates the members
  itself and asks `ctx.evidence.later_than(home, member, target)` for each one.
- A pass that writes a second datum (listed in `PASSES.md` section 6) checks the level of every
  datum it would write before it writes any of them. If one is already past the target, it writes
  none and reports the work as owed.
- Working objects by kind:

| Kind | Opened with | Notes |
|---|---|---|
| YAML document | `lib.yamlio.load` | targets up to 0.21.5: `reader="pyyaml-1.1", duplicates="last-wins"`; from 0.21.6: `reader="ruamel-1.1", duplicates="reject"`. Check `Document.kind` before treating it as a mapping. Written with the writer `catalogue/WRITERS.md` gives for the target. |
| SQLite store | `home.store(rel)` | one connection; schema change and stamp in one transaction; table rebuilds through `lib.sqlitex.rebuild_table` |
| JSON document | `lib.jsonio` | written as the target's writer writes it (`WRITERS.md`) |
| dotenv | `lib.envfile` | physical lines; rewritten only where and how the release rewrites them |
| file tree | `home.copy`, `home.copy_text`, `home.move`, `home.mkdir`, `home.info` | never a path outside the home |

- File modes: `chmod` the staged path returned by `home.writable` or `home.create`.
- Work only the release can do (plugins, network, a live client, a keychain) is a `Notice`, taken
  from `PASSES.md` section 4. A pass never approximates it.

## 5. Tests

Every variant and every pass ships with tests. A change without them is not reviewed.

1. **Variant tests** (`tests/routines/<routine_id>/`): hand-built minimal inputs.
   - the shape the variant converts, and the exact result;
   - the result shape again: `pending` is false and `run` changes nothing;
   - the shape of every later variant of the same routine: untouched;
   - unsettled and damaged input named in the catalogue entry: untouched, or the documented outcome;
   - the datum absent.
2. **Pass tests** (`tests/passes/<pass_id>/`):
   - for each span of `PASSES.md`, a hand-built input on which several slots interact;
   - a second run of the pass changes nothing;
   - **golden comparison**: for every stored stage pair of the pass's targets, apply the pass to the
     stage of release FROM and compare the pass's datum with the stage of release TO, using the
     canonical dump and the masks of `tests/golden/masks.py`. Text files are compared byte for
     byte. A difference is a failure until it is explained in the catalogue and masked there with
     the reason.
3. Tests build every home under `tmp_path`. They never start Hermes and never import it.
4. Run before reporting, from `upgrade-tool/`:

```
uv run ruff check src tests
uv run pytest -q -p no:cacheprovider -W error::DeprecationWarning
python3 docs/catalogue/check_catalogue.py && python3 docs/catalogue/check_passes.py
```

## 6. Reporting

A report states, in this order: what was implemented (pass, slots, variants); what each test
proves; the output tails of the commands above; every place where the code at a tag differs from
the catalogue or `PASSES.md`; and what is not done or not verified. "Not verified" includes every
platform the code did not run on.
