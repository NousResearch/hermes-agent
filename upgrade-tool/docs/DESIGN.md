# hermes-upgrade: engine contract

This is the contract every migration and every engine module is written against. Changing it
needs the coordinator's approval; migrations must not work around it.

## 1. Purpose and rules

`hermes-upgrade` upgrades the data of a Hermes installation (config, env, auth, every store) from
any supported release to any later one in the release chain (section 2), which starts at 0.20.0 and
ends at 1.0.2.

1. **Independent.** Nothing under `upgrade-tool/` imports from the surrounding repository. Allowed
   imports: the standard library, dependencies declared in `upgrade-tool/pyproject.toml`, and
   `hermes_upgrade` itself. Code needed from Hermes is copied in (rule 3). This holds for every
   file in the final tree, tests and developer tools included. A research-time tool that runs
   historical releases to produce golden data (section 10) may import them while the research
   lasts; it is removed before the implementation is final and only its output data stays.
2. **Python 3.14+.** No compatibility code for older interpreters. No deprecated APIs: the tests run
   with `-W error::DeprecationWarning`.
3. **Copying.** Copy the smallest unit that does the job (a function, a DDL string), never a file.
   Modernise it to 3.14 and strip everything unrelated (logging, plugin hooks, config lookups).
   Every copied unit carries a comment:
   `# Copied from hermes-agent <tag> <path>:<first>-<last>; changes: <what was cut or rewritten>`.
4. **Data only.** No services, launchers, virtualenvs, network, model calls or plugin code.
5. **One migration per consecutive pair of the release chain**, 32 in total, each one atomic. A
   migration that changes nothing still exists. The chain is ordered by data version, not by
   version number (section 2).
6. **A migration is a complete run of its target release over the data.** Migration FROM → TO
   leaves every home as if Hermes TO had run over it until no conversion had work left: the update
   tail finished, every store opened, every surface started (gateway, cron ticker, CLI/TUI session,
   dashboard and desktop backend), every background backfill run to completion. Nothing of that is
   left for Hermes to finish later. This holds for every pair of the chain, including
   0.22.2 → 0.22.1, an update nobody performed in that direction.
   **Rule of thumb: behave like Hermes would.** Where this document is silent, the tool does to
   the data what the target release would do to it. A store or file that the target release
   creates when its surfaces start is created, empty, the way that release creates it; a file the
   release rewrites is written the way that release writes it (step rule 8).
   - A **conversion** is any routine that rewrites persisted data from an older representation
     into the current one, whatever triggers it (update tail, first open, first start, a timer)
     and however often Hermes re-checks whether it has work.
   - A migration performs the conversions TO **introduced** and the conversions TO **carries**:
     ones introduced earlier, also before 0.20.0, that the data has not finished, done the way TO
     does them. A conversion TO no longer carries is not part of that migration.
   - **Routines are written once.** Each conversion lives in `hermes_upgrade/routines/`, with one
     variant per span of releases over which Hermes's implementation is unchanged.
   - **A step is one pass over one datum.** Hermes does not run its conversions as independent
     units: one config load runs every pending rung in order (through 1.0.0 a rung that changes
     the document saves it and the next rung re-reads that save; from 1.0.1 the load saves
     once at the end); one open of a store runs base DDL, repairs, ladder rungs, deferred DDL and index work in an order
     that differs between releases. A step therefore reproduces one such pass (the config pass,
     the open of `state.db`, the open of one board store, the load of `cron/jobs.json`, ...): it
     runs the routine variants valid at TO, in TO's order, on one staged document or connection,
     and keeps what the pass must remember between routines (the original stamp, which columns
     were just added). A migration package holds only its ordered list of passes and, for each,
     the ordered routine variants. `docs/catalogue/` specifies routines, order and passes.
   - **Eras are per datum.** In a real installation every store and file advances on its own (a
     store is converted when some surface first opens it), so one home can hold a `state.db` at the
     0.23.4 level beside a `kanban.db` last opened by 0.22.3. A step tests the shape of the datum
     it changes, never an installation-wide release, and a store's version ladder in every
     migration starts at the floor level, so a dormant store is brought up exactly as TO would.
   - **A step never acts on a datum that is past its migration.** When a marker proves a datum was
     written by a release later than TO, the engine skips TO's steps for it, so pending work on
     later-era data is done by the variant of the right release (section 6).
   - **Left to Hermes, because they are not conversions:** crash and corruption recovery;
     reconciliation of in-flight work (deliveries, leases, receipts, interrupted runs); retention
     and pruning; opt-in maintenance; anything that needs the network, plugins or the new
     release's files (reported as owed).
   - **Bundled skills (user decision).** The tool carries each release's stock skill inventory,
     fingerprints and discontinued lists, never the skill files. It does the bookkeeping the
     release's sync would do with the files already in the home (manifest, cleanup of discontinued
     unmodified stock skills, provenance of optional skills already installed); installing and
     updating stock skill files is left to Hermes's next start and announced by a notice.
   - **Unknown columns (user decision).** Where the release rebuilds a table from its declared
     columns, a column it does not declare is dropped with its data, as a real update drops it,
     without a report. The original store is retained until `finalize`.
   - **Nothing left to Hermes may be lost.** Every routine left to Hermes must still exist, and
     still accept the oldest shape the tool can leave behind, in the release the run ends at (and
     in 1.0.2). A routine that a later release dropped or narrowed, or whose untouched data would
     block a step of a later migration, becomes a conversion routine of the tool instead.
     `docs/research/left-to-hermes.md` records the check for each routine.
7. **Platforms:** Linux, macOS, Windows, Termux (Android). See section 9.

## 2. Terms

- **Root home**: the installation's main Hermes home (`~/.hermes` by default). `--home` names it.
- **Profile home**: `<root>/profiles/<name>/`, same layout as the root home.
- **Home**: the root home or a profile home. Home ids: `root`, `profile:<name>`.
- **Path**: a `(home id, POSIX relative path)` pair. Steps never build absolute paths themselves.
- **Store**: one SQLite database file, addressed by its main file's path.
- **Release chain** (33 releases): 0.20.0, 0.20.1, 0.20.2, 0.20.3, 0.20.4, 0.20.5, 0.20.6, 0.21.0,
  0.21.1, 0.21.2, 0.21.3, 0.21.4, 0.21.5, 0.21.6, 0.21.7, 0.22.0, 0.22.2, 0.22.1, 0.22.3, 0.22.4,
  0.22.5, 0.22.6, 0.22.7, 0.23.0, 0.23.1, 0.23.2, 0.23.3, 0.23.4, 0.23.5, 0.23.6, 1.0.0, 1.0.1,
  1.0.2. Releases up to 0.21.5 carry dated git tags: 0.20.0 `v2026.8.3`, 0.20.1 `v2026.8.13`,
  0.20.2 `v2026.8.16`, 0.20.3 `v2026.8.16.2`, 0.20.4 `v2026.8.18`, 0.20.5 `v2026.8.19`, 0.20.6
  `v2026.8.27`, 0.21.0 `v2026.8.31`, 0.21.1 `v2026.9.7`, 0.21.2 `v2026.9.11`, 0.21.3 `v2026.9.14`,
  0.21.4 `v2026.9.21`, 0.21.5 `v2026.9.24`; later ones are `v<release>`
  (`hermes_upgrade.git_tag`). The order is **data order**:
  0.22.1 was cut from main, then 0.22.2 from the older release branch (0.22.0 plus hotfixes), so
  0.22.2's data format precedes 0.22.1's and the chain runs 0.22.0 → 0.22.2 → 0.22.1 → 0.22.3.
  "Earlier", "later", "next" and "up to" always refer to this order. `hermes_upgrade.RELEASES` is
  its single source and is never sorted.

## 3. Layout and ownership

```
upgrade-tool/
  pyproject.toml  uv.lock                 # coordinator only
  docs/DESIGN.md                          # coordinator only
  docs/research/inventory.md              # every home path, per release
  docs/research/<from>__<to>.md           # one spec per migration
  src/hermes_upgrade/
    __main__.py  cli.py
    engine/      # journal, txn, recovery, staging, lock, preflight, progress, home, versions, detect
    lib/         # generic helpers: yamlio, sqlitex, jsonio, envfile, fsx
    routines/    # every conversion, written once, one variant per span of releases (rule 6)
    migrations/
      __init__.py                         # the ordered table of 32 migrations
      m_0_20_0__0_20_1/ ... m_0_22_0__0_22_2/  m_0_22_2__0_22_1/  m_0_22_1__0_22_3/ ... m_1_0_1__1_0_2/
  tests/
    engine/  lib/  migrations/<pair>/  chain/  fixtures/
  tools/                                  # dev-only scripts (golden-home builder)
```

- A migration package holds its ordered step list and nothing else. Migrations never import each
  other and never import from `engine/` beyond the public API in section 5.
- `routines/` holds the conversions and the code copied from Hermes for them: one package per
  conversion, one module per variant, named after the first release it is valid for
  (`routines/state_message_uid_backfill/since_0_22_3.py`). A variant imports only `engine/api.py`,
  `lib/` and its own package, never a migration.
- `lib/` holds only generic helpers with no release-specific knowledge. A migration that needs
  release-specific behaviour keeps it in its own package, even when that duplicates code.
- A new third-party dependency is requested from the coordinator, who edits `pyproject.toml`.
  Prefer pure-Python packages, or ones with wheels for linux x64/arm64, macOS x64/arm64,
  Windows x64/arm64 and Android arm64.

## 4. Transactions

### 4.1 Working directory

`<root>/.upgrade/`:

```
lock                      # OS advisory lock, held for the whole invocation
journal.jsonl             # the write-ahead journal
state.json                # derived summary; rebuilt from the journal when missing or stale
txn-<id>/stage/<home id>/<relpath>
txn-<id>/backup/<home id>/<relpath>
```

**Symlinks.** Hermes itself writes through a symlink and keeps the link (`utils/files.py`
`atomic_replace`), so the engine does the same. A read follows symlinks wherever they lead. A write
to a path that is, or passes through, a symlink changes the real file and leaves the link alone,
also when the real file is outside the home (a profile's `.env` linked to the root's, a
`config.yaml` linked into a dotfiles checkout). `remove` and `move` act on the link itself. Two
paths that resolve to the same real file share one staged copy and one commit operation.
A store linked out of the home is upgraded in place like any other file; one rule decides which
linked or multiply named stores are left alone (`engine/home.py` `linked_fault`). A same-device shard needed for an outside target survives until
rollback or finalize. Replacing one name of an ordinary hard-linked file separates that name
from its siblings, as Hermes’s rename-based save does.

When a real location is on another filesystem than `<root>`, or outside the installation, its stage
and backup live in `.hermes-upgrade-<id>/` next to the real file, so every rename stays on one
filesystem.

**Paths in the journal** are portable: a path inside the installation is recorded as home id plus
POSIX relative path (stage and backup relative to `.upgrade/`), and resolved against the current
root at recovery, so an installation that was moved or is mounted elsewhere still recovers. Only a
real location outside the installation is recorded as an absolute path.

### 4.2 Overlay

One migration is one transaction covering the root home and every profile home. Steps see the
installation through an overlay:

- Reading a path returns the staged version when one exists, else the original.
- The first write access to a path copies the original into the stage (journaled) and returns the
  staged file. A step never receives a writable handle to an original.
- Creating, deleting and moving are recorded in the overlay and happen at commit.

Originals are never opened for writing. The main and its `-wal`, `-shm` and `-journal` are one
logical family for `store`, `store_reader` and `copy_store`. The members are the entries SQLite uses
beside the file the store path leads to, inside or outside the home. Where SQLite resolves links
(everywhere but Windows), a nonempty `-wal` or `-journal` beside a link to the store refuses it; on
Windows a store reached through a link, a junction or a second name is refused while any companion
exists. A member must be a regular file: SQLite does not follow a link there, so nothing is recovered
through one. The `-wal` and `-shm` of a store in rollback mode are not used by SQLite; they stay where
they are and must be unchanged at commit. The overlay supplies visible members even when the main has
already been staged. Once SQLite owns a private writer, its sidecars are adjacent to the private
main. A forensic copy takes every present member and refuses an open staged writer, and an unopened
copy with sidecars cannot be split by moving or removing its main alone.

`StoreFamilyError.path` is home-relative, and `reason` is one of:

| Reason | Meaning |
|---|---|
| `out-of-scope` | A member is not a regular file, or the store path leads to nothing addressable (a link loop, engine state). This is not absence. |
| `member-changed` | An independent edit changes, adds or removes participating recovery data, or would split a copied family. A byte-identical replacement is accepted regardless of provenance. |
| `member-readonly` | SQLite needs write access to this recovery member. `StoreMemberReadOnlyError` also derives from `sqlite3.OperationalError`. |
| `writer-open` | A raw family operation would consume the family of an open writer. |
| `checkpoint-failed` | A staged writer has an open transaction, or its private WAL cannot be checkpointed. |

A WAL-mode main requires write access to the WAL even when it is empty; a DELETE-mode main
does not. Existing writable WAL and SHM may permit SQLite writes without directory write
access, but the engine separately requires the permissions needed to publish by rename.

A store is staged by copying its main file and its
`-wal`, `-shm` and `-journal` sidecars byte for byte (everything is stopped, so the copy is
consistent); SQLite then opens the staged copy and performs any pending WAL or hot-journal recovery
there. Committing a store removes all of the original's sidecars together with replacing its main
file: a hot rollback journal left beside a replaced main file would be played back into the new
database and corrupt it. Before verification a staged store is checkpointed
(`wal_checkpoint(TRUNCATE)`) and closed, so it is a single file in the journal mode the target
release leaves it in.

A step may discard one independently staged file or store before commit (`home.discard(rel)`): its
staged connections are closed and the overlay shows the original again, sidecars included. Other
changes stay staged, such as a diagnostic copy made before the attempt. A discarded stage is not
verified or published and adds no journal record: `COMMIT_INTENT` omits it, and ordinary workspace
cleanup removes it after completion or recovery. A stage that later structural changes depend on
cannot be discarded. This is how a pass reproduces a release that gives up on one store and goes on.

Read-only access to an original store (`store_reader`, used by detection, `needed` and markers) must
not write to the store or its sidecars either: when neither a non-empty `-wal` nor a non-empty
`-journal` exists the engine opens the main file with `immutable=1`; otherwise it reads from a
byte-for-byte probe copy. Inside a transaction the copy lives under `.upgrade/probe/` (leftovers
are deleted whenever the lock is taken); outside one (`plan`, `status`, detection, preflight,
notice evaluation) it lives in a private temporary directory outside the installation (mode 0700,
removed afterwards), because those commands write nothing inside the installation (section 9).

### 4.3 Journal

Append-only JSON lines. Each record: `{"seq", "ts", "txn", "type", "data", "crc"}`; `crc` is the
CRC-32 of the canonical JSON of the other fields. A record is flushed and fsynced before the action
it announces. A torn or checksum-failing last line is discarded; a bad record anywhere else is a
fatal error the tool reports without touching the data. The journal holds paths, sizes and hashes,
never file content.

| Record | Meaning |
|---|---|
| `TXN_BEGIN` | source, target, tool version, homes |
| `STAGED` | a path entered the stage (kind: copy, create, store) |
| `STEP_DONE` | a step unit finished |
| `VERIFIED` | staged result passed verification |
| `COMMIT_INTENT` | the complete, ordered list of commit operations with SHA-256 of every staged file. **The commit point.** |
| `OP_DONE` | one commit operation applied |
| `TXN_COMMITTED` | all operations applied |
| `TXN_ROLLED_BACK` | transaction abandoned, stage removed |
| `UNDO_INTENT` / `UNDO_DONE` | the installation is being returned to the baseline (4.6) |
| `BACKUP_PRUNED` | a backup that is not a baseline pre-image was deleted |
| `FINALIZED` | baseline dropped |

The exact signatures of everything a migration may use are in
`src/hermes_upgrade/engine/api.py`; that file and this document are one contract.

### 4.4 Commit operations

| Operation | Apply | Undo |
|---|---|---|
| `REPLACE path` | original → backup, staged → original | new → stage, backup → original |
| `CREATE path` | staged → original (path did not exist) | new → stage |
| `DELETE path` | original → backup | backup → original |
| `MOVE a → b` | retain a fallback copy for a baseline entry, then rename a to b | rename the original back if available; otherwise restore the retained copy |
| `CHMOD path` | apply journaled mode to the identified entry | restore its previous mode |

Publication uses same-filesystem renames, journaled permission changes, and durable copies where
a fallback is needed. Replay checks the journal position and the existing paths, images and
identities before repeating an unfinished operation.
A store's `REPLACE` also issues `DELETE` for its original sidecars. Journal prerequisite directory
permission grants before dependent renames and restrictions afterward. A mixed change uses an
intermediate mode with the old and granted permissions, and may add temporary owner read
access for syncing directories. Grants apply to directories explicitly re-moded by the step;
unusable untouched directories are not opened implicitly. Check directory identity and mode
on replay. Before intent, check the ordered plan for access to rename parents and to a directory
whose parent changes, including when it is deleted into the backup area. Verify readable
subtrees required for copying or sealing; refuse unusable plans with `CommitAccessError`.
Once a workspace copy is no longer needed, the engine can open its directories for cleanup.
Old `CHMOD` records without `grant` keep their original interpretation.

For a directory whose final mode would prevent descendant reads, record the expected subtree
image before intent. Compare the published subtree with that image while it is still accessible;
restore any copied timestamps before sealing. On forward recovery reopen any seal that may already
have taken effect, verify again, and re-seal. A request that would block access to the upgrade
workspace or a live staging shard is refused. Directory metadata is not evidence of descendant
content.

### 4.5 Recovery

Run at the start of every command that changes anything, before preflight:

- A transaction without `COMMIT_INTENT`: originals are untouched. Delete the stage, write
  `TXN_ROLLED_BACK`.
- `COMMIT_INTENT` without `TXN_COMMITTED`: replay the remaining operations, write `TXN_COMMITTED`.
  `recover --rollback` undoes the applied operations instead.
- `UNDO_INTENT` without `UNDO_DONE`: replay the undo.

Completion installs the post-state; undo keeps the original entries where they are still
available. Renaming a child may change its parent’s directory timestamps. A retained fallback
copy can restore the bytes and metadata, not the original inode. Recovery refuses unexpected
identities or unverifiable data instead of treating them as a completed operation.

### 4.6 Retained backups, rollback, finalize

Until `finalize`, the tool keeps the **first** pre-image of every path changed since the last
finalize (the baseline). When a later transaction commits a path that already has a baseline
pre-image, its own backup of that path is deleted after `TXN_COMMITTED` (journaled as
`BACKUP_PRUNED`), so a large store is retained once, not once per migration.

`rollback` returns the installation to the baseline in one journaled undo (`UNDO_INTENT`, idempotent
operations, `UNDO_DONE`): pre-images are restored, created paths removed, moves reversed.
`TXN_COMMITTED` records size and SHA-256 of every path the tool wrote; `rollback` refuses, unless
forced, when one of them has changed since (Hermes ran on the upgraded data). This
obligation belongs to the path and follows it through later moves, even when an application has replaced
the file. A file without owner read is compared under a journaled temporary owner-read grant with the
last content verified for that path; unforced rollback refuses when they differ or cannot be compared. `finalize` deletes the
baseline and writes `FINALIZED`. New link images hash the exact `os.readlink()` spelling; directory
images distinguish the recursive interpretation. Older images still use their original normalized
comparison. If a later edit consumes a moved entry, retain the original inode rather than pruning it in
favor of a copy. A fallback copy preserves bytes, modes, literal link text and timestamps
where the platform supports them, but cannot preserve inode identity. An older development
journal whose writer already pruned the original can restore only the copy it retained.

Ordinary rollback retains descendant fingerprints even under a restrictive directory. It records
its temporary access changes before opening seals, checks the committed fingerprints, and restores
committed modes on refusal. An interrupted access check without undo intent is cancelled by
restoring the seals; after undo intent, recovery follows the inverse operations. An old metadata-only
image cannot prove descendant integrity and is refused by ordinary rollback.

An empty-directory removal (`HomeView.rmdir`) is published by `os.rmdir` itself; its `OP_DONE`
records whether the removal was refused. A refused removal changed nothing: it is no baseline
operation, never covers a later transaction's pre-image and is not pruned. Its pre-image is a record,
not the directory: rollback recreates the directory with mode, access and modification times, owner
and group, every extended attribute and, on Windows, the DACL and the settable attributes (read-only,
hidden, system, archive, not-content-indexed). Bound: the recreated directory has a new inode, change
time and creation time (no process can set them), and Linux inode flags (`chattr`) are not captured.
Metadata the record cannot give back is refused before the commit intent, the directory is left and
the run reports one `directory-kept` notice: an owner or group this process cannot restore, an
extended attribute outside `user.*` and the POSIX ACLs unless root (an SELinux label included),
BSD/macOS system flags unless root, any extended attribute or extended ACL on macOS (detected only),
and on Windows an owner other than a new directory's, a named data stream or another attribute.
If the metadata changes so between verification and publication, the removal is refused there.

A file written in place (`HomeView.write_in_place`) keeps its inode, recorded as `identity` (device and
inode number) when staged. Until finalize, every later write to that inode, through any of its names and
in the same or a later migration, is in place too; within one migration all its names share one staged
image, so publication, the committed fingerprint and recovery see the last write. Rollback writes the
first pre-image back into that one inode (owner ruling DP9 = A); a backup that holds a name of such an
inode (a later removal or replacement of it) is kept until that undo has run, so every name is
re-linked to it. Only the recorded identity decides: another file that later stands at the same path is
replaced as usual. A store on such a file is refused before the commit intent.

A `MOVE` of a baseline entry keeps a byte copy and journals the entry's inode. Rollback renames the
entry itself back; every later edit below the destination was undone from its own pre-image before.
Only a forced rollback writes the copy's content into the renamed-back inode; the copy itself is used
when the inode is gone. An in-place pre-image is superseded only by an earlier pre-image of the same
inode.

**Open findings (2026-12-23).** Undo and recovery after an interrupted run, combined with edits by a
user or another program, are being redesigned: the undo of every operation will be decided from one
ownership ledger instead of path and inode history. Until then these review findings stay open on this
branch: EG2-04-COMPOSE-REPLACE-SUBTREE (a file without owner read, replaced by another program below a
moved directory that can be searched but not listed, was missed by the unforced rollback's comparison);
DP9f (recovery after an interrupted cleanup of a moved directory's copy could lose entries); DP9g (an
in-place write refreshed the fingerprint of a directory that held an unrelated edit); DP9h (a forced
rollback of a moved directory could write into an unrelated hard-linked file); DP9i (a hard-linked name
that was moved and removed before the first in-place write came back as a separate file). The reviewers'
examples hold on the merged code (`tests/engine/test_open_findings.py`), but other combinations of the
same kind have not been reviewed.

### 4.7 External files

Hermes keeps a few files outside every installation (the per-OS-user machine marker that releases
0.22.0 and later write beside no data root). The user decided that the tool writes them as Hermes
would. They are the only paths outside the installation the tool may change, and only so:

- A migration **declares** each one (`Migration.externals`: id, description, the candidate
  locations as the target release resolves them; the first is written, the others are only read).
  `plan` lists the resolved paths of every migration in the chain before anything runs, and
  `status` lists the ones a retained baseline covers.
- A step reaches one through `ctx.external(id)`: whole-file reads of any location, a whole-file
  write of the first. The write is **staged** in the working directory and journaled like any other
  operation; at commit the engine writes a temporary file beside the destination (it may be on
  another filesystem), flushes and renames it, creating missing parent directories as the release
  does. Recovery completes or reverts it with the rest of the transaction.
- The first pre-image (or the fact that the file was absent) is retained until `finalize`.
  `rollback` restores it when the file still holds what the tool wrote. Such a file is shared by
  every installation of the OS user, so when something else has changed it since, `rollback` leaves
  it alone, says so, and still rolls the installation back; a changed external file never makes
  `rollback` refuse. Directories the tool created for it are removed again when empty.
- Preflight refuses a chain whose external destination can be neither written nor created. It is a
  read-only estimate, not a reservation, and the installation lock does not serialize other
  writers of a shared external file. Tests inject the locations; no test may resolve or touch a
  real one.
- Declarations have unique ids and at least one absolute location; a destination may not lie
  inside a home or the working directory. Stages and pre-images stay in the working directory
  (section 4.1); only the temporary file of the publication is beside the destination. A read-only
  predicate (`needed`, a marker, a notice, a hold) cannot write an external. Whether an external
  changed since the tool wrote it is decided by size and SHA-256, not by inode or mode. A link at
  the destination is followed and kept, as for links inside the installation (section 9); a
  directory there is refused.

### 4.8 Failure

A step that raises aborts its transaction: the stage is removed, `TXN_ROLLED_BACK` is written, the
run stops with a non-zero exit. Earlier migrations of the run stay committed. Re-running continues.

## 5. Migration API

```python
# hermes_upgrade/engine/api.py: the only engine surface a migration imports
@dataclass(frozen=True, slots=True)
class Step:
    id: str                                  # stable, unique within the migration
    title: str                               # shown in progress output
    scope: Literal["root", "each-home"]
    needed: Callable[[StepContext], bool]    # read-only
    apply: Callable[[StepContext], None]
    verify: Callable[[StepContext], None] | None = None   # raises VerificationError
    datum: str | None = None                 # evidence key for the level rule; need not be a physical path

@dataclass(frozen=True, slots=True)
class Migration:
    source: str                              # "0.22.0"
    target: str                              # "0.22.2", the next release in the chain
    steps: tuple[Step, ...]                  # () for a NOP
    markers: tuple[Marker, ...] = ()         # evidence that data was written by target or later
    notices: tuple[Notice, ...] = ()         # work only Hermes can do, reported even without a step
```

A `Notice(id, scope, kind, message, applies)` reports owed work that no step is attached to (for
example a plugin install the target release performs). The engine evaluates `applies` for every
home in scope after the migration's steps and adds an owed entry when it is true. A notice that
must name rows sets `entries` instead: a read-only function of the step context that yields
`(kind, message)` pairs or `(kind, message, member_key)` triples. Keyed notices keep a
non-rendered identity on `Owed`, so distinct members with the same wording are not deduplicated.
A notice never makes a migration needed and is not counted as a step.
Owed entries are written into the commit intent, so a run that crashes after the commit point
still reports them when it is recovered; messages never contain secrets or data bytes.

`StepContext` (one per step unit; `home` is the root home for `scope="root"`):

| Member | Purpose |
|---|---|
| `home`, `root`, `homes` | `HomeView` objects |
| `home.exists(rel)`, `home.read_bytes(rel)`, `home.read_text(rel)`, `home.iterdir(rel)`, `home.glob(pattern)` | overlay reads |
| `home.writable(rel) -> Path` | staged copy of a file (copied on first call), for in-place edits |
| `home.create(rel, follow_symlinks=True) -> Path` | stage a new file; with `False`, address the leaf entry itself |
| `home.write_bytes(rel, data)`, `home.write_text(rel, text)` | replace or create |
| `home.remove(rel)`, `home.move(src, dst)` | act on leaf entries, not their referents; applied at commit |
| `home.discard(rel)` | abandon the staged file or store at `rel`; the original shows again (section 4.2) |
| `home.copy(src, dst, preserve_metadata=False, source_home=None)` | verbatim copy to a new path; opt in to copy2-style metadata and select another view of the same transaction |
| `home.fingerprint(rel)` | stream the visible regular file and return `(size, lowercase SHA-256)`; only missing/non-file returns `None`; read errors propagate |
| `home.copy_text(src, dst, encoding=, newline=)` | copy as text the way a release does (decode, drop the byte-order mark, chosen line ends); exempt from the parse check, verified as exactly that transformation |
| `home.mkdir(rel, mode=, exist_ok=)` | create an empty directory at commit; never changes an existing one |
| `home.chmod(rel, mode)` | set the permission bits of an existing file or directory at commit; rollback restores them |
| `home.info(rel, follow_symlinks=)` | read-only metadata (`EntryInfo`: kind, mode, owner, identity, size, times, link target) as the overlay shows it |
| `home.location(rel)` | the real absolute path of an entry, for comparing with paths recorded in the data; never for I/O |
| `home.store(rel, raw=False, lineage=()) -> sqlite3.Connection` | staged writer; `raw` skips first-open normalization, not final verification; `lineage` is described below |
| `home.copy_store(src, dst)` | unopened forensic family copy to an absent destination |
| `home.promote_store(src, dst)` | checkpoint a staged candidate and atomically switch the destination overlay mapping without changing its retained pre-image |
| `home.store_reader(rel) -> sqlite3.Connection` | read-only connection, usable in `needed` and markers |
| `home.store_exists(rel)` | without staging it |
| `ctx.progress(done, total)` | sub-step progress |
| `ctx.owe(kind, message)` | work left to Hermes itself (needs release files or network); listed in the final report |
| `ctx.evidence` | detection results (section 6), for steps that must tell a later release's data apart |

To replace a link with a regular file, call `remove(rel)` then `create(rel, follow_symlinks=False)`
in the same transaction. File metadata copies preserve the staged mode and recorded nanosecond
atime/mtime through publication and replay, where supported. The stream fallback can allocate the
full logical size of a sparse file when reflinks are unavailable. `Evidence.path_admissible(home,
path)` is a physical floor/ceiling check independent of the datum level and migration target.

Rules for steps:

1. **Convergent.** `needed` is true only for data in the shape the step changes. On data already in
   the target shape, or in the shape of any later release up to 1.0.2, `needed` is false and `apply`
   changes nothing. Example: "raise `_config_version` to at least 51", never "set it to 51".
2. **Tolerant of unsettled input.** The source may be any state real release `source` can leave
   behind, including one where its own lazy migrations have not run. A file or store that does not
   exist is normal. The floor is the 0.20.0 level (config stamp 33, `state.db` schema 25): data in
   an older shape reaches a step only when the user forced the run (section 7), so a step copies
   only the part of Hermes's migration ladders that starts at that level and leaves any shape it
   does not recognise untouched.
3. **Deterministic in its inputs.** A step's result depends only on three kinds of input, each
   named in the routine's catalogue entry: the installation's files; constants and inert tables
   copied from the target release's own code; and the machine facts that release reads when it
   converts (the local time zone, the clock or fresh random ids exactly where the release stamps
   or generates one, the OS user, the hostname, the platform and its path rules). Where the
   release takes one scan instant for a whole pass, so does the step. The same holds for what
   the release consults when it decides how to write: its container test and its own `HERMES_*`
   switches (the chmod opt-outs, managed mode), read as they are set for the tool. Nothing else
   enters: no other part of the tool's shell environment, not a reconstructed past launch.
4. **Scoped.** Touch only paths named in the migration's research spec.
5. **No side channels.** No network, subprocess, environment mutation or writes outside the overlay;
   a file outside the installation only through a declared external (section 4.7).
6. **Stopped means stale.** Preflight established that nothing is running (section 7), so a step
   treats every lock, lease, claim and holder record in the data the way the target release treats
   one whose holder is proven dead. It never waits for an expiry and never asks the OS about a pid.
7. **Never guess.** A result is established when the inputs of rule 3 determine it. A step never
   obtains a missing answer by running plugin code, using the network or a keychain, asking a live
   client, or assuming a past launch (its environment, working directory or service identity). It
   converts every row whose result is determined, leaves the others untouched together with the
   gates and evidence they still need, and reports them with the notice the pass specification
   gives (`docs/catalogue/PASSES.md` section 4). Damaged input is handled as the target release
   handles it: where the release repairs or recreates automatically, the step does the same,
   keeping the original recoverable; where it does not, the step keeps the real progress, reports
   the error for that datum and stops before committing when the damage cannot be isolated. A step
   raises only when continuing would lose or corrupt data.
8. **Match the release's bytes.** A step reads a file with the release's semantics (for YAML:
   version 1.1 scalars and the release's policy on duplicate keys) and writes it the way the
   release's own writer does: the same serializer behaviour, key order, quoting, indentation, line
   ends and file mode, with comments kept or dropped exactly as that writer keeps or drops them.
   A file the release reads but does not rewrite is not touched, not even to normalise it.
   `docs/catalogue/WRITERS.md` records the writer of every file for every span of releases; the
   golden data (section 10) holds the bytes to compare with.
9. **Permissions travel with the staged file.** A step sets the mode of a file by `chmod` on the
   staged path (`home.writable`, `home.create`); commit installs that inode. For a directory, or
   a file the step does not otherwise change, it calls `home.chmod`. The retained original keeps
   its own mode until `finalize`.

`engine` builds step units (a `root` step is one unit, an `each-home` step one unit per home),
skips units whose `needed` is false (they still count as completed), runs `apply`, then all `verify`
hooks, then the engine's own verification, then commits. The verification makes sure that a
migration made nothing worse.

Before committing, the engine checks staged SQLite stores with `integrity_check` and
`foreign_key_check`. It refuses any increase in unmatched complete keys for a final foreign-key
constraint beyond what the before data can account for. An occurrence in the before image supplies
credit only if it was unmatched under the projected final constraint and under every original
foreign-key constraint on the translated child table whose child-column set is equal to or a subset
of the translated final child-column set. Original supersets do not apply. If there are no
qualifying original constraints, only the projection applies.

Credit is a multiset of exact stored key values, not row identity. Every component must have the
same SQLite storage class and payload in both images; no collation folding or affinity conversion is
used to count credit. Within each image SQLite affinity and collation still decide whether the key
matches a parent. A key with any NULL component is exempt. An absent parent matches no complete key.
A final constraint with no SQLite finding needs no projection. If there is a finding but the
translated parent columns cannot legally serve as a before key, the engine refuses. A projected
implicit key keeps the before primary-key index and its collations if translation preserves the
ordered index key; otherwise it uses the explicit translated columns.

A declared lineage maps final table and column names to before names one-to-one. An undeclared name
maps to itself only if that before name is unclaimed. Clean renames need no lineage; any supplied
lineage is validated. The engine also checks staged YAML and JSON as the application would parse
them, except for verbatim copies and already unparseable originals. An original SQLite store that
fails `integrity_check` is reported as already damaged.

Lineage is consumed during verification, not replay. The engine does not verify row fidelity, which is
each pass's responsibility.

## 6. Detection

No file in a Hermes home names the release that wrote it, so detection reads the data.

- Each migration lists **markers**: read-only predicates that are true only for data written by its
  target release or a later one. A marker names the datum it speaks about (a home-relative path).
  The highest release with a present marker for a datum is that datum's *proven level*; the
  highest over all data is the installation's *proven floor*.
- A step names the datum it changes. The engine skips a step unit, without calling `needed`, when
  that datum's proven level is later in the chain than the migration's target (rule 6).
- A family whose members are only known at run time (board stores, rooms inside a store, a store
  whose path comes from configuration) uses `Marker.members`: the marker yields the members it
  proves, as home-relative paths or `<path>#<member key>`. The step for such a family leaves
  `datum` unset, enumerates the members itself and asks `ctx.evidence.later_than(home, member,
  target)` for each one, so a newer sibling never causes an older member to be skipped.
- **Too new**: evidence of a release after 1.0.2 (for example a config stamp above 57 or a state
  schema above 35) makes the tool refuse.
- **Start point**: the tool evaluates every step unit of every migration (skipped by level, or
  `needed`). The run starts at the source of the earliest migration with a needed unit and ends at
  `--to` (default 1.0.2). With convergent steps and the level rule this is safe even when parts of
  the installation are at a later release than that source.
- `--from V` overrides the start point. The tool reports when the evidence contradicts it.
- Installation hints (a code checkout's tag, install stamps, the tool's own `state.json`) are
  reported as context and never decide anything.
- `plan` prints the proven floor, the start point, the evidence for both, and every needed step.

## 7. Preflight

Refuse to run (exit 3) when:

- a Hermes process is alive for this installation (pid records with start-time check, lock files,
  OS lock probes on Hermes's own lock files); `--assume-stopped` skips this one check;
- a path under `--home` is a profile home rather than a root home;
- free space is below the estimated stage size plus a margin;
- this Python's SQLite lacks a capability a migration in the run needs: JSON functions, FTS5, the
  trigram tokenizer, or `PRAGMA writable_schema` (used to retire a virtual table whose tokenizer
  is gone);
- the data is newer than 1.0.2, or shows no evidence of any supported release;
- any home holds data older than the 0.20.0 level (for example a dormant profile whose `state.db`
  is below schema 25, or a config stamp below 33). The refusal names every such path. No migration
  carries code for a pre-0.20.0 shape. `--force-older-data` overrides this refusal at the user's
  risk: the run proceeds, steps act only on shapes they recognise, and every path below the floor
  is listed again in the final report as not upgraded;
- the installation is not writable, or `.upgrade/lock` is held.

## 8. Command line and progress

```
hermes-upgrade plan     [--home PATH] [--from V] [--to V] [--json]
hermes-upgrade run      [--home PATH] [--from V] [--to V] [--json] [--assume-stopped] [--force-older-data]
hermes-upgrade status   [--home PATH] [--json]
hermes-upgrade recover  [--home PATH] [--rollback]
hermes-upgrade rollback [--home PATH] [--force]
hermes-upgrade finalize [--home PATH]
```

`--home` defaults to `$HERMES_HOME`, else the platform default. Exit codes: 0 done or nothing to do,
1 a migration failed and was rolled back, 2 usage, 3 preflight refusal, 4 unrecoverable journal.

Progress goes through one `Reporter` interface with three renderers (TTY, plain lines, JSON lines):

```
[migration 18/32] 0.22.1 → 0.22.3  (17 done, 14 left after this one)
  [step 2/5] state.db schema 31 → 32 (profile: work)  63%
  committing 4 paths
[migration 18/32] done
```

Events: `run_started(total)`, `migration_started(index, total, source, target, step_units)`,
`step_started(index, total, title, home)`, `step_progress(done, total)`, `step_finished(skipped)`,
`migration_committed`, `migration_failed`, `run_finished(owed)`. Counts always cover the whole run:
"migrations" is the number between the start point and `--to`; "steps" is the number of step units
of the current migration.

## 9. Platform rules

- File locking: `fcntl.flock` on POSIX, `msvcrt.locking` on Windows; both imported lazily.
- Renames: `os.replace` only, always within one filesystem. No hard links (Android forbids them).
- Directory fsync on POSIX; skipped on Windows, where it is not available.
- Never rely on `/tmp`. A transaction keeps all its working data under `.upgrade/`. The read-only
  commands and checks (`plan`, `status`, detection, preflight) write nothing inside the
  installation: when they must read a store that has a non-empty `-wal` or `-journal`, they copy
  it to a private temporary directory outside the installation and remove the copy afterwards.
- File modes are preserved on POSIX; on Windows the tool does not touch ACLs.
- Paths are handled as `pathlib.Path`; relative paths in the journal are POSIX strings.
- Text files are read and written as UTF-8 with the original newline style and BOM preserved.
- Crash tests use a test-only hook: the environment variable `HERMES_UPGRADE_CRASH_AFTER=<seq>`
  makes the journal call `os._exit(70)` right after fsyncing record `<seq>`; `..._CRASH_IN_OP=<n>`
  exits between the two renames of commit operation `<n>`. This works on every platform.

## 10. Testing

- `tests/engine`: journal, recovery and the crash matrix on toy migrations.
- `tests/routines/<area>`: each routine variant on hand-built inputs.
- `tests/golden`: each migration against golden data, when a pair exists: a home as the real
  release FROM leaves it, and the same home after the real release TO has fully processed it,
  compared as canonical snapshots. The builder that produces the pairs runs historical releases
  inside a sandbox (the real home not mounted, no network). It is a research-time tool and is not
  part of the final tree (rule 1); its output stays as static data: every stage of every lineage
  is committed under `tests/golden/data/`, compressed.
- Platforms: the suite runs in CI on Linux, macOS, Windows (x64 and ARM64) and Termux.
- `tests/chain`: every start release to 1.0.2; a second run changes nothing; from-insensitivity
  (starting earlier than the true release gives the same result); crash matrix over the chain.
- `tests/test_independence.py`: the AST import check of rule 1, over every Python file in the tree.
- Tests never touch a real Hermes home; they build one under `tmp_path`.

Run them with:

```
cd upgrade-tool
UV_CACHE_DIR="$HOME/hermes-scratch/uv-cache" UV_PYTHON_DOWNLOADS=never \
  uv run --python /usr/sbin/python3.14 pytest -q
```
