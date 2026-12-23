# hermes-upgrade

Standalone Python 3.14+ tool for upgrading Hermes Agent **data**, not the application. It imports
nothing from Hermes. The supported data chain runs from 0.20.0 through 1.0.2. Conversions are
still being implemented: **`run` refuses an incomplete chain before starting any migration.**
Neither override bypasses this check. See the [engine contract](docs/DESIGN.md).

## Usage

Stop Hermes and all its clients, gateways and workers. Keep them stopped until the upgrade or
recovery finishes. A clean preflight means no inspected signal blocked the run, not that no
process can start. Do not run multiple upgrade commands concurrently.

Use the installed `hermes-upgrade` command or `python -m hermes_upgrade`:

```text
hermes-upgrade plan     [--home PATH] [--from V] [--to V] [--json]
hermes-upgrade run      [--home PATH] [--from V] [--to V] [--json] [--no-color]
                        [--assume-stopped] [--force-older-data]
hermes-upgrade status   [--home PATH] [--json]
hermes-upgrade recover  [--home PATH] [--rollback] [--json]
hermes-upgrade rollback [--home PATH] [--force] [--json]
hermes-upgrade finalize [--home PATH] [--json]
```

All commands accept `--tmp-dir PATH` (default: the system temporary directory). Select an existing
writable directory outside the installation and its profiles. Read-only checks briefly place copies
of stores with pending journal data there, readable only by the user. `plan` and `status` never
write inside the installation. Each invocation uses one engine session; a pristine read-only
inspection is a snapshot, not a lock against the first writer. Mutating commands recheck the
installation under the writer lock and actively test writability before changing data.

`--version` prints the tool version, `--help` lists commands, and `--debug` enables tracebacks.
`--home` must name the **root**, never `profiles/<name>`. All profiles are included. Otherwise
`HERMES_HOME` wins, then `~/.hermes` on Linux, macOS and Termux, or `%LOCALAPPDATA%\hermes`
(fallback `~\AppData\Local\hermes`) on Windows. The platform default appends the literal
`HERMES_DATA_DIR_SUFFIX` if set.

1. `plan` is read-only. Check each home's proven data levels, the highest proven release (floor),
   older and too-new paths, start, migration steps and blockers. `--to` defaults to 1.0.2. Releases
   follow **data order**, including 0.22.0 → 0.22.2 → 0.22.1. `--from` overrides automatic selection;
   contradictory evidence blocks `run`. Automatic selection uses the earliest needed step. Where
   predicates are missing, the marker-based start is conservative; needed counts are lower bounds.
   Steps are counted per home for each-home passes. Planning evaluates today's data, not simulated
   output from earlier migrations, so later needed counts are lower bounds. `needed` means a step
   would run; `not-needed` means its predicate found no work; `level` means newer data rules it
   out; `held` means the home is withheld. Missing passes have no predicates and are counted
   separately. The plan lists declared external files for each migration in the selected chain:
   the first location is writable; subsequent locations are read-only fallbacks. A completed plan can
   report blockers and still exit 0.
2. `run` checks liveness, SQLite support, disk space, access and data evidence. `--assume-stopped`
   skips only liveness checks. `--force-older-data` risks proceeding on recognized shapes below
   0.20.0; those paths are reported again as not upgraded. Neither flag allows newer data or a
   complete lack of supported evidence. Progress uses plain lines on pipes or with `--no-color`,
   otherwise terminal updates. The final report groups entries by migration and home:
   - **NOTICES**: work only Hermes can do, even if no conversion was needed. Notices alone exit 0.
   - **DAMAGED**: the named input was left unchanged. Repair it and rerun.
   - **HELD**: the named profile remains at its old release while other eligible homes upgrade.
     Repair the named file and run again. A root hold blocks the migration entirely (exit 3).

   Damaged or held data means the run completed but the installation is **not fully upgraded**
   (exit 8). Do not finalize until you have checked what was left behind.
3. `status` reads the journal without changing it: pending transaction, committed pairs since the
   baseline, retained bytes, backup locations, and external files covered by the baseline. `rollback` and `finalize` list their backups
   before acting, without prompting. If interrupted, `plan` asks for `recover` instead of inspecting a
   half-written tree. Mutating commands recover first. Before commit intent the stage is discarded;
   after intent the commit finishes unless you choose `recover --rollback` to undo that pending
   migration. Interrupted undos resume. A failed step rolls back only its own migration; earlier
   commits remain. Fix the problem and rerun.
4. `rollback` restores the first pre-upgrade image of each changed path since the last `finalize`,
   not just the last migration. It refuses subsequent edits to installation data unless you discard
   them with `--force`. Shared declared external files are different: rollback leaves those that
   were changed or removed alone, reports their paths, and still rolls back the installation.
   `--force` does not override this protection. Directories created for an external file are removed
   when empty. Declared external files use the installation's `.upgrade/txn-*/backup/`; ordinary
   home paths that resolve outside the installation or cross filesystems may instead use a sibling
   `.hermes-upgrade-*/backup/`. `finalize` permanently removes the backups. After that `rollback`
   refuses with “No retained baseline; rollback is unavailable after finalize.”

Directory permission grants take effect before the operations that need them, restrictions
afterward. The plan checks permissions for rename parents, directories being moved or
deleted, and subtrees needed for a copy or seal. If those permissions are insufficient,
the migration refuses before recording commit intent.

A store's recovery files (`-wal`, `-shm`, `-journal`) are the ones beside the database file itself,
also when a link names it from inside the home. They must be regular files; the tool reads nothing
through a link there and reports the store instead. A store reached through a link, or under several
names on Windows, is left alone while a recovery file beside another name may hold changes that are not
in the database. Ordinary data writes follow links even outside the home; replacing one ordinary
hard-link name separates that name. Moves and removals operate on the link entry, not its target.
Readers, writers, and forensic copies see the same staged family. An independently changed
recovery member is refused; a byte-identical replacement is accepted. A forensic copy with
recovery members cannot be moved or removed by its main name alone.

A migration may not leave more unmatched foreign-key values than the original store had. A value that
was already unmatched stays accepted only while its stored type and bytes are unchanged, and only if
every original foreign key on the same columns (or on some of them) left it unmatched too. Renamed
tables and columns that carry such values must be declared; any declaration is validated. Each pass
still checks that its rebuild preserves the rows it intends to keep.

New rollback fingerprints distinguish exact symlink text (for example `./target` from `target`).
Undo restores the original moved entry when still available. When it needs the fallback copy,
it restores bytes, mode, link text and supported timestamps, not the original inode.
File copies preserve logical bytes; on filesystems without reflinks the fallback may allocate
the full logical size of a sparse file.

A migration that cannot repair a staged file or store can abandon that edit and keep its
separately staged diagnostic backup. The original, including any SQLite recovery sidecars,
is not replaced by the failed repair. A recovery pass can retain an unopened, byte-for-byte
forensic copy of the full store family and try repair on a separate staged candidate. A
promoted candidate still has to pass verification before the original is replaced. A failed
promotion leaves the prior staged store usable, including its committed WAL rows. A forensic
copy follows the main file to its actual recovery sidecars and refuses a source with an open
staged writer rather than copying an unstable family. A store
family that the effective user cannot write in place is refused before staging. An unused
sidecar (for example an empty `-wal` beside a DELETE-mode database) does not by itself block
an upgrade. A migration can tighten a sidecar's permissions before opening the store; if the
store keeps that sidecar, the tightened mode is retained. The engine refuses independently
changed recovery bytes or removal of a sidecar needed for recovery. This does not change the
rules for files that the release replaces by rename.

### Machine output

`--json` writes one document to stdout except for `run`, which streams one JSON object per line.
Errors use `event: "error"`, `exit_code`, `error` and `problems`. Human errors go to stderr.

- `plan`: `root`, `homes`, `floor`, `detected` (marker start), `start` (selected), `target`,
  `data` (rows with `home`, `path`, `status`, `level`, `next_change`, `markers`), `below_floor`,
  `too_new`, `unknown`, `conflicts` (each a list of `[home, path]`), `no_evidence`, `allowed`,
  `estimate` (planning caveat), `migrations` and `problems`. Each migration has `source`, `target`,
  `steps` (unit count), `missing_passes` (pass count), `needed_count`, `needed` (known `[home, step]`
  pairs), `counts` (`needed`, `not-needed`, `level`, `held`), `held` (home IDs) and `externals`
  (rows with `id`, `description` and ordered `locations`). Problems have `code`,
  `message`, `paths` and `overridable_by` (null when not overridable). Check `allowed`, not just
  the exit code.
- `run`: `event` identifies progress, including `migration_started` (`migrations_done`,
  `migrations_left`), `step_started` (`steps_done`, `steps_left`), `run_finished` (`completed`,
  `total`, `owed`) and `summary` (`backups`, `backup_locations`, `baseline_size`, `not_upgraded`,
  `notices`, `damaged`, `held`, `complete`, `exit_code`). Each report entry has `migration`, `home`,
  `kind` and `message`; held entries also have `action`. `complete: false` and `exit_code: 8` mean
  damaged or held data. Recovered work appears in `recovered`.
- `status`: `pending`, `committed`, `baseline_size` (bytes), `backup_locations` and `external_files`
  (path strings). `rollback` and `finalize` include the pre-action `backup_locations` and
  `baseline_size` alongside `outcome`. `rollback` also lists `skipped_externals` (paths left
  unchanged). `recover` returns `outcome`, report sections and the affected pair and `owed` if known;
  if it resumes an undo, it also reports any `skipped_externals`.

### Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Success or nothing to do; a plan can list blockers |
| 1 | Failed migration rolled back; previous commits remain |
| 2 | Usage error, including unsupported or reversed releases |
| 3 | Preflight or safety refusal, including missing baseline or changed data |
| 4 | Unrecoverable journal corruption |
| 5 | Incomplete conversion implementation |
| 6 | Unfinished transaction; resolve any reported obstruction and run `recover` |
| 7 | Internal error; use `--debug` for a traceback |
| 8 | Completed with data left behind: damaged input or held homes |
