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
   output from earlier migrations. A completed plan can report blockers and still exit 0.
2. `run` checks liveness, SQLite support, disk space, access and data evidence. `--assume-stopped`
   skips only liveness checks. `--force-older-data` risks proceeding on recognized shapes below
   0.20.0; those paths are reported again as not upgraded. Neither flag allows newer data or a
   complete lack of supported evidence. Progress uses plain lines on pipes or with `--no-color`,
   otherwise terminal updates. The final report lists completed migrations and work owed by Hermes
   by migration and home, including notices even if no conversion was needed.
3. `status` reads the journal without changing it: pending transaction, committed pairs since the
   baseline and retained bytes. If interrupted, `plan` asks for `recover` instead of inspecting a
   half-written tree. Mutating commands recover first. Before commit intent the stage is discarded;
   after intent the commit finishes unless you choose `recover --rollback` to undo that pending
   migration. Interrupted undos resume. A failed step rolls back only its own migration; earlier
   commits remain. Fix the problem and rerun.
4. `rollback` restores the first pre-upgrade image of each changed path since the last `finalize`,
   not just the last migration. It refuses subsequent edits unless you discard them with `--force`.
   Backups live under `<root>/.upgrade/txn-*/backup/` or beside external or cross-filesystem files
   in `.hermes-upgrade-*/backup/`. `finalize` permanently removes them. After that `rollback`
   refuses with “No retained baseline; rollback is unavailable after finalize.”

### Machine output

`--json` writes one document to stdout except for `run`, which streams one JSON object per line.
Errors use `event: "error"`, `exit_code`, `error` and `problems`. Human errors go to stderr.

- `plan`: `root`, `homes`, `floor`, `detected` (marker start), `start` (selected), `target`,
  `data` (rows with `home`, `path`, `status`, `level`, `next_change`, `markers`), `below_floor`,
  `too_new`, `unknown`, `conflicts` (each a list of `[home, path]`), `no_evidence`, `allowed`,
  `migrations` and `problems`. Each migration has `source`, `target`, `steps` (unit count),
  `missing_passes` (pass count), `needed_count` and `needed` (known `[home, step]` pairs). Problems have `code`,
  `message`, `paths` and `overridable_by` (null when not overridable). Check `allowed`, not just
  the exit code.
- `run`: `event` identifies progress, including `migration_started` (`migrations_done`,
  `migrations_left`), `step_started` (`steps_done`, `steps_left`), `run_finished` (`completed`,
  `total`, `owed`) and `summary` (`backups`, `baseline_size`, `not_upgraded`). Recovered work
  appears in `recovered`. Owed entries have `migration`, `home`, `kind`, `message`.
- `status`: `pending`, `committed`, `baseline_size` (bytes). `recover`, `rollback` and `finalize`
  return `outcome`; recovery includes the affected pair and `owed` when applicable.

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
