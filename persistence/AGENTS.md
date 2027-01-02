# persistence/ — the storage interface and its SQLite backend

Applies on top of the root `AGENTS.md`. Long-form: `apps/docs/content/en/developer-guide/session-storage.md`
(§ Making storage changes).

## Shape

`persistence/core/` and the capability folders (`conversation/`, `authority/`, `gateway/`,
`housekeeping/`, `workers/`) hold the contracts: `Protocol` repositories with typed records, the error
taxonomy (`core/errors.py`) and `StoreAdmin` (`core/admin.py`). They import no driver and no backend.
`persistence/sqlite/` implements them; `tests/contracts/_reference/` is a second, in-memory
implementation. Callers reach a store only through `persistence_assembly.py`.

## Opening a store

- **Your own process's profile:** `open_persistence(profile_scope(...))`.
- **Another process's or another profile's store:** `open_persistence_reader(target, patience_s=...)`.
  It never creates, migrates or repairs; keep the caller's existing timeout as `patience_s`. Never
  `open_persistence` on a store another process owns.
- **File-level checks on a store with no live owner** (snapshots, restores, a home being removed):
  `open_store_admin(path, read_only=True)`. It returns `AdminUnsupported` on a backend without physical
  admin; the caller handles that answer.
- A reader may create SQLite `-wal`/`-shm` files beside the store. That is expected; never reproduce an
  `immutable=1` open, which is only safe when nothing writes the file.

## Adding what a caller needs

- **Missing data is a missing verb.** Add it to the `Protocol` that owns the table, implement it in
  `persistence/sqlite/` and in `tests/contracts/_reference/`, and add a contract test under
  `tests/contracts/<area>/`; the `backend` fixture runs it on both.
- **File-level verbs** (schema version, table list, integrity) go on `StoreAdmin`, SQLite only: the
  contract test gates on `backend.capabilities.physical_admin` like
  `tests/contracts/core/test_admin_doors_contract.py`.
- **Errors are typed:** raise from `core/errors.py`, never a bare `sqlite3.Error` across the boundary;
  callers keep their own answer per case (missing file, locked store, unreadable store, missing table).

## Changing the schema

- Only the backend creates or alters tables, triggers and columns: the core schema in `SCHEMA_SQL` and
  `SCHEMA_VERSION` (`persistence/sqlite/_schema_ddl.py`), and the initializer of the module that owns a
  feature's tables (for example `persistence/sqlite/gateway/_hosted_rooms_schema.py`). Change a table
  where it is already declared.
- A new core column needs only its line in `SCHEMA_SQL`: `_reconcile_columns` adds it to existing stores,
  and `SCHEMA_VERSION` moves for data migrations, not for a column. An index on such a column goes in
  `DEFERRED_INDEX_SQL`, which runs after the columns exist; in `SCHEMA_SQL` it fails on older stores.
- Before merging a schema change, open a store from the previous release with the new code, read-only
  and read-write.
- A table whose `CREATE` statement builds its name at run time goes in `_RUNTIME_TABLES` in
  `scripts/ci/check_backend_imports.py`. `tests/scripts/test_check_backend_imports.py` names any table a
  fresh store ends up with that the set misses; a table that exists only during a migration (a rename
  target) never reaches that store, so add its name by hand.

## The guard

`scripts/check --only backend-imports` (also in CI) checks Python files outside this folder,
`persistence_assembly.py` and `tests`. It fails one that imports `persistence.sqlite`, and, outside
`evals/` and `scripts/desktop_rig/` (harnesses that inspect stores from outside on purpose), one that
opens state.db with `sqlite3`, `connect_tracked` or `open_db` or runs SQL on its tables.
Inside `persistence/sqlite/` it fails a new read of the process home (`_HOME_READERS`) that `_HOME_READS`
does not list with a reason: a store reads only beside its own profile folder.
`scripts/ci/state_db_access_allowlist.tsv` lists the files still moving onto the interface; a new line needs a persistence owner's review, and a
listed file that stops offending fails the run until its line is removed.
