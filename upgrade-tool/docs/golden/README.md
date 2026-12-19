# Golden homes

These are static test fixtures from real releases run offline in a sandbox. The builder is
intentionally not included. A **lineage** starts at release S; each later release receives the
preceding result. A **stage** is the resulting home after a release, including S itself. Order is
by data, not version: 0.22.2 precedes 0.22.1.

The 66 positive lineages have 1,122 stages, all present. The 33 **rich** lineages named S start
with root and `profiles/fixture`, authored config and comments, fake credentials, user skill,
routing and session history, delivery and cron data, etc. The 33 **fresh** lineages named
`fresh-S` start with an empty root, no profile and no seed files. They show startup creations.
The extra `negative-duplicate/0.21.5.tar.xz` is a separate rejected trial: 0.21.6 raised
`InvalidUserConfigError` on duplicate profile YAML. There is no successful successor for that
trial. The normal 0.21.5 lineage uses different input. Eleven fresh histories at 0.21.4 needed
a reopen after a missing FTS savepoint; the published stages converged after recovery.

## What the evidence covers

[RESULT](RESULT.txt), [matrix](SUMMARY.md), [settle calls](DRIVER.md), [coverage](COVERAGE.md),
[environments](ENVIRONMENTS.md) and [replays](VOLATILE.md) are builder reports with host paths
redacted. References to scripts, logs, pilots and patches point outside this repository.
Two successive identical snapshots establish a fixed point of this driver on these small inputs,
not of every Hermes surface. No live platform, inference, GUI, outbound messaging, plugin install
or job dispatch was exercised. The driver stubbed some startup activity and fixed a channel clock.

**79 of 205 routines** have a witnessed predecessor input; **126 are unverified**. An opener
need not mutate, and even a witness need not exercise every branch. Absence of a difference proves
nothing for a routine without a witness. Source settlement may already have consumed its input.

Driver passes exercised / planned, in data order (floor plan inferred from 0.20.1). Failures are
counted separately: one failed pass at 0.21.4, none elsewhere.

| Release | Passes | Release | Passes | Release | Passes |
|---|---:|---|---:|---|---:|
|0.20.0|26/36|0.21.4|42/64|0.22.7|45/72|
|0.20.1|27/37|0.21.5|44/67|0.23.0|45/72|
|0.20.2|27/38|0.21.6|43/70|0.23.1|46/73|
|0.20.3|27/39|0.21.7|43/69|0.23.2|47/76|
|0.20.4|31/43|0.22.0|43/69|0.23.3|47/76|
|0.20.5|31/43|0.22.2|43/69|0.23.4|47/76|
|0.20.6|32/46|0.22.1|45/72|0.23.5|47/76|
|0.21.0|38/53|0.22.3|45/72|0.23.6|47/76|
|0.21.1|38/56|0.22.4|45/72|1.0.0|47/77|
|0.21.2|40/60|0.22.5|45/71|1.0.1|47/78|
|0.21.3|40/61|0.22.6|45/72|1.0.2|47/78|

## Tests

From `upgrade-tool/`, run `uv run pytest tests/golden`. Integrity checks every tar and every
canonical snapshot by default, including the negative trial. Example for a test alongside the harness:

```python
import pytest
from harness import assert_matches, pairs, stage


@pytest.mark.parametrize("name,before,after", pairs("0.23.1", kind="rich"))
def test_config(name, before, after, tmp_path):
    root = stage(name, before, tmp_path)  # empty destination; returns tmp_path/home
    # Apply the pass under test to both homes here.
    assert_matches(root, name, after, data=["config.yaml", "backups/config/*"])
```

`lineages(kind=None)` returns records with `name`, `kind`, `seed`. `pairs(target)` includes both
kinds; each triple also exposes `.kind`. Use `kind="rich"` for tests requiring seeded files or a
profile. `witnesses(routine_id)` returns only published triples, or `[]`. `expected(name, release)`
is a shared, read-only-by-convention session cache. `compare` takes the same arguments as
`assert_matches` and returns differences, actual first. Use POSIX home-relative paths or globs;
`data=["**"]` includes everything. Close writers and checkpoint stores first: immutable read-only
SQLite reads reject a nonempty WAL.

`dump.py` preserves file kinds, modes and link spelling. SQLite magic takes precedence; otherwise
strict UTF-8 means text (BOM and line endings retained), and undecodable bytes are hashed. Where
POSIX modes cannot be represented, integrity uses tar member modes and comparisons omit modes.
SQLite comparison includes catalog root pages, DDL and typed rows including FTS shadows (see
`fts="logical"` under 'Comparing one pass' for indexes a pass builds). Each table
records primary-key columns in key order or, for unkeyed tables, rowids aligned with its sorted rows.
The store's `pragmas` include `user_version`, `application_id`, `page_size`, `auto_vacuum`, `encoding`
and `journal_mode`. Header bytes 18–19 distinguish WAL from rollback format (called `delete`, not
a claim about transient truncate/persist settings). The volatile `PRAGMA schema_version` is omitted;
the application **table** `schema_version` is still compared.
Incoming-pair masks cover only the measured SQL cells, initial install UUID, auth save timestamp,
skill inode and ctime, and timestamped backup names. Only three measured 0.21.3 home/lineage cases
allow the middle of three saves to be absent; surviving contents and supported modes still match.
Seed stages have no incoming masks. Persisted environment paths are not masked.

## Comparing one pass

`pass_pairs(pass_id, target)` returns the `Pair` triples for which the driver actually completed
that pass. DRIVER.md gives **release-wide** status, not per-lineage execution. `passes.json`
intersects that status with `DONE` records from the published target logs, including successful
retries at 0.21.4. For example, entering 0.23.1 there are 48 state-open pairs but only 24 room-open
pairs. This is separate from `witnesses(routine_id)`: opening a store does not prove a particular
legacy input was present. **When there is no witness, hand-built fixtures derived from the tagged
code are the only proof. Say so in the pass report.**

Use `differences(root, name, release, data=[...])` instead of parsing `compare` strings. Each
`Difference` identifies `kind`, `home` (`root` or `profile:fixture`), home-relative `path`, and
where relevant `object_type`, `object_name`, `table`, `key`, `columns` (shortened actual/expected
pairs) or `actual` and `expected`. `.format()` renders a diagnostic. Records are uncapped, ordered
by path, then settings, catalog objects and keyed rows. The legacy `compare` still groups rows.

`Owned(path)` grants the whole file in every home. Partial grants select **only** the named
pieces. `objects` matches schema object names, including indexes, views and triggers; `tables`
matches table rows, not their DDL. Both accept case-sensitive globs. `columns` restricts a named
table to changed cells, not row insertion/deletion. `rows` maps table names to predicates on the
actual row (expected for a missing row); use immutable keys. `pragmas` selects settings and
`metadata=True` includes file presence, type and mode. Grants combine by union. `d.partition(owned)`
returns the owned and remaining parts of one difference. Source checks are strict: an earlier
release's creation masks must not hide a change by this pass.

### state-open, 0.23.0 → 0.23.1

This example uses `execute` from the state-open test and **the rich 0.23.0 seed**. The target is
settled after *all* passes. In particular delivery-ledger, room-open and room-policy own
`delivery_obligations`, `hosted_room_owed_revokes`, their indexes and room policy data, not
state-open (DRIVER.md:1651–1657). Do not remove those tables from the source check.

```python
import harness as h

name, before, after = '0.23.0', '0.23.0', '0.23.1'
root = h.stage(name, before, tmp_path)
execute(root)
owned = [h.Owned('cache/schema_columns.json'),
         h.Owned('state.db', objects=['messages_display_revision_update'],
                 tables=['schema_version', 'sessions', 'state_meta'],
                 columns={'messages': ['active', 'compacted', 'display_kind', 'display_metadata']},
                 pragmas=['*'], metadata=True)]
h.assert_owned_matches(root, name, after, owned=owned)

# The trigger invalidates this identity; display-read later restores it (DRIVER.md:1670).
# Neither settled stage is an oracle for its intermediate value. Check it explicitly.
transient = h.Owned('state.db', columns={'messages': ['display_identity']},
                    rows={'messages': lambda r: r['id'] == 9})
actual = h.snapshot(root)
for path in ('state.db', 'profiles/fixture/state.db'):
    rows = actual[path]['tables']['messages']['rows']
    assert next(r for r in rows if r['id'] == 9)['display_identity'] is None
engine = [h.Owned('.upgrade'), h.Owned('.upgrade/**')]  # transaction evidence, tested separately
h.assert_rest_untouched(root, name, before, owned=[*owned, transient, *engine])
```

The second assertion compares every other file, object, setting and cell to the source, including
other message identities. Do not copy fixture-specific row IDs across lineages. For **creation**,
start from a disposable `fresh-0.23.0/0.23.0` without `state.db` or its cache. Compare against
the target diagonal, excluding the other pass's `delivery_obligations` objects by owning table:

```python
from datetime import UTC, datetime

root = h.stage('fresh-0.23.0', before, tmp_path / 'creation')
(root / 'state.db').unlink()
(root / 'cache/schema_columns.json').unlink()
start = datetime.now(UTC)
execute(root)
end = datetime.now(UTC)
ref = h.expected('fresh-0.23.1', after)['state.db']
names = [r['name'] for r in ref['sqlite_master'] if r['tbl_name'] != 'delivery_obligations']
created = [h.Owned('state.db', objects=names, tables=set(ref['tables']) - {'delivery_obligations'},
                   pragmas=['*'], metadata=True), h.Owned('cache/schema_columns.json')]
# The pass builds both FTS5 indexes with this host's SQLite: compare them logically (below).
h.assert_owned_matches(root, 'fresh-0.23.1', after, owned=created, created=True, run=(start, end),
                       fts='logical')
```

### FTS5 index pages: `fts="logical"`

FTS5 shadow pages (`<name>_data`, `<name>_idx`) are written by the SQLite that builds the index,
and their bytes differ between SQLite versions (e.g. an empty index's structure record on Termux).
The golden pages came from the builder's SQLite. When the pass under test **creates or rebuilds** an
FTS5 index, pass `fts="logical"` to `assert_owned_matches`, `compare`, `differences`,
`assert_matches` or `expected`/`snapshot`. On both sides, each FTS5 table's `<name>_data` then holds
its token postings (`fts5vocab` instance rows keyed by `term`, `doc`, `col`, `offset`) and
`<name>_idx` the outcomes of FTS5's `integrity-check` (with `rank=1`, so an external-content index
is checked against its content) and of reading the postings: `ok` or the `SQLITE_CORRUPT*` code
with which SQLite rejected the index. Postings that cannot be read are one `unreadable` row, never
an empty index. Any other failure (interrupted, busy, out of memory, no FTS5 module) means the check
did not run: it raises `FtsCheckUnavailable` naming the store, table and check, and is never
compared or cached; so does a cleanup that fails after it (the check's diagnostic is kept, the
cleanup's failure added as a note). The golden side must also have readable postings. A table is
FTS5 when its declaration names the `fts5` module, read with SQLite's own token rules (comments,
quoting, a BOM before a token; only TAB/LF/FF/CR/space start whitespace, while U+00A0 and other
non-ASCII characters are part of a name). Such a table needs SQLite to classify it as virtual and its
`_data`, `_idx` and `_config` as shadow tables (read with the direct `PRAGMA main.table_list`, never
a `pragma_*` table-valued name that a user table, `pragma_table_list` say, can shadow): a missing
or misclassified one raises `FtsCheckUnavailable` before any row is read, as does a failure to
read the table's own rows, so a damaged index is never returned as an unchecked byte dump. A virtual
table that SQLite gives `_data`/`_idx` shadows but whose declaration is not read as `fts5` raises
too. Ordinary or orphaned tables with those suffixes, and other modules' shadows (fts4, rtree), keep
their bytes. The check runs on a private copy; the store is never opened for writing. Schema text
and catalog rows,
the virtual table's content, `_docsize` and `_config` are still compared exactly, and ownership
grants keep using the shadow table names. The default (`fts="bytes"`) is the canonical dump pinned
by `manifest.json`. `assert_rest_untouched` has no such option: an index the pass does not own must
keep the source's own bytes.

`generated(name, release)` identifies creation sites, not every stored ID. Without `created=True`,
the usual replay rules apply. With it, validators replace equality for those fields only. Pass an
inclusive aware UTC interval; an owned generated timestamp fails without one. VOLATILE.md:33–34,
162–171 documents generation UUID4 hex, install UUID hex and auth save clocks. The state-open
entry (DRIVER.md:1630) and fresh state images supply the creation context. The store instance UUID4,
UTC creation clock and positive application ID are creation contracts, **not** extra replay masks.
Neither report specifies an application-ID derivation, so the harness does not infer a formula;
keep any release-specific relationship check in the pass test. Carried values compare exactly.

When every pass exists, the final migration acceptance is `compare(root, name, after, data=['**'])`
returning `[]` on the complete installation image, without ownership filters. Separate engine
transaction artifacts from the image first; `compare` does not silently ignore them.

## Re-import

```sh
python3.14 tests/golden/import_stages.py /path/to/lineages3
python3.14 tests/golden/pass_evidence.py /path/to/lineages3/logs
```

To re-derive only the snapshot hashes from the committed archives, use
`python3.14 tests/golden/import_stages.py --refresh`. It checks every source tar hash and the
original builder projection before replacing the manifest. No historical release is needed.

The importer reads release order from `SUMMARY.md`, cross-checks `COVERAGE.md` against the
builder's `coverage.json`, compresses each unchanged `home.tar` with XZ preset 6, verifies a
lossless round trip and compares the original projection byte for byte with `snapshot.json`.
The manifest retains its `builder_sha256` alongside the enriched snapshot size and SHA-256.
The manifest records lineage metadata, ordered stages, sizes, SHA-256 digests and the negative trial.
Re-running checks existing bytes; pass `--overwrite` only to replace differing output deliberately.
No historical code or sandbox is needed.
