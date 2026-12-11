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
SQLite comparison includes catalog root pages, DDL and typed row multisets including FTS shadows.
Incoming-pair masks cover only the measured SQL cells, initial install UUID, auth save timestamp,
skill inode and ctime, and timestamped backup names. Only three measured 0.21.3 home/lineage cases
allow the middle of three saves to be absent; surviving contents and supported modes still match.
Seed stages have no incoming masks. Persisted environment paths are not masked.

## Re-import

```sh
python3.14 tests/golden/import_stages.py /path/to/lineages3
```

The importer reads release order from `SUMMARY.md`, cross-checks `COVERAGE.md` against the
builder's `coverage.json`, compresses each unchanged `home.tar` with XZ preset 6, verifies a
lossless round trip and compares the unpacked canonical JSON byte for byte with `snapshot.json`.
The manifest records lineage metadata, ordered stages, sizes, SHA-256 digests and the negative trial.
Re-running checks existing bytes; pass `--overwrite` only to replace differing output deliberately.
No historical code or sandbox is needed.
