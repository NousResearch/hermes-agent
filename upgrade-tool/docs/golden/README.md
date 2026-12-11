# Golden homes

A **lineage** starts with a small installation (root and `profiles/fixture`) seeded by one
real release. Each later release processes the previous result, never a fresh seed. A **stage**
is the installation after one release, including the seed itself. The 33 lineages have 561
stages in data order: notably **0.22.2 precedes 0.22.1**.

The research builder ran the real releases offline in a sandbox. It is intentionally not shipped.
The four unedited reports here record the [matrix and effects](SUMMARY.md), [settle calls](DRIVER.md),
[environments](ENVIRONMENTS.md) and [same-input replays](VOLATILE.md). Their references to logs,
patches, replays and builder paths refer to the external research tree.

Two identical successive snapshots establish a fixed point **of this driver on these fixtures**,
not of every Hermes surface. It exercised local migration and store APIs, not complete services,
Electron, the dashboard, external auth or inference. Release code may catch errors internally.
Some APIs and seed events were absent in early releases. For example, early cron `_connect` calls
opened empty files without the transaction wrapper that initialized tables. A new table in a later
snapshot need not imply a new conversion. An unchanged pair cannot rule out work on dormant,
partially converted or larger data. Independent seeds are not byte-reproducible.

## Tests

From `upgrade-tool/`, run `uv run pytest tests/golden`. Integrity checks every tar and every
canonical snapshot by default. For a test alongside the harness:

```python
import pytest
from harness import assert_matches, pairs, stage


@pytest.mark.parametrize("seed,before,after", pairs("0.23.1"))
def test_config(seed, before, after, tmp_path):
    root = stage(seed, before, tmp_path)  # empty destination; returns tmp_path/home
    # Apply the pass under test to both homes here.
    assert_matches(root, seed, after, data=["config.yaml", "backups/config/*"])
```

`compare` takes the same arguments and returns a list of differences, actual first. Use POSIX
home-relative paths or globs such as `kanban/boards/*/kanban.db`; `data=["**"]` includes the
whole installation. `expected(seed, release)` is a shared, read-only-by-convention session cache.
Close writers and checkpoint stores first: immutable read-only SQLite reads reject a nonempty WAL.

`dump.py` preserves file kinds, modes and link spelling. SQLite magic takes precedence; otherwise
strict UTF-8 means text (BOM and line endings retained), and undecodable bytes are hashed.
SQLite comparison includes catalog root pages, DDL and typed row multisets including FTS shadows,
not physical page layout. Only `masks.py`'s incoming-pair fields vary: a generation UUID, message
UIDs, an import time and specific backup filename timestamps. Backup contents, modes and counts
still match per home. A seed stage has no incoming pair and no masks.

## Re-import

```sh
python3.14 tests/golden/import_stages.py /path/to/lineages
```

The importer reads the release order from the original `SUMMARY.md` matrix header. It compresses
each unchanged `home.tar` with XZ preset 6, verifies a lossless round trip and compares the unpacked
canonical JSON byte for byte with `snapshot.json`. The manifest records sizes and SHA-256 digests.
Re-running checks existing bytes; pass `--overwrite` only to replace differing output deliberately.
No historical code or sandbox is needed. Use a filesystem that supports the archived POSIX modes.
