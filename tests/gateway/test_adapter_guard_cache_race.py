"""Regression tests for the adapter-guard cache race (empty ``ERROR:`` flake).

CI runs the suite as ~96 concurrent per-file pytest subprocesses and does NOT
install ``filelock``, so ``tests/gateway/conftest.py::pytest_configure`` runs
its cache read/write completely lock-free there. The original code published
the verdict with ``Path.write_text`` (open-truncate-write): a sibling process
reading between the truncate and the write saw an empty file and raised
``pytest.UsageError("")`` — surfacing in the flaky-retry frames as a bare
``ERROR:`` with no message on healthy ``tests/gateway/relay/*`` files
(e.g. CI runs 32930243538, 32932008269 on 2026-08-26).

``_read_guard_cache`` treats empty cache files as a miss, never as a violation verdict.
"""

from tests.gateway import conftest as gw_conftest


class TestReadGuardCache:

    def test_empty_file_is_a_miss_not_a_violation(self, tmp_path):
        """A torn/empty cache must be treated as absent. Before the fix this
        exact state produced ``UsageError("")`` — the empty ``ERROR:`` flake."""
        f = tmp_path / "gw-adapter-guard-cafe"
        f.write_text("", encoding="utf-8")
        assert gw_conftest._read_guard_cache(f) is None
        f.write_text("\n  \n", encoding="utf-8")
        assert gw_conftest._read_guard_cache(f) is None
