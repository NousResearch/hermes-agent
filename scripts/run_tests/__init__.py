"""Helpers for scripts/run_tests.sh that run as their own scripts, before any test env.

- ``evidence``: the bounded output tail kept when a run collects nothing
  (imported by ``scripts/run_tests_parallel.py`` and ``scripts/run_tests_pooled.py``).
- ``node_ids``: translates positional pytest selectors before file discovery.
- ``precompile``: builds the bytecode cache for the sources a test child reads
  as plain ``.pyc`` (run as ``scripts/run_tests/precompile.py``).
- ``quarantine``: quarantine-manifest CLI flags, file selection, and JUnit
  collector setup (imported by ``scripts/run_tests_parallel.py``).
- ``split``: plans the ``-k`` chunks a slow file runs in under ``--split-over``
  (imported by ``scripts/run_tests_parallel.py``).
- ``slots``: one slot of the machine-wide worker-slot pool per pytest process
  (imported by ``scripts/run_tests_parallel.py`` and ``scripts/run_tests_pooled.py``).

The flat ``scripts/run_tests_*.py`` modules predate this folder and move here
when next touched.
"""

__all__: list[str] = []
