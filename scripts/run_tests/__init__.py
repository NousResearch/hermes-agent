"""Helpers for scripts/run_tests.sh that run as their own scripts, before any test env.

- ``precompile``: builds the bytecode cache for the sources a test child reads
  as plain ``.pyc`` (run as ``scripts/run_tests/precompile.py``).

The flat ``scripts/run_tests_*.py`` modules predate this folder and move here
when next touched.
"""

__all__: list[str] = []
