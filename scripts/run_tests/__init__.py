"""Helpers for scripts/run_tests.sh.

- ``precompile``: builds the bytecode cache for the sources a test child reads
  as plain ``.pyc`` (run as ``scripts/run_tests/precompile.py``, before any test env).
- ``checkout_homes``: the runner parent's check for a Hermes home seeded inside
  the checkout (imported by ``scripts/run_tests_parallel.py``).

The flat ``scripts/run_tests_*.py`` modules predate this folder and move here
when next touched.
"""

__all__: list[str] = []
