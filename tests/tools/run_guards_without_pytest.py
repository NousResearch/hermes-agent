"""stdlib shim: run the pytest-shaped guard tests without pytest installed.

Supplies tmp_path from tempfile for any test whose signature asks for it, and runs against the
INSTALLED modules - which is the only form that proves the wiring, per the commit's own note
("all pass against the INSTALLED modules").
"""
import importlib.util
import inspect
import os
import pathlib
import sys
import tempfile

sys.path.insert(0, os.getcwd())          # the repo root, so `tools.<module>` resolves

PATH = os.path.join("tests", "tools", "test_skill_index_and_ceiling_guards.py")
spec = importlib.util.spec_from_file_location("guard_tests", PATH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

passed = failed = 0
for name in sorted(vars(mod)):
    fn = getattr(mod, name)
    if not name.startswith("test_") or not callable(fn):
        continue
    wants_tmp = "tmp_path" in inspect.signature(fn).parameters
    try:
        if wants_tmp:
            with tempfile.TemporaryDirectory() as td:
                fn(pathlib.Path(td))
        else:
            fn()
        print(f"  PASS  {name}")
        passed += 1
    except Exception as exc:  # a runner reports; it does not judge
        print(f"  FAIL  {name}: {type(exc).__name__}: {str(exc)[:100]}")
        failed += 1

print(f"  ---- {passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
