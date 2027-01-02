"""``hermes_sdk`` imports with pydantic alone, and never Hermes' private packages.

A plugin imports the SDK in environments that lack the rest of Hermes' dependencies. Core names the
SDK offers lazily, inside a function or a module ``__getattr__``, are outside this contract.
"""

import json
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# pydantic, the SDK's one dependency, and what it requires in turn.
ALLOWED = ("pydantic", "pydantic_core", "annotated_types", "typing_extensions", "typing_inspection")

# Refuses every other installed or Hermes package by name: all dependencies share one site-packages.
_PROBE = """
import importlib, json, pkgutil, sys
from importlib.machinery import PathFinder

repo, allowed, folders = json.loads(sys.argv[1])
refused, core = [], []


class Refuse:
    def find_spec(self, name, path=None, target=None):
        top = name.split(".")[0]
        if top in allowed or PathFinder.find_spec(top, [repo, *folders]) is None:
            return None
        refused.append(top)
        if PathFinder.find_spec(top, [repo]):
            core.append(name)
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)


sys.path += folders
sys.meta_path.insert(0, Refuse())
import hermes_sdk

for module in pkgutil.iter_modules(hermes_sdk.__path__):
    importlib.import_module(f"hermes_sdk.{module.name}")
try:
    import ruamel.yaml
except ModuleNotFoundError:
    print(json.dumps({"core": core, "ruamel": refused.count("ruamel")}))
"""


def test_sdk_imports_with_only_its_declared_dependency():
    folders = sorted({str(Path(spec.origin).parents[1 if spec.submodule_search_locations else 0])
                      for spec in map(find_spec, ALLOWED)})

    done = subprocess.run([sys.executable, "-S", "-P", "-c", _PROBE, json.dumps([str(REPO), ["hermes_sdk", *ALLOWED], folders])],
                          env={**os.environ, "PYTHONPATH": str(REPO)}, cwd=REPO.parent, capture_output=True, text=True,
                          encoding="utf-8", timeout=120, check=False)

    assert done.returncode == 0, done.stderr
    # ``core`` also names an import the SDK would swallow in a try/except. The probe's own
    # ``import ruamel.yaml`` is the one refusal of an installed package that proves the refusal works.
    assert json.loads(done.stdout) == {"core": [], "ruamel": 1}
