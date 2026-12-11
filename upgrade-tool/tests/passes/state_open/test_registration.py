"""An incomplete distribution may omit modules, never broken dependencies."""

import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from hermes_upgrade.passes import plan, registry


def test_manifest() -> None:
    assert plan.LOAD.keys() == plan.PASSES.keys()
    assert any(step.id == "state-open" for step in registry.steps("0.23.1"))


@pytest.mark.parametrize("broken", [False, True])
def test_zip_import(tmp_path: Path, broken: bool) -> None:
    src = Path(plan.__file__).resolve().parents[2]
    archive = tmp_path / "app.zip"
    with ZipFile(archive, "w") as bundle:
        for path in (src / "hermes_upgrade").rglob("*.py"):
            if path.name != "state_open.py":
                bundle.write(path, path.relative_to(src).as_posix())
        if broken:
            bundle.writestr("hermes_upgrade/passes/state_open.py", "import missing_dependency_for_test")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from hermes_upgrade.passes import registry; "
            "assert 'state-open' in registry.coverage()['0.23.1'].missing_passes",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(archive)},
        capture_output=True,
        text=True,
    )
    if broken:
        assert result.returncode and "missing_dependency_for_test" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
