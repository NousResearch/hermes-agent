"""A lost ``kanban_dispatch_contract`` module must degrade the gate, never dead dispatch.

``hermes_cli.kanban`` imports ``kanban_db_dispatch`` at module load, and that module
imported the contract at load too. A parked autostash or conflict markers in the file
therefore took out every ``hermes kanban`` command, not just the gate. Both import sites
now fall back: dispatch keeps running, the gate reads as not enforced, and one warning
names the loss.

The file is really renamed away, and ``sys.modules`` is poisoned too: an editable
install can expose a second ``hermes_cli`` path, so hiding one copy alone would let the
other answer.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "hermes_cli" / "kanban_dispatch_contract.py"

# Hiding the file is the incident; the sys.modules entry makes the name unresolvable
# whatever other checkout the interpreter can also see.
_POISON = "import sys\nsys.modules['hermes_cli.kanban_dispatch_contract'] = None\n"


@pytest.fixture
def without_contract():
    """Run with the contract module renamed away, restoring it afterwards."""
    hidden = CONTRACT.with_suffix(".py.hidden")
    os.replace(CONTRACT, hidden)
    try:
        yield
    finally:
        os.replace(hidden, CONTRACT)


def _run(code: str) -> subprocess.CompletedProcess:
    # PYTHONPATH pins the tree under test ahead of the shared venv's install.
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run(
        [sys.executable, "-c", _POISON + code], cwd=ROOT, capture_output=True, text=True,
        timeout=120, check=False, env=env,
    )


def test_kanban_imports_and_the_gate_reads_off_with_one_warning(without_contract):
    result = _run(
        "import hermes_cli.kanban\n"
        "import hermes_cli.kanban_db_dispatch as d\n"
        "print('first', d._kbdc.refuse_dispatch(None, 't1'))\n"
        "print('second', d._kbdc.refuse_dispatch(None, 't2'))\n"
    )
    assert result.returncode == 0, result.stderr
    assert "first False" in result.stdout and "second False" in result.stdout
    # One warning for the process, not one per card.
    assert result.stderr.count("NOT enforced") == 1


def test_prerequisite_labels_fail_closed_instead_of_raising(without_contract):
    """The shared fence still parses; a contract-only label just reads as unknown."""
    result = _run(
        "from hermes_cli import kanban_prereqs as kp\n"
        "print(kp._is_dispatch_contract_label('live data'))\n"
        "print(kp._is_dispatch_contract_label('nonsense'))\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["False", "False"]
