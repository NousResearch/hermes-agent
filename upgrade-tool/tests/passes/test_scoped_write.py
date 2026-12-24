"""SK03: a scoped write failure discards only this action's staged work, never an earlier pass's staged
state of the same path (coordinator ruling); when that state cannot be put back the pair rolls back.

Each case runs one real engine pair: an earlier step stages the path successfully, then the pass under
test fails to write it (an injected overlay `View.write_bytes` error, before the stage is modified, or
after it when the earlier stage must be rewritten). tests/engine/test_savepoint.py has every earlier edit.
"""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import yaml

from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api, staging
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.registry import steps

CONFIG = "config.yaml"
STOCK = "skills/.bundled_manifest"
PRIOR = b"keep: prior-step\ntoolsets: [homeassistant]\n"

CASES = {
    # pass: (source, target, plugin dir, path, seed bytes, prior image, failing payload marker)
    "left-core": ("0.21.5", "0.21.6", "homeassistant", CONFIG, b"keep: original\n", PRIOR, b"_installed:"),
    "plugin-defaults": ("1.0.1", "1.0.2", "google", CONFIG, b"keep: original\n", PRIOR, b"_installed:"),
    "skills-stock": ("1.0.1", "1.0.2", None, STOCK, b"gone:x\nother:y\n", b"gone:x\n", b""),
}


def clean_machine():
    machine = replace(Machine.current(), hermes_env=lambda _: None, managed_file=lambda _: None,
                      host_file=lambda _: None, umask=0o022)
    return patch.object(Machine, "current", return_value=machine)


def failing(path: str, marker: bytes, *, restore_fails: bool = False):
    original = View.write_bytes
    seen = []

    def write(view, rel, data):
        if view.id == "root" and rel == path and marker in data and data not in (PRIOR, b"gone:x\n"):
            if restore_fails:
                original(view, rel, b"x: partial\n")
            seen.append(data)
            raise PermissionError("synthetic stage failure")
        return original(view, rel, data)

    allocate = staging.create_private_file

    def create(target):
        if seen and target.name.startswith(".restore-"):
            raise PermissionError("synthetic failure putting the earlier stage back")
        return allocate(target)

    @contextmanager
    def patched():
        with patch.object(View, "write_bytes", write), patch.object(staging, "create_private_file", create):
            yield

    return patched()


def seed(root: Path, name: str) -> tuple[Path, Path]:
    _, _, plugin, path, data, _, _ = CASES[name]
    profile = root / "profiles/p"
    for home in (root, profile):
        (home / path).parent.mkdir(parents=True, exist_ok=True)
        (home / path).write_bytes(data)
        if plugin:
            (home / "plugins" / plugin).mkdir(parents=True)
    return root / path, profile / path


def capture_fails(path: str, writes: list):
    # The pass's own reads succeed; only the savepoint of the staged image fails, so no write of the
    # path has been attempted when it does.
    savepoint, write = View.savepoint, View.write_bytes

    def failing_savepoint(view, rel):
        if view.id == "root" and rel == path:
            raise PermissionError("synthetic failure capturing the staged image")
        return savepoint(view, rel)

    def counting_write(view, rel, data):
        if rel == path and data not in (PRIOR, b"gone:x\n"):
            writes.append(view.id)
        return write(view, rel, data)

    return patch.multiple(View, savepoint=failing_savepoint, write_bytes=counting_write)


def execute(root: Path, name: str, patcher=None, **kw):
    source, target, _, path, _, prior, marker = CASES[name]
    first = api.Step("prior-fixture", "Earlier successful step", "each-home", lambda _: True,
                     lambda ctx: ctx.home.write_bytes(path, prior))
    chosen = next(step for step in steps(target) if step.id == name)
    installation = discover(root)
    with clean_machine(), patcher or failing(path, marker, **kw):
        result = run(installation, [api.Migration(source, target, (first, chosen))],
                     evidence=detect(installation), reporter=Mock(spec=api.Reporter))
    return [(o.home, o.kind) for o in result.owed]


@pytest.mark.parametrize("name", list(CASES))
def test_failure_keeps_the_earlier_stage(tmp_path, name):
    root_file, profile_file = seed(tmp_path, name)
    owed = execute(tmp_path, name)
    assert owed == [("root", "damaged")]
    # The earlier step's committed image survives the pass's failed write; it is not the disk preimage.
    assert root_file.read_bytes() == CASES[name][5]
    if name == "skills-stock":
        assert profile_file.read_bytes() == b""
    else:  # the profile converts from its own earlier stage
        converted = yaml.safe_load(profile_file.read_bytes())
        assert converted["keep"] == "prior-step" and any(k.endswith("_installed") for k in converted)


@pytest.mark.parametrize("name", list(CASES))
def test_failure_that_cannot_restore_rolls_back(tmp_path, name):
    root_file, profile_file = seed(tmp_path, name)
    before = root_file.read_bytes(), profile_file.read_bytes()
    with pytest.raises(MigrationRolledBackError):
        execute(tmp_path, name, restore_fails=True)
    assert (root_file.read_bytes(), profile_file.read_bytes()) == before


@pytest.mark.parametrize("name", list(CASES))
def test_capture_failure_before_any_write_is_scoped(tmp_path, name):
    # SK03 (review witness fix2_edges 13-15): capturing the image fails before anything is touched. The
    # action is reported and skipped for that home only; no rollback, the healthy profile still runs.
    root_file, profile_file = seed(tmp_path, name)
    writes = []
    owed = execute(tmp_path, name, patcher=capture_fails(CASES[name][3], writes))
    assert owed == [("root", "damaged")]
    assert "root" not in writes and root_file.read_bytes() == CASES[name][5]  # the earlier stage stays
    if name == "skills-stock":
        assert profile_file.read_bytes() == b""
    else:
        converted = yaml.safe_load(profile_file.read_bytes())
        assert converted["keep"] == "prior-step" and any(k.endswith("_installed") for k in converted)
