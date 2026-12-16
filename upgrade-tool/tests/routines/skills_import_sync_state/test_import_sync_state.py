"""Variant-level checks of skills-import-sync-state with an in-memory stand-in for the overlay."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine import api
from hermes_upgrade.lib.writers import POSIX
from hermes_upgrade.passes.api import PassState, StopMember
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.skill_sync_memory import Memory
from hermes_upgrade.routines.skills_import_sync_state import VARIANTS

VARIANT = VARIANTS[0]
NEW, OLD = "skills/.sync_state", "skills/.sync_manifest"


class Home:
    """Regular files only; enough for the decisions of read_sync_state."""

    def __init__(self, files):
        self.files = dict(files)
        self.modes = {}

    def exists(self, rel):
        return rel in self.files

    def info(self, rel, *, follow_symlinks=True):
        return Mock(kind="file") if rel in self.files else None

    def read_bytes(self, rel):
        return self.files[rel]

    def write_bytes(self, rel, data):
        self.files[rel] = data

    def chmod(self, rel, mode):
        self.modes[rel] = mode

    def remove(self, rel):
        del self.files[rel]


def state(home, target="0.21.5"):
    machine = replace(Machine.current(), umask=0o022, platform=POSIX)
    return PassState(target, home, NEW, Memory(), Mock(spec=api.StepContext), machine)


def test_carry_is_the_whole_object_plus_defaults():
    home = Home({OLD: b'{"skills": null, "x": [1, {"b": 2, "a": 1}]}'})
    s = state(home)
    assert VARIANT.pending(home, s)
    VARIANT.run(home, s)
    # A present null is kept (setdefault / {**defaults, **data}); nested keys are sorted too.
    assert home.files == {NEW: b'{\n  "head": null,\n  "skills": null,\n  "x": [\n    1,\n    {\n'
                          b'      "a": 1,\n      "b": 2\n    }\n  ]\n}'}
    assert home.modes == {NEW: 0o644}
    assert not VARIANT.pending(home, s)


@pytest.mark.parametrize("target,mode", [("0.20.1", 0o600), ("0.21.2", 0o600), ("0.21.3", 0o644)])
def test_creation_mode_by_target(target, mode):
    home = Home({OLD: b"{}"})
    VARIANT.run(home, state(home, target))
    assert home.modes[NEW] == mode


def test_crlf_document_parses_like_read_text():
    home = Home({OLD: b'{\r\n"head": "h"\r\n}\r\n'})
    VARIANT.run(home, state(home))
    assert home.files[NEW] == b'{\n  "head": "h",\n  "skills": {}\n}'


def test_stop_on_undecodable_keeps_everything():
    home = Home({OLD: b"{\"a\": \"\xc3\"}"})
    s = state(home)
    assert VARIANT.pending(home, s)
    with pytest.raises(StopMember):
        VARIANT.run(home, s)
    assert home.files == {OLD: b"{\"a\": \"\xc3\"}"}
    s.ctx.owe.assert_called_once()
