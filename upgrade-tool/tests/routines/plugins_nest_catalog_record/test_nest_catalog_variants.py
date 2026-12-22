"""Both variants on a dict-backed stand-in: same records converted, same bytes (since_0_23_5 docstring)."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine import api
from hermes_upgrade.lib.writers import POSIX
from hermes_upgrade.passes.api import PassState, StopMember
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.plugin_receipts_memory import Memory
from hermes_upgrade.routines.plugins_nest_catalog_record import VARIANTS

KEY = "plugins/.install-metadata.json"


class Home:
    def __init__(self, files, dirs):
        self.files, self.dirs, self.modes = dict(files), set(dirs), {}

    def exists(self, rel):
        return rel in self.files or rel in self.dirs

    def is_dir(self, rel):
        return rel in self.dirs

    def info(self, rel, *, follow_symlinks=True):
        return Mock(kind="file", mode=0o664) if rel in self.files else None

    def read_bytes(self, rel):
        return self.files[rel]

    def write_bytes(self, rel, data):
        self.files[rel] = data

    def chmod(self, rel, mode):
        self.modes[rel] = mode


def state(home, target):
    machine = replace(Machine.current(), umask=0o002, platform=POSIX, family="linux")
    return PassState(target, home, KEY, Memory(), Mock(spec=api.StepContext), machine)


@pytest.mark.parametrize("variant,target", [(VARIANTS[0], "0.21.6"), (VARIANTS[1], "1.0.2")])
def test_variant(variant, target):
    metadata = {"b": {"catalog_name": "B", "catalog_tier": "verified", "revision": "F00", "source": "x#y"},
                "a": {"catalog_name": "A", "catalog": {"name": "kept"}}}
    home = Home({KEY: json.dumps(metadata).encode()}, {"plugins/a", "plugins/b"})
    s = state(home, target)
    assert variant.pending(home, s)
    variant.run(home, s)
    assert json.loads(home.files[KEY]) == {
        "a": {"catalog_name": "A", "catalog": {"name": "kept"}},
        "b": {"revision": "F00", "source": "x#y",
              "catalog": {"name": "B", "repo": "x", "tier": "verified", "pin": "f00", "sha": "f00"}},
    }
    assert home.files[KEY].endswith(b"}\n") and home.modes[KEY] == 0o600
    assert not variant.pending(home, s)


def test_undecodable_stops():
    home = Home({KEY: b"\xfe"}, {"plugins/a"})
    s = state(home, "0.22.0")
    assert VARIANTS[0].pending(home, s)
    with pytest.raises(StopMember):
        VARIANTS[0].run(home, s)
    assert home.files[KEY] == b"\xfe"
