"""The desktop's offline slash block-list is a dump of COMMAND_REGISTRY, never hand-authored."""

import json
from pathlib import Path

from gateway.restart_phrases import RESTART_PHRASES
from hermes_cli.commands import desktop_surface_registry

ROOT = Path(__file__).resolve().parents[2]
DUMP = ROOT / "apps" / "desktop" / "src" / "lib" / "desktop-slash-registry.json"

def test_committed_desktop_dump_matches_registry():
    """Editing a ``desktop=`` value or alias without re-running the dump script is a drift."""
    committed = json.loads(DUMP.read_text(encoding="utf-8"))
    assert committed == desktop_surface_registry(), (
        "apps/desktop/src/lib/desktop-slash-registry.json is stale — run "
        "scripts/dump_desktop_slash_registry.py"
    )


def test_desktop_catches_the_same_restart_phrases_as_messaging():
    committed = json.loads(DUMP.with_name("restart-phrases.json").read_text(encoding="utf-8"))
    assert committed == list(RESTART_PHRASES), "run scripts/dump_desktop_slash_registry.py"
