"""The database names an installation can have: what the engine compares to find two names of one file.

tests/engine/test_store_names.py holds this list against the stores detection and the passes know.
"""

import os
from collections.abc import Iterator
from pathlib import Path

import yaml

from hermes_upgrade.lib import envfile

# Every home is asked for every name: a link under a name only the root uses still opens the file.
STORES = (
    'state.db',
    'shared-state.db',
    'kanban.db',
    'projects.db',
    'response_store.db',
    'runs_idempotency.db',
    'verification_evidence.db',
    'memory_store.db',
    'retaindb_queue.db',
    'cron/executions.db',
    'cron/deliveries.db',
    'cron/notepad.db',
    'gateway/discord_message_recovery.db',
    'telemetry/shared_metrics/metrics.sqlite3',
)
_BOARDS = 'kanban/boards'
# RuntimeError: no user home, recursion.
_BAD = (OSError, ValueError, TypeError, RuntimeError, yaml.YAMLError)


def supported(home: Path) -> list[str]:
    """Home-relative names of every store Hermes may open in this home, whether or not they exist."""
    names = [*STORES, *_boards(home, '')]
    for configured in (_memory_store, _board_paths):
        try:
            names += configured(home)
        except _BAD:
            continue  # The owning pass cannot read the setting either, so it opens no such store.
    return list(dict.fromkeys(names))


def _boards(home: Path, umbrella: str) -> Iterator[str]:
    base = f'{umbrella}/{_BOARDS}' if umbrella else _BOARDS
    try:
        children = sorted(p.name for p in (home / base).iterdir())
    except OSError:
        return
    yield from (f'{base}/{name}/kanban.db' for name in children)


def _local(home: Path, value: object) -> str | None:
    """A configured path as a home-relative name; ``None`` outside the home."""
    if not isinstance(value, str) or not value.strip() or '\0' in value:
        return None
    for spelling in ('${HERMES_HOME}', '$HERMES_HOME'):
        value = value.replace(spelling, str(home))
    path = home / Path(value.strip()).expanduser()
    if '..' in path.parts:  # as the system opens it: only POSIX follows links before the pair
        if os.name == 'nt':
            path = Path(os.path.normpath(path))
        else:
            path = path.resolve() if path.name == '..' else path.parent.resolve() / path.name
    if not path.is_relative_to(home):
        path = path.parent.resolve() / path.name  # the home spelled through a link
    if path == home or not path.is_relative_to(home):
        return None
    return path.relative_to(home).as_posix()


def _memory_store(home: Path) -> Iterator[str]:
    raw = (home / 'config.yaml').read_bytes()
    if b'hermes-memory-store' not in raw:
        return
    node = yaml.safe_load(raw)
    for key in ('plugins', 'hermes-memory-store', 'db_path'):
        node = node.get(key) if isinstance(node, dict) else None
    if name := _local(home, node):
        yield name


def _board_paths(home: Path) -> Iterator[str]:
    try:
        stored = envfile.parse((home / '.env').read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        stored = envfile.parse('')
    for source in (stored.get, os.environ.get):
        if name := _local(home, source('HERMES_KANBAN_DB')):
            yield name
        if name := _local(home, source('HERMES_KANBAN_HOME')):
            yield f'{name}/kanban.db'
            yield from _boards(home, name)
