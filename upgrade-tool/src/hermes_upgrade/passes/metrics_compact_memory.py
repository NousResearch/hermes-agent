"""Persisted export-copy proof; never write, create or remove an outbox file."""

import json
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath

from hermes_upgrade.passes.api import PassState


@dataclass(frozen=True, slots=True)
class Memory:
    existing: bool


type State = PassState[Memory]


def duplicate(state: State, package: object, payload: object) -> bool:
    if not isinstance(package, str) or not package or any(x in package for x in ("/", "\\", ":", "\0")):
        return False
    if not isinstance(payload, str):
        return False
    parent = state.key.rpartition("/")[0] + "/outbox/"
    key = parent + package + ".json"
    parser = PureWindowsPath if state.machine.family == "win32" else PurePosixPath
    try:
        info = state.home.info(key, follow_symlinks=False)
        if info is None or info.kind != "file" or not parser(state.home.location(key)).is_relative_to(
            parser(state.home.location()),
        ):
            return False
        body = json.loads(payload)
        canonical = json.dumps(body, separators=(",", ":"), sort_keys=True)
        return canonical == json.dumps(json.loads(state.home.read_bytes(key)), separators=(",", ":"),
                                       sort_keys=True)
    except (OSError, ValueError, RecursionError):
        return False
