"""Backend selection and a plugin's own backend settings: the host facade and its SDK binding.

`HostBackends` runs in the Hermes process that owns the plugin's profile and answers plain data, so
the plugin host reaches it as `ctx.backends`. `PluginBackends` is `Services.backends` in either
process: the settings edit runs in the plugin's process and is saved only when the block it read is
still what config.yaml holds.
"""

from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any
import json

if TYPE_CHECKING:
    from hermes_sdk import CommandContext
    from hermes_sdk.projection import Json
    from hermes_sdk.services import BackendInfo
    from .activation import Registrar

_EDIT_ATTEMPTS = 5


def _family(family: str) -> str:
    if family != "delegation":
        raise ValueError(f"{family!r} is not a backend family plugins select here (delegation)")
    return family


def _at(tree: object, path: tuple[str, ...]) -> object:
    for part in path:
        tree = tree.get(part) if isinstance(tree, dict) else None
    return tree


class HostBackends:
    """`ctx.backends` for one plugin, bound to its profile. Settings edits are limited to the
    delegation backends this plugin registered."""

    def __init__(self, home: Callable[[], Path], owns: Callable[[str, str], bool]) -> None:
        self._home, self._owns = home, owns

    @contextmanager
    def _scope(self) -> Generator[None, None, None]:
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):
            yield

    def _own(self, name: str) -> tuple[str, str, str]:
        key = name.strip().lower()
        if not key or not self._owns("delegation_provider", key):
            raise ValueError(f"This plugin registered no delegation backend {name!r}")
        return "delegation", "backends", key

    def list(self, family: str) -> list["BackendInfo"]:
        from agent.delegation_backends import list_backends
        from hermes_sdk.services import BackendInfo

        _family(family)
        with self._scope():
            rows = list_backends()
        return [BackendInfo(r.name, r.label, r.description, r.available, r.reason, r.route_keys) for r in rows]

    def selected(self, family: str) -> str:
        from agent.delegation_backends import saved_backend

        _family(family)
        with self._scope():
            return saved_backend()

    def select(self, family: str, name: str, *, session_key: str = "", apply_now: bool = False) -> None:
        from agent.delegation_backends import set_global_backend

        _family(family)
        with self._scope():
            set_global_backend(name, session_key=session_key, apply_now=apply_now)

    def section(self, family: str) -> dict[str, "Json"]:
        from hermes_cli.config import read_user_config_raw

        _family(family)
        with self._scope():
            value = read_user_config_raw().get(family)
        if not isinstance(value, dict):
            return {}
        public = {key: value[key] for key in ("backend", "model", "provider", "reasoning_effort") if key in value}
        blocks = value.get("backends")
        if isinstance(blocks, dict):
            public["backends"] = {key: block for key, block in blocks.items()
                                  if self._owns("delegation_provider", key)}
        return deepcopy(public)

    def config(self, name: str) -> dict[str, "Json"]:
        from hermes_cli.config import read_user_config_raw

        path = self._own(name)
        with self._scope():
            value = _at(read_user_config_raw(), path)
        return deepcopy(value) if isinstance(value, dict) else {}

    def replace_config(self, name: str, expected: Mapping[str, "Json"], block: Mapping[str, "Json"]) -> bool:
        """Save *block* as backend *name*'s settings in one locked transaction, only while the
        stored block still equals *expected*. False when it changed meanwhile."""
        from hermes_cli import config

        path = self._own(name)
        if not isinstance(block, Mapping):
            raise TypeError(f"The settings of backend {name!r} must stay a mapping")
        dotted = ".".join(path)
        with self._scope():
            if config.is_managed():
                raise PermissionError(config.format_managed_message(f"change {dotted}"))
            config_path = config.get_config_path()
            with config.user_config_edit(config_path) as user_config:
                current = _at(user_config, path)
                if (current if isinstance(current, dict) else {}) != dict(expected):
                    return False
                parent: dict = user_config
                for part in path[:-1]:
                    child = parent.get(part)
                    if not isinstance(child, dict):
                        child = parent[part] = {}
                    parent = child
                parent[path[-1]] = dict(block)
                config.atomic_config_replace(config_path, user_config)
        return True


def _info(row: "BackendInfo | Mapping[str, Json]") -> "BackendInfo":
    """A listed backend; from the plugin host it arrives as a field mapping."""
    from hermes_sdk.services import BackendInfo

    if isinstance(row, BackendInfo):
        return row
    keys = row.get("route_keys")
    return BackendInfo(str(row["name"]), str(row["label"]), str(row.get("summary") or ""),
                       row.get("available") is True, str(row.get("reason") or ""),
                       tuple(str(k) for k in keys) if isinstance(keys, list) else ())


class PluginBackends:
    """`hermes_sdk.services.Backends` over `ctx.backends` (in process, or the host facade)."""

    def __init__(self, ctx: "Registrar") -> None:
        self._ctx = ctx

    def list(self, family: str) -> tuple["BackendInfo", ...]:
        return tuple(_info(row) for row in self._ctx.backends.list(family))

    def selected(self, family: str) -> str:
        return str(self._ctx.backends.selected(family))

    def select(self, family: str, name: str, *, now: "CommandContext | None" = None) -> None:
        session_key = now.session_key if now is not None else ""
        self._ctx.backends.select(family, name, session_key=session_key, apply_now=now is not None)

    def section(self, family: str) -> Mapping[str, "Json"]:
        return self._ctx.backends.section(family)

    def config(self, name: str) -> Mapping[str, "Json"]:
        return self._ctx.backends.config(name)

    def update_config(self, name: str, change: Callable[[dict[str, "Json"]], None]) -> None:
        for _ in range(_EDIT_ATTEMPTS):
            before = self._ctx.backends.config(name)
            block = dict(deepcopy(before))
            change(block)
            if self._ctx.backends.replace_config(name, before, json.loads(json.dumps(block, allow_nan=False))):
                return
        raise RuntimeError(f"config.yaml kept changing while backend {name!r} was edited; try again")


class _Backends:
    def __init__(self, inner: Any, check: Callable[[], None]) -> None:
        self._inner = inner
        self._check = check

    def list(self, family: str):
        self._check()
        return self._inner.list(family)

    def selected(self, family: str) -> str:
        self._check()
        return self._inner.selected(family)

    def select(self, family: str, name: str, *, now=None) -> None:
        self._check()
        self._inner.select(family, name, now=now)

    def section(self, family: str):
        self._check()
        return self._inner.section(family)

    def config(self, name: str):
        self._check()
        return self._inner.config(name)

    def update_config(self, name: str, change) -> None:
        self._check()
        self._inner.update_config(name, change)
