"""Resolve only the configured in-home store, never a launch-relative path."""

import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import PurePosixPath, PureWindowsPath

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.lib import effective_config as config
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Member, PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.responses_open_memory import usable_config

DEFAULT = "memory_store.db"


@dataclass(frozen=True, slots=True)
class Memory:
    pass


type State = PassState[Memory]


def store_key(ctx: StepContext, settings, machine: Machine) -> str | None:
    configured = config.lookup(settings, "plugins.hermes-memory-store.db_path")
    if configured is None:
        return DEFAULT
    if not isinstance(configured, str):
        return None
    home = ctx.home.location()
    value = configured.replace("$HERMES_HOME", home).replace("${HERMES_HOME}", home)
    expanded = machine.expand_user(value)
    if expanded is None or "\0" in expanded:
        return None
    parser = PureWindowsPath if machine.family == "win32" else PurePosixPath
    path = parser(expanded)
    if ".." in path.parts or not path.is_absolute():
        return None
    try:
        key = path.relative_to(parser(home)).as_posix()
        resolved = parser(ctx.home.location(key))
        return key if key != "." and resolved.is_relative_to(parser(home)) else None
    except (ValueError, OSError):
        return None


def _settings(ctx: StepContext):
    machine = Machine.current()
    # Config interpolation may see the owning home before plugin expansion.
    scoped = replace(machine, hermes_env=lambda name: (
        ctx.home.location() if name == "HERMES_HOME" else machine.hermes_env(name)
    ))
    return usable_config(ctx.home, ctx.target, scoped), scoped


def members(ctx: StepContext) -> Iterator[Member]:
    settings, machine = _settings(ctx)
    if settings is config.NOT_REPRODUCIBLE or settings is config.UNRESOLVED:
        return
    key = store_key(ctx, settings, machine)
    if key is not None and ctx.home.store_exists(key):
        yield Member(ctx.home, key)


def shards(ctx: StepContext) -> Iterator[str]:
    settings, machine = _settings(ctx)
    if settings is config.NOT_REPRODUCIBLE or settings is config.UNRESOLVED:
        return
    provider = config.lookup(settings, "memory.provider")
    if not isinstance(provider, str) or provider != "holographic":
        return
    key = store_key(ctx, settings, machine)
    if key is None:
        yield DEFAULT
        return
    if ctx.home.store_exists(key):
        try:
            columns = sqlitex.columns(ctx.home.store_reader(key), "facts")
        except sqlite3.Error:
            columns = {}
        if not {"fact_id", "content", "tags", "category"} <= columns.keys():
            yield key
