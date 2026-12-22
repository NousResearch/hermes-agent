"""Queue activation is distinct from detecting retained delivery work."""

import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.lib import effective_config as config
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.responses_open_memory import usable_config

DATUM = "retaindb_queue.db"


@dataclass(frozen=True, slots=True)
class Memory:
    existing: bool


type State = PassState[Memory]


def pending_replay(ctx: StepContext) -> Iterator[str]:
    home = ctx.home
    try:
        if not home.store_exists(DATUM):
            return
        machine = Machine.current()
        settings = usable_config(home, ctx.target, machine)
        if settings is config.NOT_REPRODUCIBLE or settings is config.UNRESOLVED:
            return
        provider = config.lookup(settings, "memory.provider")
        if not isinstance(provider, str) or provider != "retaindb":
            return
        secret = config.build_environment(ctx.target, home, machine).get("RETAINDB_API_KEY")
        if isinstance(secret, str) and secret.strip() and home.store_reader(DATUM).execute(
            "SELECT id,user_id,session_id,messages_json FROM pending ORDER BY id ASC LIMIT 1",
        ).fetchone() is not None:
            yield DATUM
    except (OSError, sqlite3.Error, ValueError):
        return
