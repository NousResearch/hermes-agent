"""Evidence for the idle install-receipt consent reader; never consume a receipt."""

import re
import sqlite3
from dataclasses import dataclass
from urllib.parse import urlparse

from ruamel.yaml import YAMLError as RuamelError
from yaml import YAMLError as PyYAMLError

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.lib import effective_config as config
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.lib.writers.config import load
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.responses_open_memory import gateway_launch_selected

ROOT = "telemetry/shared_metrics"
OUTBOX = ROOT + "/outbox"
LATE_SCHEMA = RELEASES[RELEASES.index("0.21.1"):]
_INSTALL_PROBE = RELEASES[RELEASES.index("0.21.6"):]


@dataclass(frozen=True, slots=True)
class Memory:
    active: bool
    boot: bool
    needs_modes: bool


type State = PassState[Memory]


@dataclass(slots=True)
class Open:
    stamped: bool = False


def observed(db: sqlite3.Connection) -> bool:
    if not sqlitex.table_exists(db, "telemetry_state"):
        return False
    carries = db.execute("SELECT 1 FROM telemetry_state WHERE key='schema_version' AND value='1'").fetchone()
    for kind, table, sql in db.execute("SELECT type,tbl_name,sql FROM sqlite_schema WHERE sql IS NOT NULL"):
        if kind == "trigger" and table.casefold() == "telemetry_state":
            return True
        if carries and kind in ("view", "trigger") and re.search(r"\bcounter_aggregates\b", sql, re.I):
            return True
        if carries and kind == "table" and any(
            row[2].casefold() == "counter_aggregates"
            for row in db.execute("SELECT * FROM pragma_foreign_key_list(?)", (table,))
        ):
            return True
    return False


def reached_boot(ctx: StepContext, home: HomeView, machine: Machine) -> bool:
    # catalogue: a proved root gateway launch for the modeled offline startup.
    if ctx.target not in _INSTALL_PROBE or not home.is_root:
        return False
    if not gateway_launch_selected(ctx, home, machine):
        return False
    if not home.is_dir(ROOT + "/pending_installs") or not home.is_file("config.yaml"):
        return False
    try:
        raw = load(ctx.target, home.read_bytes("config.yaml"))
    except (OSError, ValueError, PyYAMLError, RuamelError):
        return False
    prefix = "telemetry.shared_metrics."
    for flag in ("enabled", "send"):
        if config.lookup(raw, prefix + flag) is not True:
            return False
    endpoint = config.lookup(raw, prefix + "endpoint")
    if not isinstance(endpoint, str) or not endpoint.strip():
        return True  # tagged default is HTTPS
    try:
        uri = urlparse(endpoint.strip())
        local = uri.hostname in {"localhost", "127.0.0.1", "::1"}
        return uri.scheme == "https" or (uri.scheme == "http" and local)
    except ValueError:
        return False
