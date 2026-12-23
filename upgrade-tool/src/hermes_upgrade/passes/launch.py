"""Resolve the catalogue's represented boots, not a prediction of live service liveness.

The launch premise (gateway.md:299, cron.md:60) makes the following tagged producers
historical evidence. A tag does not itself use store contents to decide whether to run.

Evidence / qualifier | Tagged witnesses (first, middle, final)
--- | ---
Empty or populated obligations |
    First: v2026.8.13:gateway/delivery_ledger.py:74-112,236-267
    Middle: v0.22.1:gateway/run_startup.py:336-354
         : gateway/delivery_ledger.py:171-185,190
    Final: v1.0.2:gateway/run_startup.py:390-404
         : persistence/sqlite/gateway/_delivery_ledger.py:33-53,99-107
Routing needs rows, not base DDL |
    First: v2026.8.13:hermes_state_common.py:371-377
         : gateway/session.py:1357-1363,1563-1567
    Middle: v0.22.1:hermes_state_common.py:557
         : gateway/session_persistence.py:234-254,472
    Final: v1.0.2:persistence/sqlite/_schema_ddl.py:375-381
         : persistence/sqlite/gateway/routing.py:124
         : gateway/session_persistence.py:649-655,695,1062
Routing mirror (ignore metadata) |
    First: v2026.8.13:gateway/session.py:1377-1407,956-984
    Middle: v0.22.1:gateway/session_persistence.py:299-323
         : gateway/session.py:589-625
    Final: v1.0.2:gateway/session_persistence.py:827-855
         : gateway/session.py:604-645
UTF-8 BOM permitted from 0.21.6 |
    First: v0.21.6:gateway/session_persistence.py:286-293
         : hermes_cli/container_boot.py:247
    Middle: v0.22.1:gateway/session_persistence.py:299-304
         : hermes_cli/container_boot.py:247
    Final: v1.0.2:gateway/session_persistence.py:827-833
         : hermes_cli/container_boot.py:305-321
Only the supervised reconciler reads desired stop for selection; running is not evidence |
    First: v2026.8.13:hermes_cli/container_boot.py:157-165,394-410
    Middle: v0.22.1:hermes_cli/container_boot.py:120-144,243-254
    Final: v1.0.2:hermes_cli/container_boot.py:113-158,305-321
         : hermes_cli/gateway_multiplex_s6.py:34-45
Supervised early named gate |
    First: v2026.8.13:hermes_cli/container_boot.py:139-161,169-206
    Middle: v2026.9.7:hermes_cli/container_boot.py:80-118 (typed reader from 0.21.1)
    Final: replaced by fold below
Supervised fold overrides root stop from 0.21.4 |
    First: v2026.9.21:hermes_cli/container_boot.py:111-139
    Middle: v0.22.1:hermes_cli/container_boot.py:111-144
    Final: v1.0.2:hermes_cli/container_boot.py:113-158
         : hermes_cli/gateway_multiplex_s6.py:34-45
Standalone slot exception from 0.21.6; foreground owns instead from 0.23.2 |
    First: v0.21.6:hermes_cli/container_boot.py:111-144
         : v0.23.2:same:127-148
    Middle: v0.23.3:hermes_cli/container_boot.py:127-148
    Final: v1.0.2:hermes_cli/container_boot.py:128-158
Mux config bridge / roster |
    First: v2026.8.13:gateway/config.py:1187-1225,1268,1410-1437
         : hermes_cli/profiles.py:961-1017
    Middle: v0.22.1:hermes_cli/profiles.py:1136-1162
         : gateway/config_loader.py:487-517
    Final: v1.0.2:gateway/config.py:864-873,901
         : gateway/config_loader.py:44-52,101,509-542,614-621
         : hermes_cli/profiles.py:1099-1125
Roster: tombstones from 0.21.0; identity from 0.21.4; parked/standalone from 0.21.5 |
    First: v2026.8.31:hermes_cli/profiles.py:1150-1163
         : v2026.9.21:hermes_cli/profiles.py:333-350
         : v2026.9.24:hermes_cli/profiles.py:979-1080
    Middle: v0.22.1:hermes_cli/profiles.py:476-493,1065-1162
    Final: v1.0.2:hermes_cli/profiles.py:486-508,1029-1125
         : hermes_constants.py:446-472
Retired false, guarded default |
    First: v2026.9.21:hermes_cli/gateway_multiplex_mode.py:111-157
    Middle: v0.23.3:hermes_cli/gateway_multiplex_mode.py:165-185,253-283
    Final: v1.0.2:hermes_cli/gateway_multiplex_mode.py:147-187,253-283
Named fatal mux guard (not merely a legacy JSON flag) |
    First: v0.22.1:gateway/run_bootstrap.py:476-504,668-677
    Middle: v0.23.4:hermes_cli/gateway_multiplex_mode.py:58-82
    Final: v1.0.2:gateway/run_bootstrap.py:638-669,979-986
         : hermes_cli/gateway_multiplex_mode.py:58-82
Run-elsewhere veto, by marker name (not metadata), for the home as written and as resolved |
    First: v0.23.4:gateway/run_bootstrap.py:606-618
         : hermes_cli/profiles_run_elsewhere.py:176-202,222-293
    Middle: v0.23.6:hermes_cli/profiles_run_elsewhere.py:176-202
    Final: v1.0.2:gateway/run_bootstrap.py:693-705,959
         : hermes_cli/profiles_run_elsewhere.py:194-211,281-293,391-396
Fatal configured private listener port from 1.0.1 |
    First: v1.0.1:gateway/run_bootstrap.py:975; gateway/run_runtime_listener.py:52-88
    Middle: two-target span
    Final: v1.0.2:gateway/run_bootstrap.py:975; gateway/run_runtime_listener.py:52-88
         : gateway/webapp_listener.py:131-135
Delivery path local to process from 0.21.5; private earlier scoped request is not standalone proof |
    First: v2026.8.13:gateway/delivery_ledger.py:74-112
         : v2026.9.24:same:171-185
    Middle: v0.22.1:gateway/delivery_ledger.py:171-185
    Final: v1.0.2:gateway/delivery_ledger.py:168-180
Execution ledger necessary, never sufficient (listing and one-shot run also write) |
    First: v2026.8.13:cron/executions.py:27-83,265-271; hermes_cli/cron.py:103,206,209-213
    Middle: v0.22.1:cron/scheduler.py:2822,3291,4298; hermes_cli/cron.py:180,323,340
    Final: v1.0.2:cron/executions.py:56-66,144-148,728-760; hermes_cli/cron.py:190,325-335,370
Ticker-exclusive markers: heartbeat, last success, last error |
    First: v2026.8.13:cron/jobs.py:886-944,990-1047; cron/scheduler_provider.py:234,264,268,321,357,364
    Middle: v0.22.1:cron/jobs.py:1238-1264,1314-1329; cron/scheduler_provider.py:478-521,582-663
    Final: v1.0.2:cron/jobs.py:1272-1298,1348-1363; cron/scheduler_provider.py:578-630,709-785
Heartbeat gains PID at 0.21.6 (older epoch-only remains historical evidence) |
    Before: v2026.9.24:cron/jobs.py:1248; at: v0.21.6:cron/jobs.py:1266-1268
    Middle: v0.22.1:cron/jobs.py:1262-1264; final: v1.0.2:cron/jobs.py:1296-1298
Incident-only ledger shares file from 0.20.6 |
    First: v2026.8.27:cron/incidents.py:70-111
    Middle: v0.22.1:cron/incidents.py:60-100
    Final: v1.0.2:cron/incidents.py:60-105
Early recovery uses import-bound file until 0.20.2 |
    First: v2026.8.13:cron/executions.py:20-29
         : cron/scheduler_provider.py:196-197,309-314
    Middle: v2026.8.16:cron/executions.py:23-33
    Final: v1.0.2:cron/executions.py:32,63-66
Embedded scheduler; sessions-only exception from 1.0.0 |
    First: v2026.8.13:gateway/run.py:28790-28834
    Middle: v0.22.1:gateway/run_bootstrap.py:343-387
         : v1.0.0:same:509
    Final: v1.0.2:gateway/run_bootstrap.py:506-525,540-568
         : gateway/run.py:1519-1561
Desktop scheduler independent of gateway, fleet from 0.20.6 |
    First: v2026.8.13:hermes_cli/web_server.py:152-170,238-264
         : v2026.8.27:same:290-313
    Middle: v0.22.1:hermes_cli/web_server_app.py:109-135
         : hermes_cli/web_server.py:90-149
    Final: v1.0.2:hermes_cli/web_server_app.py:108-137
         : hermes_cli/web_server.py:100-162
         : hermes_cli/process_identity.py:388-404

Cutover in data order | Before | At
--- | --- | ---
0.20.2: scoped executions path |
    Before: v2026.8.13:cron/executions.py:20-29; at: v2026.8.16:cron/executions.py:23-33
0.20.6: incident ledger and early Desktop fleet |
    Before: v2026.8.19:no cron/incidents.py; hermes_cli/web_server.py:265-286
    At: v2026.8.27:cron/incidents.py:70-111; hermes_cli/web_server.py:290-313
0.21.0: tombstones |
    Before: v2026.8.27:hermes_cli/profiles.py:1056-1120
    At: v2026.8.31:hermes_cli/profiles.py:1150-1163; hermes_constants.py:146-169
0.21.1: supervisor typed mux reader |
    Before: v2026.8.31:hermes_cli/container_boot.py:139-146
    At: v2026.9.7:hermes_cli/container_boot.py:80-89; gateway/config.py:76-92,711
0.21.3: allowlist gone and single-home Desktop fleet threshold |
    Before: v2026.9.11:gateway/run.py:1645; hermes_cli/web_server.py:102-108
    At: v2026.9.14:hermes_cli/profiles.py:722; hermes_cli/web_server.py:104-112
0.21.4: default mux guard / string fallback; s6 fold and profile identity |
    Before: v2026.9.14:gateway/config.py:715; hermes_cli/profiles.py:275-286
          : hermes_cli/container_boot.py:80-120 (named slot, no fold)
    At: v2026.9.21:gateway/config.py:781; hermes_cli/profiles.py:333-350
      : hermes_cli/container_boot.py:111-139; hermes_cli/gateway_multiplex_mode.py:111-157
0.21.5: parked/standalone roster, gateway YAML expansion and process delivery home |
    Before: v2026.9.21:hermes_cli/profiles.py:935; gateway/config_loader.py:379-399
          : gateway/delivery_ledger.py:171-172
    At: v2026.9.24:hermes_cli/profiles.py:1072-1074; gateway/config_loader.py:398-409
      : gateway/delivery_ledger.py:171-176
0.21.6: BOM, heartbeat PID and s6 standalone slot |
    Before: v2026.9.24:gateway/session_persistence.py:293; hermes_cli/container_boot.py:111-139,241
          : cron/jobs.py:1248
    At: v0.21.6:gateway/session_persistence.py:293; hermes_cli/container_boot.py:111-144,247
      : cron/jobs.py:1266-1268
0.22.1: named mux guard |
    Before: v0.22.2:no gateway/run_bootstrap.py and no guard in gateway/run.py
    At: v0.22.1:gateway/run_bootstrap.py:471-504,672-677
0.23.2: foreground s6 slot owner |
    Before: v0.23.1:hermes_cli/container_boot.py:111-151 (no foreground)
    At: v0.23.2:hermes_cli/container_boot.py:127-148,267
0.23.4: run elsewhere veto |
    Before: v0.23.3:no hermes_cli/profiles_run_elsewhere.py or check in gateway/run_bootstrap.py
    At: v0.23.4:gateway/run_bootstrap.py:606-618,798; hermes_cli/profiles_run_elsewhere.py:176-205
1.0.1: private API listener port startup veto |
    Before: v1.0.0:no exit_on_invalid_api_port in gateway/run_bootstrap.py
    At: v1.0.1:gateway/run_bootstrap.py:975; gateway/run_runtime_listener.py:52-88
"""

import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum, auto
from pathlib import PurePath
from types import MappingProxyType
from typing import Literal

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import EntryInfo, HomeView
from hermes_upgrade.engine.home import LinkedStoreError
from hermes_upgrade.lib import effective_config, envfile
from hermes_upgrade.lib.writers import POSIX
from hermes_upgrade.lib.writers import config as yaml_config
from hermes_upgrade.passes import machine as _machine
from hermes_upgrade.passes.machine import Machine

__all__ = [
    'LaunchFacts', 'LaunchScope', 'gateway_launch_home', 'gateway_start_established',
    'resolve_launch_scope', 'scheduler_launch_home', 'scheduler_start_established',
]

class _Input(Enum):
    UNKNOWN = auto()
    ABSENT = auto()


_UNKNOWN = _Input.UNKNOWN
_ABSENT = _Input.ABSENT
_PROFILE = re.compile(r'[a-z0-9][a-z0-9_-]{0,63}')
_IDENTITY = ('config.yaml', '.env', 'SOUL.md', 'profile.yaml', 'auth.json', 'state.db')
_MUX = 'multiplex_profiles'
_ALLOW = 'multiplex_profile_allowlist'
# v2026.8.13 through v2026.9.11: hermes_cli/profiles.py, validate_profile_name.
_ALLOW_RESERVED = frozenset({
    'hermes', 'default', 'test', 'tmp', 'root', 'sudo', 'chat', 'model', 'gateway', 'setup', 'whatsapp',
    'login', 'logout', 'status', 'cron', 'doctor', 'dump', 'config', 'pairing', 'skills', 'tools', 'mcp',
    'sessions', 'insights', 'version', 'update', 'uninstall', 'profile', 'plugins', 'honcho', 'acp',
})
_ENV = 'GATEWAY_MULTIPLEX_PROFILES'


@dataclass(frozen=True, slots=True)
class LaunchFacts:
    """Optional tagged selector facts unavailable through Machine; never substitutes for a store proof.

    IDs are HomeView IDs. ``independent_homes`` describes proved launch entries (not merely enabled
    configuration). ``supervised`` means the s6 restore path is selected; its early parent-env gate
    is ``supervisor_multiplex``. ``foreground_home=False`` means there is no overriding CMD.
    ``implicit_blocked`` is the tagged preflight result other than the stored roster count.
    ``gateway_ticker`` says whether the selected gateway reaches the built-in scheduler startup;
    ``desktop_home`` is the process home of a proved Desktop ticker or False if it is ruled out.
    None is unknown. Facts must describe the target launch, never the upgrader's own process.
    """

    independent_homes: frozenset[str] = frozenset()
    supervised: bool | None = None
    supervisor_multiplex: bool | None = None
    foreground_home: str | Literal[False] | None = None
    implicit_blocked: bool | None = None
    gateway_ticker: bool | None = None
    desktop_home: str | Literal[False] | None = None


_DEFAULT = LaunchFacts()


def _since(target: str, first: str) -> bool:
    return RELEASES.index(target) >= RELEASES.index(first)


def _forbidden(info: EntryInfo, owner_bit: int, any_bit: int) -> bool:
    if info.mode is None:
        return False
    return not info.mode & (owner_bit if info.owned_by_effective_user else any_bit)


def _listing_forbidden(info: EntryInfo) -> bool:
    return _forbidden(info, 0o400, 0o444) or _forbidden(info, 0o100, 0o111)


def _entry(home: HomeView, rel: str, *, follow: bool = True):
    # Only a stored denial becomes unknown; failure to inspect accessible input propagates.
    root = home.info()
    if root is not None and _forbidden(root, 0o100, 0o111):
        return _UNKNOWN
    parts = rel.split('/')
    for i in range(1, len(parts)):
        parent = home.info('/'.join(parts[:i]), follow_symlinks=follow)
        if parent is None:
            return None
        if parent.kind != 'dir' or _forbidden(parent, 0o100, 0o111):
            return _UNKNOWN
    return home.info(rel, follow_symlinks=follow)


def _bytes(home: HomeView, rel: str, *, prefix: int | None = None, evidence: bool = False):
    info = _entry(home, rel, follow=not evidence)
    if info is None:
        return _ABSENT
    if info is _UNKNOWN or info.kind != 'file' or _forbidden(info, 0o400, 0o444):
        return _UNKNOWN
    return home.read_bytes(rel) if prefix is None else home.read_prefix(rel, prefix)


def _json(home: HomeView, rel: str, target: str, *, evidence: bool = False):
    raw = _bytes(home, rel, evidence=evidence)
    if raw is _ABSENT:
        return {}
    if not isinstance(raw, bytes):
        return _UNKNOWN
    try:
        value = json.loads(raw.decode('utf-8-sig' if _since(target, '0.21.6') else 'utf-8'))
    except (ValueError, RecursionError):
        return _UNKNOWN
    return value if isinstance(value, dict) else _UNKNOWN


def _legacy_gateway(home: HomeView, target: str):
    """Legacy `gateway.json` as the gateway's loader reads it on every target: absent gives {};
    content it reads but cannot decode or parse, or a falsy document, gives {} (`json.load(f) or {}`
    under `except Exception`: `v2026.8.3:gateway/config.py:1262-1274`,
    `v1.0.2:gateway/config_loader.py:27-39`). An entry this tool cannot read stays unknown, and so
    does a truthy non-object document (the loader passes it on as its base layer)."""
    raw = _bytes(home, 'gateway.json')
    if raw is _ABSENT:
        return {}
    if not isinstance(raw, bytes):
        return _UNKNOWN
    try:
        value = json.loads(raw.decode('utf-8-sig' if _since(target, '0.21.6') else 'utf-8')) or {}
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else _UNKNOWN


# Columns every carried tagged declaration of the ledger has (the intersection over 0.20.0-1.0.2;
# CREATE TABLE at): executions v2026.8.3:cron/executions.py:40, v2026.9.7 same:43, v0.22.6 same:66,
# v1.0.2 same:73; cron_incidents v2026.8.27:cron/incidents.py:89, v2026.9.21 same:74, v1.0.2 same:79;
# delivery_obligations v2026.8.13:gateway/delivery_ledger.py:97, v2026.8.27 same:113 (adds
# adapter_profile), v1.0.2:persistence/sqlite/gateway/_delivery_ledger.py:35. A table under the name
# that lacks any of them was not created by a tagged declaration, so it is not that writer's ledger.
# This is recognition only: types, constraints, indexes and later optional columns are not required.
_LEDGER_SHAPES = MappingProxyType({
    'executions': frozenset({
        'id', 'job_id', 'source', 'process_id', 'pid', 'process_started_at', 'status', 'claimed_at',
        'started_at', 'finished_at', 'error',
    }),
    'cron_incidents': frozenset({
        'id', 'job_id', 'error_sig', 'state', 'failure_type', 'first_seen_at', 'last_seen_at', 'acked_at',
        'closed_at', 'error', 'output_file',
    }),
    'delivery_obligations': frozenset({
        'obligation_id', 'session_key', 'platform', 'chat_id', 'thread_id', 'content', 'state', 'attempts',
        'created_at', 'updated_at', 'owner_pid', 'owner_started_at', 'last_error',
    }),
})


def _tables(home: HomeView, rel: str, *, routing: bool = False):
    """Ordinary tables of the store; a ledger name counts only with its tagged identifying columns."""
    header = _bytes(home, rel, prefix=16, evidence=True)
    if header is _ABSENT:
        return frozenset(), False
    if header != b'SQLite format 3\0':
        return _UNKNOWN
    for suffix in ('-wal', '-shm', '-journal'):
        sidecar = _entry(home, rel + suffix, follow=False)
        if sidecar is _UNKNOWN or (
            sidecar is not None and (sidecar.kind != 'file' or _forbidden(sidecar, 0o400, 0o444))
        ):
            return _UNKNOWN
    try:
        db = home.store_reader(rel)
        tables = frozenset(r[1] for r in db.execute('PRAGMA main.table_list') if r[2] == 'table')
        tables -= {
            name for name, shape in _LEDGER_SHAPES.items() if name in tables and not shape <= {
                r[0] for r in db.execute("SELECT name FROM pragma_table_info(?, 'main')", (name,))
            }
        }
        rows = routing and 'gateway_routing' in tables and db.execute(
            'SELECT 1 FROM main.gateway_routing LIMIT 1'
        ).fetchone() is not None
    except LinkedStoreError:
        return _UNKNOWN  # left alone by the engine; the store's own pass reports it
    except sqlite3.DatabaseError as exc:
        code = getattr(exc, 'sqlite_errorcode', 0) & 0xFF
        if code in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
            return _UNKNOWN
        raise
    return tables, rows


def _unsafe(value: str, *, strict: bool) -> bool:
    return ('..' in value or value.startswith(('/', '\\'))
            or (strict and ('/' in value or '\\' in value))
            or (len(value) >= 2 and value[0].isalpha() and value[1] == ':'))


def _mirror_entry(entry: object) -> bool:
    if not isinstance(entry, dict):
        return False
    key, sid = entry.get('session_key'), entry.get('session_id')
    if not (isinstance(key, str) and key and isinstance(sid, str) and sid):
        return False
    if _unsafe(key, strict=False) or _unsafe(sid, strict=True):
        return False
    origin = entry.get('origin')
    if isinstance(origin, dict) and not (
        'chat_id' in origin and isinstance(origin.get('platform'), str) and origin['platform'].strip()
    ):
        return False
    try:
        datetime.fromisoformat(entry['created_at'])
        datetime.fromisoformat(entry['updated_at'])
        dict(entry.get('metadata') or {})
    except (KeyError, TypeError, ValueError):
        return False
    return True


def _gateway_surface(home: HomeView, target: str) -> bool | None:
    store = _tables(home, 'state.db', routing=True)
    if store is _UNKNOWN:
        return None
    tables, _ = store
    if not _since(target, '0.21.1') and 'delivery_obligations' in tables:
        return True
    mirror = _json(home, 'sessions/sessions.json', target, evidence=True)
    if mirror is _UNKNOWN:
        return None
    # This is historical gateway evidence, not a decision to import or revive that route.
    return any(not key.startswith('_') and _mirror_entry(entry) for key, entry in mirror.items())


def _raw_config(home: HomeView, target: str):
    raw = _bytes(home, 'config.yaml')
    if raw is _ABSENT:
        return {}
    if not isinstance(raw, bytes):
        return _UNKNOWN
    try:
        return yaml_config.load(target, raw)
    except (ValueError, RecursionError, yaml_config.YAMLError, yaml_config.yaml.YAMLError):
        return _UNKNOWN


def _token(value: object) -> bool | None:
    if isinstance(value, str):
        token = value.strip().lower()
        if token in ('true', 'yes', 'on', '1'):
            return True
        if token in ('false', 'no', 'off', '0'):
            return False
    return None


def _no_setting(name: str) -> None:
    return None


def _declared_settings(home: HomeView, target: str, machine: Machine | None):
    """Per-name launch settings of home's processes at target: declared ones, else stock (none).

    Owner ruling LAUNCH-ENV (2026-12-18) = A: the target starts with the STOCK environment unless
    the user declares launch overrides (`--launch-overrides`, read through `Machine.scoped(home,
    target).hermes_env` where the Machine has it). The upgrader's own process environment is
    never a declaration. A setting the Machine refuses to answer without a scope is unknown.
    """
    if machine is None:
        return _no_setting
    scoped = getattr(machine, 'scoped', None)
    if callable(scoped):
        machine = scoped(home.id, target)
    lookup = machine.hermes_env
    if lookup is getattr(_machine, '_hermes_env', None):
        return _no_setting  # the tool's own environment (pre-declaration Machine.current)

    def setting(name: str):
        try:
            return lookup(name)
        except ValueError:
            return None  # not a setting the Machine declares: stock, absent
        except LookupError:
            return envfile.UNRESOLVED  # declared for some scope only, not answerable here

    return setting


class _DeclaredMachine:
    """The Machine as the shared environment reader sees it, with declared settings only."""

    def __init__(self, machine: Machine | None, setting):
        self.hermes_env = setting
        self.platform = machine.platform if machine is not None else POSIX
        self.managed_file = machine.managed_file if machine is not None else _no_setting


def _authored_env(home: HomeView, target: str, machine: Machine | None):
    """The launch home's process environment: declared (else stock) settings, then its `.env`
    layer and the administrator's, as the shared reader layers them (catalogue gateway.md
    "Topology for a selected launch"). A config reference to a name nothing declares or binds
    stays unknown (ruling L2-9 / Q5); a direct setting that nothing declares is absent."""
    if _bytes(home, '.env') is _UNKNOWN:
        return _UNKNOWN
    setting = _declared_settings(home, target, machine)
    try:
        # The declared settings are the process environment BEFORE either dotenv layer is read,
        # for every name, so `${NAME:-default}` in a `.env` interpolates against them (v1.0.2
        # dotenv_parser.py:61-102, env_loader.py:621-640) and a literal binding still wins.
        return effective_config.build_environment(
            target, home, _DeclaredMachine(machine, setting), launch=setting, wanted=(_ENV,),
        )
    except RecursionError:
        return _UNKNOWN  # a self-referencing config document; its references cannot be listed


def _standalone(home: HomeView, target: str) -> bool | None:
    if home.is_root or not _since(target, '0.21.5'):
        return False
    raw = _raw_config(home, target)
    if raw is _UNKNOWN:
        return None
    value = effective_config.lookup(raw, 'gateway.standalone')
    return _token(value) is True if isinstance(value, str) else bool(value)


def _typed_mux_value(raw: dict, legacy: dict):
    if _MUX in raw:
        value = raw[_MUX]
    elif _MUX in legacy:
        value = legacy[_MUX]
    else:
        value = effective_config.lookup(raw, f'gateway.{_MUX}')
    return effective_config.lookup(legacy, f'gateway.{_MUX}') if value is None else value


def _config_layers(home: HomeView, target: str, machine: Machine | None):
    raw = _raw_config(home, target)
    legacy = _legacy_gateway(home, target)
    if raw is _UNKNOWN or legacy is _UNKNOWN:
        return _UNKNOWN
    env = _authored_env(home, target, machine)
    if env is _UNKNOWN:
        return _UNKNOWN
    user = _bytes(home, 'config.yaml')
    managed = machine.managed_file('config.yaml') if machine is not None else None
    if user is _UNKNOWN:
        return _UNKNOWN
    # Classic CLI defaults must not supply a missing presence-sensitive GatewayConfig key.
    # Ask the shared reader only for authored/managed leaves, and only for their scalar values.
    use_expansion = _since(target, '0.21.5')
    if not use_expansion and managed is not None:
        return _UNKNOWN  # shared CLI expansion cannot reproduce this early managed gateway layer
    authored = raw
    if managed is not None:
        try:
            pins = yaml_config.load(target, managed)
        except (ValueError, RecursionError, yaml_config.YAMLError, yaml_config.yaml.YAMLError):
            return _UNKNOWN
        authored = {**raw, **pins, 'gateway': _mapping(raw.get('gateway')) | _mapping(pins.get('gateway'))}
    try:
        resolved = effective_config.effective_config(
            target, user if isinstance(user, bytes) else None, managed, env,
        )
    except (ValueError, TypeError, RecursionError):
        return _UNKNOWN
    if resolved is effective_config.NOT_REPRODUCIBLE:
        return _UNKNOWN
    settings = resolved if use_expansion else raw
    overlay = _mapping(authored.get('gateway'))
    scalar = {key: settings.get(key) for key in (_MUX, _ALLOW) if key in authored}
    scalar['gateway'] = {key: effective_config.lookup(settings, f'gateway.{key}')
                         for key in (_MUX, _ALLOW) if key in overlay}
    return scalar, legacy, env


def _mapping(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _mux_settings(home: HomeView, target: str, machine: Machine | None):
    layers = _config_layers(home, target, machine)
    if layers is _UNKNOWN:
        return _UNKNOWN
    raw, legacy, env = layers
    override = env.get(_ENV)
    if isinstance(override, envfile.EnvUnknown):
        return _UNKNOWN
    value = _typed_mux_value(raw, legacy)
    parsed = _token(override)
    if parsed is None and isinstance(value, envfile.EnvUnknown):
        return _UNKNOWN
    if parsed is None and value is not None:
        token = _token(value)
        parsed = ((token if token is not None else _since(target, '0.21.4'))
                  if isinstance(value, str) else bool(value))
    allow = raw.get(_ALLOW, effective_config.lookup(raw, f'gateway.{_ALLOW}', _ABSENT))
    if allow is _ABSENT:
        allow = legacy.get(_ALLOW, effective_config.lookup(legacy, f'gateway.{_ALLOW}'))
    return parsed, allow


def _named_eligible(home: HomeView, root: HomeView, target: str) -> bool | None:
    name = home.profile
    if not name or name == 'default' or not _PROFILE.fullmatch(name):
        return False
    marker = _entry(root, f'profiles/.deleted/{name}') if _since(target, '0.21.0') else None
    if marker is _UNKNOWN:
        return None
    if marker is not None:
        return False
    if not _since(target, '0.21.4'):
        return True
    directory = home.info()
    if directory is not None and _forbidden(directory, 0o100, 0o111):
        return None
    return any(
        (info := home.info(rel, follow_symlinks=False)) is not None and info.kind in ('file', 'symlink')
        for rel in _IDENTITY
    )


def _profile_flag(home: HomeView, rel: str) -> bool | None:
    info = _entry(home, rel)
    return None if info is _UNKNOWN else info is not None


_ELSEWHERE = 'profiles_run_elsewhere'


def _reading(path: PurePath) -> tuple[str, PurePath]:
    # v0.23.4 and v1.0.2:hermes_cli/profiles_run_elsewhere.py:222-238 (`_home_readings`): a path
    # <R>/profiles/<id> is profile <id> of R; any other home is the default profile of itself.
    name = path.name.lower()
    if path.parent.name == 'profiles' and name != 'default' and _PROFILE.fullmatch(name):
        return name, path.parent.parent
    return 'default', path


def _marked(view: HomeView):
    # v0.23.4:hermes_cli/profiles_run_elsewhere.py:176-191: names only, never metadata. A denied or
    # damaged listing is unknown here (the tagged reader refuses or ignores by its own process's access).
    folder = _entry(view, _ELSEWHERE)
    if folder is None:
        return frozenset()
    if folder is _UNKNOWN or folder.kind != 'dir' or _listing_forbidden(folder):
        return _UNKNOWN
    names = (item.removeprefix(f'{_ELSEWHERE}/') for item in view.iterdir(_ELSEWHERE))
    return frozenset(n.removesuffix('.json') for n in names
                     if n.endswith('.json') and _PROFILE.fullmatch(n.removesuffix('.json')))


def _directory(view: HomeView, rel: str):
    # The (device, file id) one stat of the path gives, as `_home_target` compares them.
    info = _entry(view, rel)
    if info is None:
        return None
    if info is _UNKNOWN or info.dev is None or info.ino is None:
        return _UNKNOWN
    return info.dev, info.ino


def _elsewhere(home: HomeView, homes: Sequence[HomeView], target: str) -> bool | None:
    """Whether a stored run-elsewhere marker covers home, as `run_elsewhere_for_home` reads it.

    v0.23.4:hermes_cli/profiles_run_elsewhere.py:222-293 (unchanged logic through v1.0.2): the home
    is read as written (`<root>/profiles/<name>`, or the root itself) and as resolved; a marker under
    either reading's name and root covers it, and so does a marker of any other name of those roots
    whose home is the same directory (``default`` naming the root directory itself). A reading's root
    is read through the admitted view at that location (the installation root or any admitted home,
    e.g. a profile whose own `profiles/` holds the resolved directory). A reading whose marker folder
    lies outside every admitted view, or cannot be read or compared, is unknown.
    """
    if not _since(target, '0.23.4'):
        return False
    root = home if home.is_root else next((h for h in homes if h.is_root), None)
    if root is None:
        return None
    base = PurePath(root.location())
    places = {PurePath(home.location()): home, base: root}
    for view in homes:  # every admitted home is a recorded view of its own directory
        places.setdefault(PurePath(view.location()), view)
    written = base if home.is_root else base / 'profiles' / home.profile
    readings = list(dict.fromkeys((_reading(written), _reading(PurePath(home.location())))))
    listings = {}
    unknown = False
    for name, owner in readings:
        view = places.get(owner)
        if view is None:
            unknown = True  # e.g. a link to another installation's profile: its folder is not admitted
            continue
        if owner not in listings:
            listings[owner] = view, _marked(view)
        names = listings[owner][1]
        if names is _UNKNOWN:
            unknown = True
        elif name in names:
            return True
    own = None
    for view, names in listings.values():
        if names is _UNKNOWN:
            continue
        for name in sorted(names):
            if own is None:
                own = _directory(home, '')
            if not isinstance(own, tuple):
                return None
            other = _directory(view, '' if name == 'default' else f'profiles/{name}')
            if other is _UNKNOWN:
                unknown = True
            elif other == own:
                return True
    return None if unknown else False


def _roster_member(
    home: HomeView, homes: Sequence[HomeView], target: str, *, count: bool = False,
) -> bool | None:
    if home.is_root:
        return True if count else _not(_elsewhere(home, homes, target))
    root = next(h for h in homes if h.is_root)
    eligible = _named_eligible(home, root, target)
    if eligible is not True:
        return eligible
    if not count and _since(target, '0.21.5'):
        parked = _profile_flag(home, 'gateway.parked')
        if parked is not False:
            return _not(parked)
    standalone = _standalone(home, target)
    if standalone is not False:
        return _not(standalone)
    return True if count else _not(_elsewhere(home, homes, target))


def _not(answer: bool | None) -> bool | None:
    return None if answer is None else not answer


def _mux_enabled(settings, target, root, homes, facts):
    if settings is _UNKNOWN:
        return None
    explicit, _ = settings
    if explicit is True:
        return True
    if not _since(target, '0.21.4') or facts.implicit_blocked is True:
        return False
    if root is not None:
        eligible = [_roster_member(h, homes, target, count=True) for h in homes]
        if sum(x is not False for x in eligible) < 2:
            return False
        if facts.implicit_blocked is False and eligible.count(True) >= 2:
            return True
    return None


def _served_by_root(home, target, homes, route):
    member = _roster_member(home, homes, target)
    if member is not True:
        return member
    settings, enabled = route
    if not _since(target, '0.21.3') and settings is not _UNKNOWN:
        _, allow = settings
        if isinstance(allow, envfile.EnvUnknown):
            return None
        if allow is not None:
            # Non-list values serve default only. Invalid or reserved entries are dropped.
            entries = allow if isinstance(allow, list) else ()
            names = {s.strip().lower() for s in entries if isinstance(s, str)} - _ALLOW_RESERVED
            if home.profile not in names:
                return False
    return enabled


def _intent(home: HomeView, target: str):
    status = _json(home, 'gateway_state.json', target)
    if status is _UNKNOWN:
        return _UNKNOWN, _UNKNOWN
    desired = status.get('desired_state')
    legacy = status.get('gateway_state')
    value = desired if desired is not None else 'running' if legacy in ('draining', 'degraded') else legacy
    return desired, value if value is None or isinstance(value, str) else _UNKNOWN


def _slot_selected(home, target, homes, machine, facts, intent):
    if _since(target, '0.23.2'):
        if facts.foreground_home == home.id:
            return True
        if facts.foreground_home is None:
            return None  # unknown argv can change this slot's selection
        if home.is_root and isinstance(facts.foreground_home, str):
            owners = [h for h in homes if h.id == facts.foreground_home]
            if not owners:
                return None
            standalone = _standalone(owners[0], target)
            if standalone is not True:
                return standalone  # foreground replaces the s6 root slot unless standalone
    if home.is_root:
        return _root_slot(target, homes, intent)
    if home.profile == 'default':
        return False
    eligible = _profile_flag(home, 'SOUL.md')
    if eligible is not True:
        return eligible
    if _since(target, '0.21.4'):
        if not _since(target, '0.21.6'):
            return False
        standalone = _standalone(home, target)
        if standalone is not True:
            return standalone
    else:
        root = next((h for h in homes if h.is_root), None)
        parent_mux = facts.supervisor_multiplex
        if parent_mux is None and _since(target, '0.21.1') and root is not None:
            settings = _mux_settings(root, target, machine)
            if settings is not _UNKNOWN and settings[0] is True:
                return False  # stored typed mux says the slot is down; do not infer a start from absence
        if parent_mux is not False:
            return _not(parent_mux)
    return None if intent is _UNKNOWN else intent == 'running'


def _root_slot(target, homes, intent):
    if intent == 'running':
        return True
    undecided = intent is _UNKNOWN or intent is None
    if _since(target, '0.21.4'):
        for candidate in homes:
            if candidate.is_root or candidate.profile == 'default':
                continue
            slot = _profile_flag(candidate, 'SOUL.md')
            if slot is False:
                continue
            standalone = _standalone(candidate, target) if _since(target, '0.21.6') else False
            if standalone is True:
                continue
            child = _intent(candidate, target)[1]
            if child == 'running' and standalone is False and slot is True:
                return True
            if child is _UNKNOWN or child == 'running':
                undecided = True
    return None if undecided else False


def _named_fatal(home, target, machine):
    if not _since(target, '0.22.1'):
        return False
    standalone = _standalone(home, target)
    if standalone is not False:
        return _not(standalone)
    raw = _raw_config(home, target)
    env = _authored_env(home, target, machine)
    if raw is _UNKNOWN or env is _UNKNOWN or isinstance(env.get(_ENV), envfile.EnvUnknown):
        return None
    override = _token(env.get(_ENV))
    value = raw.get(_MUX)
    if value is None:
        value = effective_config.lookup(raw, f'gateway.{_MUX}')
    raw_true = (_token(value) is not False) if isinstance(value, str) else bool(value)
    if not (raw_true if override is None else override):
        return False  # implicit mux is downgraded to standalone, not fatal
    settings = _mux_settings(home, target, machine)
    if settings is _UNKNOWN:
        return None
    return True if settings[0] is True else None  # typed false can enter the guarded default


def _listener_ok(home: HomeView, target: str, machine: Machine | None) -> bool | None:
    if not _since(target, '1.0.1'):
        return True
    raw = _bytes(home, 'config.yaml')
    if raw is _UNKNOWN or _raw_config(home, target) is _UNKNOWN:
        return None
    env = _authored_env(home, target, machine)
    if env is _UNKNOWN:
        return None
    managed = machine.managed_file('config.yaml') if machine is not None else None
    try:
        if managed is not None:
            yaml_config.load(target, managed)
        resolved = effective_config.effective_config(
            target, raw if isinstance(raw, bytes) else None, managed, env,
        )
    except (ValueError, RecursionError, yaml_config.YAMLError, yaml_config.yaml.YAMLError):
        return None
    value = effective_config.lookup(resolved, 'gateway.api_port')
    if value is effective_config.NOT_REPRODUCIBLE or isinstance(value, envfile.EnvUnknown):
        return None
    if value in (None, '', '0') or (type(value) is int and value == 0):
        return True
    if isinstance(value, str) and re.fullmatch(r'0*[1-9][0-9]{0,4}', value):
        value = int(value.lstrip('0'))
    return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 65535


def _profile_roster_hidden(root: HomeView) -> bool:
    info = _entry(root, 'profiles')
    return info is _UNKNOWN or (info is not None and info.kind == 'dir' and _listing_forbidden(info))


def _installation(home: HomeView, homes: Sequence[HomeView]) -> tuple[HomeView, ...]:
    views = tuple(homes)
    roots = [h for h in views if h.is_root]
    if len(roots) != 1 or not any(h is home for h in views) or len({h.id for h in views}) != len(views):
        raise ValueError('launch scope requires the complete installation, including the requested view')
    root = roots[0]
    if _profile_roster_hidden(root):
        return views  # not safe to compare a roster the stored mode forbids enumerating
    expected = {p.removeprefix('profiles/') for p in root.iterdir('profiles') if root.is_dir(p)} if (
        root.is_dir('profiles')
    ) else set()
    if expected != {h.profile for h in views if not h.is_root}:
        raise ValueError('launch scope requires the complete installation profile roster')
    return views


def _gateway_local(home, target, homes, root, machine, facts):
    if not home.is_root:
        eligible = _named_eligible(home, root, target)
        if eligible is not True:
            return eligible
    elsewhere = _elsewhere(home, homes, target)
    if elsewhere is not False:
        return _not(elsewhere)
    desired, intent = _intent(home, target)
    if intent is _UNKNOWN:
        return None
    if facts.supervised is True:
        if home.is_root and _profile_roster_hidden(home):
            return None
        selected = _slot_selected(home, target, homes, machine, facts, intent)
        if selected is not True:
            return selected
    elif desired == 'stopped' and facts.foreground_home != home.id:
        return None  # only container_boot reads desired state to select a launch
    elif not home.is_root and home.id not in facts.independent_homes and facts.foreground_home != home.id:
        return None
    if not home.is_root:
        if _raw_config(home, target) is _UNKNOWN:
            return None
        veto = _named_fatal(home, target, machine)
        if veto is not False:
            return _not(veto)
    listener = _listener_ok(home, target, machine)
    if listener is not True:
        return listener
    return True if _gateway_surface(home, target) is True else None


def _gateway_resolution(home, target, prepared) -> tuple[bool | None, HomeView | None]:
    root, hidden, locals_, route, homes = prepared
    local, root_local = locals_[home.id], locals_[root.id]
    if home.is_root:
        return local, home if local is True else None
    if hidden:
        return (False if local is False else None), None
    if root_local is not True:
        return local, home if local is True else None
    served = _served_by_root(home, target, homes, route)
    if served is True:
        # Root serves this profile; that does not prove a separate gateway is absent.
        return (None, None) if local is True else (local, root)
    if served is None and local is True:
        return None, None
    return local, home if local is True else None


def gateway_start_established(
    home: HomeView, target: str, *, homes: Sequence[HomeView], machine: Machine | None = None,
    facts: LaunchFacts = _DEFAULT,
) -> bool | None:
    """True for a represented gateway process over home; False only for a proved negative.

    False means a stored veto, a fatal startup check or a known selector rules out a gateway process
    over this home; the mere absence of an independent launch fact is None, never False. Do not use a
    False finding for a named profile as evidence that no gateway serves it (a root process may).
    Supply the installation's views for topology and supervised slot decisions. None never permits writes.
    """
    return _scope_for(home, target, homes, machine, facts).gateway_start_established(home)


def gateway_launch_home(
    home: HomeView, target: str, *, homes: Sequence[HomeView], machine: Machine | None = None,
    facts: LaunchFacts = _DEFAULT,
) -> HomeView | None:
    """Return the selected process's view for home (possibly root), or None if none is proved."""
    return _scope_for(home, target, homes, machine, facts).gateway_launch_home(home)


def _execution_ledger(home: HomeView, target: str) -> bool:
    found = _tables(home, 'cron/executions.db')
    if found is _UNKNOWN:
        return False
    tables, _ = found
    return 'executions' in tables or (_since(target, '0.20.6') and 'cron_incidents' in tables)


def _ticker_marker(home: HomeView, name: str, target: str, latest: Decimal | None, newline: str) -> bool:
    raw = _bytes(home, f'cron/{name}', evidence=True)
    if not isinstance(raw, bytes):
        return False
    try:
        text = raw.decode('utf-8')
    except UnicodeError:
        return False
    suffix = ''
    if name == 'ticker_last_error':
        # `<epoch>\n<diagnostic.strip()>\n`: the frame is the first and the last LF; the diagnostic
        # between them is the writer's text as given, so it may itself hold CR or LF characters
        # (v2026.8.13:cron/scheduler_provider.py:249-268; v1.0.2:cron/jobs.py:1348-1351). Only its
        # ends are trimmed, which the check below keeps; a CR before a frame LF is not writer output.
        suffix = r'\n(?P<message>.+)\n'
        # The tagged writer is a text stream without newline= (v2026.8.13:cron/jobs.py:1005-1014;
        # v1.0.2:cron/jobs.py:1272-1279,1348-1351 via utils/files.py:444-452): on a platform that
        # translates, every LF it wrote is stored as that line ending and a CR it wrote stays a CR.
        # Undo exactly that, nothing else (the round trip refuses a bare LF in translated text). An
        # untranslated LF-only marker is still the writer's POSIX output and is read as such.
        if newline != '\n' and (lf := text.replace(newline, '\n')).replace('\n', newline) == text:
            text = lf
    elif name == 'ticker_heartbeat' and _since(target, '0.21.6'):
        suffix = r'(?: [1-9][0-9]*)?'
    match = re.fullmatch(r'([0-9]+\.[0-9]+)' + suffix, text, re.DOTALL)
    if match is None:
        return False
    if name == 'ticker_last_error':
        message = match['message']
        if not message or message.strip() != message:
            return False
    epoch = Decimal(match[1])
    return epoch > 0 and (latest is None or epoch <= latest)


def _scheduler_proof(
    home: HomeView, target: str, homes: Sequence[HomeView], latest: Decimal | None, newline: str,
) -> bool | None:
    elsewhere = _elsewhere(home, homes, target)
    root = next(h for h in homes if h.is_root)
    if elsewhere is not False:
        return _not(elsewhere)
    if not home.is_root:
        live = _named_eligible(home, root, target)
        if live is not True:
            return live
    if _execution_ledger(home, target) and any(
        _ticker_marker(home, name, target, latest, newline)
        for name in ('ticker_heartbeat', 'ticker_last_success', 'ticker_last_error')
    ):
        return True
    return None


def scheduler_start_established(
    home: HomeView, target: str, *, homes: Sequence[HomeView], machine: Machine | None = None,
    facts: LaunchFacts = _DEFAULT,
) -> bool | None:
    """True for a represented scheduler-owning boot reaching this home's existing ledger.

    Listing and manual runs can create a ledger; require a marker written by a ticker owner.
    Together they establish past ownership over this ledger, subject to stored vetoes and proved
    launch facts; they identify neither the next owning process nor any particular startup sweep.
    """
    return _scope_for(home, target, homes, machine, facts).scheduler_start_established(home)


def _desktop_serves(home, desktop, target, fleet):
    if not _since(target, '0.20.6'):
        return home.id == desktop.id
    if fleet is None:
        return None
    members, enabled = fleet
    return members[home.id] if enabled is True else home.id == desktop.id if enabled is False else None


def _scheduler_candidates(home, target, facts, prepared) -> tuple[dict[str, HomeView], bool]:
    desktop, gateways, fleet, root, root_members = prepared
    candidates = {}
    uncertain = facts.gateway_ticker is None or facts.desktop_home is None
    if facts.gateway_ticker is True:
        start, launch = gateways[home.id]
        if launch is not None:
            if _since(target, '0.20.2') or launch.id == home.id:
                candidates[launch.id] = launch
        elif start is None:
            uncertain = True
        # The later ticker roster is broader than adapter mux, but reservations are not stored proof.
        if (launch is None and _since(target, '0.21.4') and not home.is_root
                and gateways[root.id][0] is not False and root_members.get(home.id) is not False):
            uncertain = True
    if isinstance(facts.desktop_home, str):
        serves = _desktop_serves(home, desktop, target, fleet) if desktop is not None else None
        if serves is True and desktop is not None:
            candidates[desktop.id] = desktop
        elif serves is None:
            uncertain = True
    return candidates, uncertain


def scheduler_launch_home(
    home: HomeView, target: str, *, homes: Sequence[HomeView], machine: Machine | None = None,
    facts: LaunchFacts = _DEFAULT,
) -> HomeView | None:
    """Return the uniquely established scheduler process's launch view, not its ledger destination.

    A ledger alone does not distinguish embedded gateway recovery from Desktop recovery. Pass the
    tagged ticker selection facts when known; they are not implied by gateway startup or by jobs.
    If both processes live over the same physical home the placement, not the process, is settled.
    """
    return _scope_for(home, target, homes, machine, facts).scheduler_launch_home(home)


type _Gateway = tuple[bool | None, HomeView | None]
type _Answers = tuple[HomeView, _Gateway, _Gateway]


class _RecordingView:
    def __init__(self, view: HomeView):
        self.view = view
        self.inputs: dict[tuple[str, bool], EntryInfo | None] = {}
        self.listings: dict[str, tuple[str, ...]] = {}
        self.locations: dict[str, str] = {}

    def __getattr__(self, name):
        return getattr(self.view, name)

    def info(self, rel='', *, follow_symlinks=True):
        key = rel, follow_symlinks
        if key not in self.inputs:
            self.inputs[key] = self.view.info(rel, follow_symlinks=follow_symlinks)
        return self.inputs[key]

    def iterdir(self, rel=''):
        if rel not in self.listings:
            self.listings[rel] = tuple(sorted(self.view.iterdir(rel)))
        return iter(self.listings[rel])

    def location(self, rel=''):
        if rel not in self.locations:
            self.locations[rel] = self.view.location(rel)
        return self.locations[rel]

    def is_dir(self, rel):
        info = self.info(rel)
        return info is not None and info.kind == 'dir'

    def fingerprint(self):
        return (
            self.view, tuple(self.inputs.items()),
            tuple(self.listings.items()), tuple(self.locations.items()),
        )


type _Fingerprint = tuple[
    HomeView, tuple[tuple[tuple[str, bool], EntryInfo | None], ...],
    tuple[tuple[str, tuple[str, ...]], ...], tuple[tuple[str, str], ...],
]


@dataclass(frozen=True, slots=True)
class LaunchScope:
    """Immutable snapshot of launch answers for one visible installation and target."""

    target: str
    _answers: Mapping[str, _Answers]
    _inputs: tuple[_Fingerprint, ...]

    def validate(self, target: str) -> None:
        """Reject wrong-target or changed inputs before reusing a snapshot."""
        if target != self.target:
            raise ValueError(f'launch scope target is {self.target}, not {target}')
        for view, entries, listings, locations in self._inputs:
            if (any(view.info(p, follow_symlinks=follow) != old for (p, follow), old in entries)
                    or any(tuple(sorted(view.iterdir(p))) != old for p, old in listings)
                    or any(view.location(p) != old for p, old in locations)):
                raise ValueError(f'launch scope input changed for {view.id}; resolve again')

    def _for(self, home: HomeView, target: str | None = None) -> _Answers:
        if target is not None:
            self.validate(target)
        row = self._answers.get(home.id)
        if row is None or row[0] is not home:
            raise ValueError('launch scope requires the complete installation, including the requested view')
        return row

    def gateway_start_established(self, home: HomeView, *, target: str | None = None) -> bool | None:
        return self._for(home, target)[1][0]

    def gateway_launch_home(self, home: HomeView, *, target: str | None = None) -> HomeView | None:
        return self._for(home, target)[1][1]

    def scheduler_start_established(self, home: HomeView, *, target: str | None = None) -> bool | None:
        return self._for(home, target)[2][0]

    def scheduler_launch_home(self, home: HomeView, *, target: str | None = None) -> HomeView | None:
        return self._for(home, target)[2][1]


def _fleet(homes, target, desktop, hidden):
    if desktop is None or not _since(target, '0.20.6'):
        return None
    if hidden:
        return {}, None
    members = {h.id: _roster_member(h, homes, target) for h in homes}
    minimum = 1 if _since(target, '0.21.3') else 2
    if sum(v is True for v in members.values()) >= minimum:
        enabled = True
    elif sum(v is not False for v in members.values()) < minimum:
        enabled = False
    else:
        enabled = None
    return members, enabled


def _scheduler_pair(home, target, facts, prepared, proof) -> _Gateway:
    if proof is not True:
        return proof, None
    candidates, uncertain = _scheduler_candidates(home, target, facts, prepared)
    # Unknown launch inputs affect placement, not proof of a historical scheduler run.
    if candidates or facts.gateway_ticker is None or facts.desktop_home is None:
        answer = True
    else:
        answer = None if uncertain else False
    return answer, next(iter(candidates.values())) if not uncertain and len(candidates) == 1 else None


def resolve_launch_scope(
    homes: Sequence[HomeView], target: str, *, machine: Machine | None = None, facts: LaunchFacts = _DEFAULT,
) -> LaunchScope:
    """Read the complete installation once; reuse the result until the staged data changes."""
    homes = tuple(_RecordingView(home) for home in homes)
    root = next((h for h in homes if h.is_root), None)
    if root is None:
        raise ValueError('launch scope requires the complete installation, including the root view')
    homes = _installation(root, homes)
    hidden = _profile_roster_hidden(root)
    locals_ = {h.id: _gateway_local(h, target, homes, root, machine, facts) for h in homes}
    route = None
    if not hidden and locals_[root.id] is True and len(homes) > 1:
        settings = _mux_settings(root, target, machine)
        route = settings, _mux_enabled(settings, target, root, homes, facts)
    gateway_context = root, hidden, locals_, route, homes
    gateways = {h.id: _gateway_resolution(h, target, gateway_context) for h in homes}
    now = machine.now() if machine is not None else None
    latest = Decimal(str(now.timestamp())) if now is not None and now.utcoffset() is not None else None
    # Only a known translating platform admits the translated error framing; no Machine admits LF only.
    newline = machine.platform.newline if machine is not None else '\n'
    proofs = {h.id: _scheduler_proof(h, target, homes, latest, newline) for h in homes}
    desktop = next((h for h in homes if h.id == facts.desktop_home), None)
    fleet = _fleet(homes, target, desktop, hidden) if any(v is True for v in proofs.values()) else None
    root_members = {}
    if facts.gateway_ticker is True and not hidden and _since(target, '0.21.4'):
        root_members = {h.id: _roster_member(h, homes, target) for h in homes if not h.is_root}
    scheduler_context = desktop, gateways, fleet, root, root_members
    def original(pair):
        start, owner = pair
        return start, owner.view if owner is not None else None

    answers = {
        h.id: (h.view, original(gateways[h.id]), original(_scheduler_pair(
            h, target, facts, scheduler_context, proofs[h.id],
        )))
        for h in homes
    }
    return LaunchScope(target, MappingProxyType(answers), tuple(h.fingerprint() for h in homes))


def _scope_for(home, target, homes, machine, facts) -> LaunchScope:
    if not any(h is home for h in homes):
        raise ValueError('launch scope requires the complete installation, including the requested view')
    return resolve_launch_scope(homes, target, machine=machine, facts=facts)
