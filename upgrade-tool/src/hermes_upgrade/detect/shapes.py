"""Dated shapes, not a second implementation of the migrations' needed tests."""

import json
from dataclasses import dataclass
from typing import Literal

import yaml

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.versions import index_of

CONFIG = "config.yaml"
CACHE = "cache/schema_columns.json"
STATE = "state.db"
SHARED = "shared-state.db"
BOARD = "kanban.db"
EXECUTIONS = "cron/executions.db"
DELIVERIES = "cron/deliveries.db"
NOTEPAD = "cron/notepad.db"
METRICS = "telemetry/shared_metrics/metrics.sqlite3"
VERIFY = "verification_evidence.db"
RUNS = "runs_idempotency.db"
RESPONSES = "response_store.db"
MEMORY = "memory_store.db"
ROOM = "room"
BASE = RELEASES[0]

# config.md §2. Intermediate rung numbers aren't shipped latest stamps.
STAMPS = {
    BASE: 33,
    "0.20.1": 34,
    "0.20.2": 37,
    "0.20.5": 38,
    "0.20.6": 39,
    "0.21.1": 41,
    "0.21.2": 42,
    "0.21.3": 44,
    "0.21.4": 45,
    "0.21.5": 46,
    "0.21.6": 50,
    "0.22.1": 51,
    "0.22.6": 52,
    "0.23.1": 53,
    "0.23.3": 54,
    "0.23.6": 56,
    "1.0.0": 57,
}

# schema_columns.json is a derivative, not evidence about the DB beside it. These are
# SCHEMA_SQL fingerprints, extracted from the actual releases' golden cache files.
HASHES = {
    "0.20.1": "c87efa081022ef5954172f4141750659d4828be57324f2a284d3b8f21c6fc8e8",
    "0.20.2": "a90c89bca9c543f55076f2c46ed3dd6372a14432d8725f6c8e60257aa5f30e29",
    "0.20.6": "b4e9fe627917d305aa49771ec9e0c6663ce4889d5520b3b4a633349443132c25",
    "0.21.0": "32ca2d7536919c134fb133a276661c9ec8ba0d3bebf7fd93193e0c7d64ee97c7",
    "0.21.1": "f2bcbc15de7a3add3136593821e2aeaad32431d82bd46c27f514af7706ab1989",
    "0.21.2": "d67ed109da96cc3314f7bbc427784d8c6fe8c7f56a5bbb7fd682f45c061b355f",
    "0.21.4": "4b2a51d745c71f8f616581f2b371fa560ceeaefd8d06116cbc5011e0f34b3876",
    "0.21.6": "e56a0193af74808a2cda28166562ab6c50479915d269a0bc09d5e59f234a2966",
    "0.22.1": "0c9d65eb9277f44da64ef4a42a43756b8649b2ea6646b19e673bc28e6120e5ac",
    "0.22.3": "abe1cb3853f0567a4c533be14f5b268dc58e87093ccacfef9c002e804f61d1d9",
    "0.23.2": "698673dcf3cae5e6ba4edb7185f65043f363f7717960468ab5f427e71050d98b",
    "0.23.3": "4be103af561c068beeb463890ad96ec527bd75f32e1d051c0c8226bd6662db0c",
    "1.0.0": "c04c6dd05f40900d7068e8a0230bc0109fe1676dc0f04cc9d343a99951e36e21",
}


@dataclass(frozen=True, slots=True)
class Shape:
    level: str | None = None
    status: Literal["known", "unknown", "older", "newer", "undated"] = "unknown"
    milestones: tuple[str, ...] = ()

    def proves(self, target: str) -> bool:
        return self.level is not None and index_of(self.level) >= index_of(target)


def dated(level: str, milestones) -> Shape:
    return Shape(level, "known", tuple(milestones))


def mapping(value) -> dict:
    return value if isinstance(value, dict) else {}


def number(value) -> int | None:
    if type(value) is int or (isinstance(value, str) and value.strip().lstrip("-").isdecimal()):
        return int(value)
    return None


def _pending(doc: dict) -> int:
    """Earliest contradicting structural residue (config.md §3).

    Don't date preferences: even a fresh 1.0.2 can contain clarify_timeout: 3600,
    and #57 permits a re-pinned 250. Only check obsolete representations.
    """
    if "max_async_children" in mapping(doc.get("delegation")):
        return 34
    enabled = mapping(doc.get("plugins")).get("enabled")
    if isinstance(enabled, list) and any(x in enabled for x in ("nemo_relay", "observability/nemo_relay")):
        return 38
    for name in ("platform_toolsets", "known_builtin_toolsets"):
        if any(isinstance(v, list) and "bfl" in v for v in mapping(doc.get(name)).values()):
            return 39
    cron = mapping(doc.get("cron"))
    if cron.get("model_drift_guard") is not None:
        return 42
    if "multiplex_profile_allowlist" in mapping(doc.get("gateway")):
        return 43
    for server in mapping(doc.get("mcp_servers")).values():
        flag = mapping(server).get("disabled")
        if (isinstance(flag, int | float) and flag) or str(flag).strip().lower() in (
            "true",
            "1",
            "yes",
            "on",
        ):
            return 46
    if mapping(doc.get("terminal")).get("vercel_runtime") == "node24":
        return 49
    if mapping(doc.get("security")).keys() & {
        "tirith_enabled",
        "tirith_path",
        "tirith_timeout",
        "tirith_fail_open",
    }:
        return 50
    if "bot_chat_delivery_timeout_seconds" in cron:
        return 51
    if mapping(doc.get("browser")).keys() & {"backend", "extension_control"}:
        return 52
    return 58


def config(text: str) -> tuple[Shape, str | None]:
    # YAML 1.1, last duplicate wins, without inserting any defaults.
    doc = mapping(yaml.safe_load(text))
    path = mapping(mapping(doc.get("plugins")).get("hermes-memory-store")).get("db_path")
    custom = path if isinstance(path, str) else None
    stamp = number(doc.get("_config_version"))
    if stamp is None:
        return Shape(), custom
    if stamp < 33:
        return Shape(status="older"), custom
    if stamp > 57:
        return Shape(status="newer"), custom
    bound = min(stamp, _pending(doc) - 1)
    return dated(max((r for r, n in STAMPS.items() if n <= bound), key=index_of), STAMPS), custom


def cache(text: str) -> Shape:
    doc = mapping(json.loads(text))
    tables = mapping(doc.get("tables"))
    if not {"last_read_at", "title_source"} <= mapping(tables.get("sessions")).keys():
        return Shape()
    for release, fingerprint in HASHES.items():
        if doc.get("schema_hash") == fingerprint:
            return dated(release, HASHES)
    return Shape()
