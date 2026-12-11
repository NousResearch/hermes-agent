"""Optional representations in credentials, gateway and home-layout (§1, §3).

Neither presence alone nor a file's mode is a marker. Keep credentials and
identifiers local to the predicate, never in the report. An older shape can
persist indefinitely when a feature goes unused.
"""

import json
from collections.abc import Iterator
from contextlib import suppress

from hermes_upgrade.detect.shapes import Shape, dated, mapping, number
from hermes_upgrade.engine.api import HomeView

JSON_VERSIONS = {
    "auth.json": ("version", 1),
    "shared/nous_auth.json": ("_schema", 1),
    "gateway-connections.json": ("version", 2),
    "gateway-connection-tokens.json": ("version", 1),
}
NOTICE = ".multiplex_opt_out_rewritten"
SIGN_IN = "free_tier/sign_in_offer.json"
CONNECTOR = "free_tier/connector_offer.json"
VAULT = "vault/vault.keyref"
BINDING = ".client-binding.json"


def files(home: HomeView) -> Iterator[str]:
    yield from (
        "cron/jobs.json",
        "sessions/sessions.json",
        "auth.json",
        "gateway.json",
        "gateway_state.json",
        ".env",
        "SOUL.md",
        VAULT,
    )
    if home.is_root:
        yield from (
            NOTICE,
            SIGN_IN,
            CONNECTOR,
            "shared/nous_auth.json",
            "gateway-connections.json",
            "gateway-connection-tokens.json",
        )
        with suppress(OSError, ValueError):
            if home.is_dir("profiles/.deleted"):
                yield from home.iterdir("profiles/.deleted")
    with suppress(OSError, ValueError):
        if home.is_dir("mcp-tokens"):
            yield from home.glob(f"mcp-tokens/*{BINDING}")


def _receipt(path: str, doc: dict) -> str | None:
    if path.endswith(BINDING):
        # credentials.md, OAuth client binding. The pre-wipe evidence and the
        # later settled binding are distinct but both introduced in 1.0.1.
        issuer = doc.get("evidence") or doc.get("issuer")
        if isinstance(doc.get("client_id"), str) and doc["client_id"] and isinstance(issuer, str) and issuer:
            return "1.0.1"
    elif path == "auth.json":
        grants = mapping(doc.get("plugin_oauth"))
        if any(
            isinstance(mapping(g).get("access_token"), str) and g["access_token"] for g in grants.values()
        ):
            return "0.22.3"
    elif path == VAULT:
        if (
            doc.get("storage") == "keychain"
            and doc.get("service") == "Hermes Agent vault key"
            and isinstance(doc.get("account"), str)
            and doc["account"].startswith("vault-")
        ):
            return "0.22.6"
    elif path in (SIGN_IN, CONNECTOR):
        if type(doc.get("first_task_at")) in (int, float):
            return "0.21.6" if path == SIGN_IN else "0.22.5"
    elif path in ("gateway-connections.json", "gateway-connection-tokens.json"):
        name, kind = ("connections", list) if path == "gateway-connections.json" else ("tokens", dict)
        if (
            doc.get("version") == JSON_VERSIONS[path][1]
            and type(doc.get("revision")) is int
            and isinstance(doc.get(name), kind)
        ):
            return "0.23.1"
    return None


def file_shape(home: HomeView, path: str) -> Shape:
    release = None
    if path.endswith(".json") or path == VAULT:
        doc = mapping(json.loads(home.read_text(path)))
        if path in JSON_VERSIONS:
            key, latest = JSON_VERSIONS[path]
            if (number(doc.get(key)) or 0) > latest:
                return Shape(status="newer")
        release = _receipt(path, doc)
    elif path == NOTICE:
        if home.read_text(path).startswith("gateway.multiplex_profiles: false is retired and was rewritten"):
            release = "0.21.5"
    elif path.startswith("profiles/.deleted/") and home.read_text(path) in ("deleted\n", "incomplete\n"):
        release = "0.23.4"
    return dated(release, (release,)) if release else Shape(status="undated")
