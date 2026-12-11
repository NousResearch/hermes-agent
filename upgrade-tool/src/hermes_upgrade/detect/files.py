"""Optional representations in credentials, gateway and home-layout (§1, §3).

Neither presence alone nor a file's mode is a marker. Keep credentials and
identifiers local to the predicate, never in the report. An older shape can
persist indefinitely when a feature goes unused.
"""

import json
import re
import tomllib
from collections.abc import Iterator
from contextlib import suppress

from hermes_upgrade.detect.shapes import BASE, Shape, dated, mapping, number
from hermes_upgrade.engine.api import HomeView

PROMPT = ".skills_prompt_snapshot.json"
PREFS = "ui-preferences.json"
ACHIEVEMENTS = "plugin-data/hermes-achievements/"
JSON_VERSIONS = {
    PROMPT: ("version", 5),
    PREFS: ("version", 1),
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
        PROMPT,
        "relay-plugins.toml",
        "channel_directory.json",
        "skills/.sync_state",
        "skills/.sync_manifest",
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
            "install_id",
            PREFS,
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
    for pattern in (
        "mcp-tokens/*.json",
        "platforms/pairing/*.json",
        "backups/config/config.yaml.*",
        "config.yaml.bak.*",
        "plugins/hermes-achievements/*.json",
        ACHIEVEMENTS + "*.json",
        "kanban/boards/*/board.json",
        "models/*.*",
        "checkpoints/legacy-*/*/HEAD",
    ):
        with suppress(OSError, ValueError):
            yield from home.glob(pattern)


def _prompt(doc: dict) -> Shape:
    manifest = doc.get("manifest")
    if not isinstance(manifest, dict) or not isinstance(doc.get("skills"), list):
        return Shape()
    version = number(doc.get("version"))
    levels = {2: BASE, 3: "0.21.5", 4: "0.21.6", 5: "0.22.6"}
    if version not in levels:
        return Shape()
    level = levels[version]
    # Empty manifests cannot show the tuple expansion, and empty prompts
    # can reuse a v5 cache without a description limit indefinitely.
    milestones = [BASE, "0.21.5", "0.21.6", "0.22.6"]
    if manifest:
        milestones.insert(1, "0.21.4")
        milestones.append("0.23.4")
        lengths = {len(row) for row in manifest.values() if isinstance(row, list)}
        if version == 2 and lengths == {4}:
            level = "0.21.4"
        width = 5 if version == 5 else 2 if level == BASE else 4
        for row in manifest.values():
            if not isinstance(row, list) or len(row) != width or any(type(n) is not int for n in row[:4]):
                return Shape()
            if width == 5 and not isinstance(row[-1], str):
                return Shape()
    if version == 5 and type(doc.get("desc_limit")) is int:
        level = "0.23.4"
        if not manifest:
            milestones.append(level)
    return dated(level, milestones)


def _receipt(path: str, doc: dict) -> str | None:
    if (
        path.startswith(ACHIEVEMENTS)
        and path.removeprefix(ACHIEVEMENTS) in ("state.json", "scan_checkpoint.json", "scan_snapshot.json")
        and doc
    ):
        return "0.20.4"
    if (
        path == PREFS
        and doc.get("version") == 1
        and isinstance(doc.get("values"), dict)
        and type(doc.get("revision")) is int
        and isinstance(doc.get("generation"), str)
    ):
        return "0.22.6"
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
    if path.startswith("backups/config/"):
        # Layout only: never load credential-bearing historical copies.
        if re.fullmatch(r"backups/config/config\.yaml\.(?:good|bak)\.[0-9]{8}-[0-9]{6}", path):
            release = "0.21.3"
    elif path == "install_id":
        if re.fullmatch("[a-f0-9]{32}", home.read_text(path).strip()):
            release = "0.20.4"
    elif path == "relay-plugins.toml":
        doc = tomllib.loads(home.read_text(path))
        if doc.get("version") == 1 and isinstance(doc.get("components"), list) and doc["components"]:
            release = "0.21.4"
    elif path == ".env":
        text = home.read_text(path)
        if "# migrated to relay-plugins.toml: HERMES_NEMO_RELAY_" in text and re.search(
            r"^HERMES_NEMO_RELAY_PLUGINS_TOML=", text, re.MULTILINE
        ):
            release = "0.21.4"
        elif re.search(r"^HERMES_NEMO_RELAY_AT[IO]F_\w+=", text, re.MULTILINE):
            return Shape(status="undated", milestones=("0.21.4",))
    elif path.endswith(".json") or path == VAULT:
        doc = mapping(json.loads(home.read_text(path)))
        if path in JSON_VERSIONS:
            key, latest = JSON_VERSIONS[path]
            if (number(doc.get(key)) or 0) > latest:
                return Shape(status="newer")
        if path == PROMPT:
            return _prompt(doc)
        release = _receipt(path, doc)
    elif path == NOTICE:
        if home.read_text(path).startswith("gateway.multiplex_profiles: false is retired and was rewritten"):
            release = "0.21.5"
    elif path.startswith("profiles/.deleted/") and home.read_text(path) in ("deleted\n", "incomplete\n"):
        release = "0.23.4"
    return dated(release, (release,)) if release else Shape(status="undated")
