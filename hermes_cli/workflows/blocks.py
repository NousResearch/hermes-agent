"""Profile-owned workflow extensions. Persist stable names, never plugin code."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Callable

from agent.runtime_scope import bind_profile_scope
from .graph import PLUGIN_KINDS, identifier, json_text, plugin_source
from .loops import occurrence_id

_TYPES = {
    "string": str,
    "boolean": bool,
    "integer": int,
    "number": (int, float),
    "object": dict,
    "array": list,
}


@dataclass(frozen=True)
class Block:
    """Only the registration owner may originate this trigger."""

    owner: object
    kind: str
    title: str
    description: str
    version: int
    fields: dict[str, str]
    handler: Callable | None
    icon: str


def register(ctx, key, kind, title, version, description, fields, handler, icon):
    """Use the host registration ledger so reload, rollback and unload remove callbacks."""
    name = f"{ctx.plugin_id}:{identifier(key)}"
    registry = ctx._manager._workflow_blocks
    if name in registry or f"plugin_{kind}" not in PLUGIN_KINDS:
        raise ValueError("Duplicate or invalid workflow block")
    if not isinstance(icon, str) or (
        icon and not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", icon)
    ):
        raise ValueError("Expected a short workflow icon name")
    if type(version) is not int or version < 1:
        raise ValueError("Workflow version must be a positive integer")
    if not isinstance(title, str) or not title.strip() or len(title) > 120:
        raise ValueError("Workflow block needs a short title")
    if not isinstance(description, str) or len(description) > 500:
        raise ValueError("Invalid workflow block description")
    if (kind == "trigger" and handler is not None) or (
        kind != "trigger" and not callable(handler)
    ):
        raise ValueError("Only actions and conditions need a handler")
    fields = {} if fields is None else fields
    if not isinstance(fields, dict) or len(fields) > 80:
        raise ValueError("Expected a mapping of output fields")
    if kind == "condition" and fields:
        raise ValueError("Conditions return a boolean and cannot declare fields")
    for field, value in fields.items():
        identifier(field)
        if not isinstance(value, str) or value not in _TYPES:
            raise ValueError("Unsupported workflow field type")
    block = Block(
        ctx, f"plugin_{kind}", title, description, version, dict(fields), handler, icon
    )
    return ctx._register_entry(
        "workflow_block",
        name,
        registry,
        block,
        "Plugin %s registered workflow block %s",
        name,
    )


def _registry(home: Path) -> dict[str, Block]:
    from hermes_cli.plugins import get_plugin_manager

    with bind_profile_scope(home, hydrate_secrets=False):
        manager = get_plugin_manager()
        manager.discover_and_load()
        return manager._workflow_blocks.copy()


def catalog(home: Path) -> list[dict]:
    """Expose metadata for installed blocks in the requested profile only."""
    return [
        {
            "block": name,
            "kind": b.kind,
            "version": b.version,
            "title": b.title,
            "description": b.description,
            "fields": b.fields.copy(),
            **({"icon": b.icon} if b.icon else {}),
        }
        for name, b in sorted(_registry(home).items())
    ]


def _resolve(registry, kind, config):
    block = registry.get(config["block"])
    if (
        block is None
        or block.kind != kind
        or type(config["version"]) is not int
        or block.version != config["version"]
    ):
        raise ValueError(
            f"Unavailable plugin block {config['block']} v{config['version']}"
        )
    return block


def validate(home, graph, included):
    """Keep missing blocks editable but prevent partial execution of affected graphs."""
    steps = [
        s
        for s in graph.steps.values()
        if s["kind"] in PLUGIN_KINDS and s["id"] in included
    ]
    if steps:
        registry = _registry(home)
        for step in steps:
            _resolve(registry, step["kind"], step["config"])


def _trigger(ctx, key, version):
    config = {"block": f"{ctx.plugin_id}:{identifier(key)}", "version": version}
    block = _resolve(ctx._manager._workflow_blocks, "plugin_trigger", config)
    if block.owner is not ctx:
        raise ValueError("Trigger registration is no longer active")
    return config, block


def targets(ctx, key, version):
    """Expose matching IDs and names without disclosing other workflow definitions."""
    from .store import Store

    config, _ = _trigger(ctx, key, version)
    return [
        {"id": doc["id"], "name": doc["name"]}
        for doc in Store(ctx._manager.owner_home).definitions()
        if sum(
            step["kind"] == "plugin_trigger"
            and config.items() <= step["config"].items()
            for step in doc["scenario"]["steps"]
        )
        == 1
    ]


def _check_fields(block, output):
    if not isinstance(output, dict):
        raise ValueError("Expected a JSON object from the workflow block")
    for field, kind in block.fields.items():
        value = output.get(field)
        if not isinstance(value, _TYPES[kind]) or (
            kind in ("integer", "number") and type(value) is bool
        ):
            raise ValueError(f"Expected {kind} field {field}")
    json_text(output)


def deliver(ctx, key, workflow, delivery, payload, version):
    """The stable delivery ID acknowledges admission, independently of downstream execution."""
    from .runner import start

    config, block = _trigger(ctx, key, version)
    if not isinstance(delivery, str) or not delivery.strip() or len(delivery) > 512:
        raise ValueError("A stable delivery ID is required")
    _check_fields(block, payload)
    home = ctx._manager.owner_home
    with bind_profile_scope(home, hydrate_secrets=False):
        run, _ = start(
            home, workflow, payload, plugin_source(config, workflow), delivery
        )
    return run["id"]


def execute(home, state, step, data):
    """Supply a separate origin from the stored run, never from untrusted payload fields."""
    with bind_profile_scope(home, hydrate_secrets=False):
        block = _resolve(_registry(home), step["kind"], step["config"])
        key = step["id"]
        origin = {
            "source": state["source"],
            "run_id": state["id"],
            "workflow": state["workflow"],
            "step": key,
            "occurrence_id": occurrence_id(state["id"], key, state["nodes"][key]),
            "test": "test" in state,
        }
        result = block.handler(data, origin)
        if block.kind == "plugin_condition":
            if type(result) is not bool:
                raise ValueError("A plugin condition must return a boolean")
            return ("true" if result else "false"), result
        _check_fields(block, result)
        return "out", result
