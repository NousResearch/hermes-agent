"""Validate the scenario and compute its execution order.

The steps, edges and sourceHandle fields follow the canvas/runner contract from
NousResearch/hermes-agent#94367 and patrykkopycinski/hermes-agent#3.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
import json
import operator
import re
from typing import Any


TRIGGERS = frozenset({"trigger", "schedule", "webhook", "plugin_trigger"})
PLUGIN_KINDS = frozenset({"plugin_trigger", "plugin_action", "plugin_condition"})
KINDS = (
    TRIGGERS
    | PLUGIN_KINDS
    | {"script", "if", "switch", "agent", "channel", "approval", "wait", "loop"}
)
MAX_LOOP_ITEMS = 100
MAX_PAYLOAD_BYTES = 1024 * 1024
MAX_SCRIPT_SOURCE_BYTES = 64 * 1024
SCRIPT_EXTENSIONS = {"python": ".py", "javascript": ".js"}
_SCRIPT_FILENAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,110}\.(py|js|mjs|cjs)")
_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")
MISSING = object()
_ORDER = {"gt": operator.gt, "gte": operator.ge, "lt": operator.lt, "lte": operator.le}


def identifier(value: Any) -> str:
    """Return a validated ID that can also be used as a filename component."""
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("IDs must be 1–64 letters, digits, hyphens or underscores")
    return value


def json_text(value: Any, limit: int = MAX_PAYLOAD_BYTES) -> str:
    """Encode bounded JSON for storage or a step input. Reject nonfinite numbers."""
    encoded = json.dumps(
        value, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    if len(encoded) > limit:
        raise ValueError("Workflow data exceeds the size limit")
    return encoded


@dataclass(frozen=True)
class Graph:
    """A validated definition and the topology the runner reads from it."""

    document: dict
    order: tuple[str, ...]
    steps: dict[str, dict]
    incoming: dict[str, list[tuple[str, str]]]
    ports: dict[str, set[str]]
    loop_bodies: dict[str, tuple[str, ...]]
    loop_owner: dict[str, str]

    def trigger(
        self, source: str, selected: str | None, through: str | None = None
    ) -> str:
        """Resolve the entry node and preserve older externally triggered single-root graphs."""
        included = self.upstream(through) if through is not None else self.steps
        triggers = {
            key: self.steps[key]["kind"]
            for key in self.order
            if key in included and self.steps[key]["kind"] in TRIGGERS
        }
        kind = source.split(":", 1)[0]
        if kind == "plugin_trigger":
            candidates = [
                key
                for key, candidate in triggers.items()
                if candidate == kind
                and plugin_source(self.steps[key]["config"], self.document["id"])
                == source
            ]
            if len(candidates) != 1 or selected not in (None, candidates[0]):
                raise ValueError("Workflow needs one matching plugin trigger")
            return candidates[0]
        if selected is not None:
            if selected not in triggers or kind not in (
                "manual",
                "test",
                triggers[selected],
            ):
                raise ValueError("The requested trigger does not start this run")
            return selected
        if kind == "webhook" and ":" in source:
            route = source.split(":", 1)[1]
            matches = [
                key
                for key in triggers
                if self.steps[key].get("config", {}).get("route") == route
            ]
            if len(matches) == 1:
                return matches[0]
            if any(candidate == "webhook" for candidate in triggers.values()):
                raise ValueError(
                    "This webhook route is not connected to a workflow trigger"
                )
        preferred = (
            "trigger" if kind in ("manual", "test", "schedule", "webhook") else kind
        )
        matches = [key for key, candidate in triggers.items() if candidate == preferred]
        if len(matches) == 1:
            return matches[0]
        if len(triggers) == 1 and (
            kind in ("manual", "test") or next(iter(triggers.values())) == "trigger"
        ):
            return next(iter(triggers))
        raise ValueError("Choose which workflow trigger starts this run")

    def upstream(self, target: str) -> set[str]:
        """Return the target and all predecessors that can contribute to its inputs."""
        if target not in self.steps:
            raise ValueError(f"Unknown test target: {target}")
        needed = set()
        pending = [target, *self.loop_bodies.get(target, ())]
        while pending:
            key = pending.pop()
            if key not in needed:
                needed.add(key)
                for source, handle in self.incoming[key]:
                    pending.append(source)
                    if handle != "item":
                        pending.extend(self.loop_bodies.get(source, ()))
        return needed


def _fields(config: dict, allowed: set[str]) -> None:
    """Reject unrecognized config fields and validate the title shared by every step."""
    if config.keys() - allowed - {"title"}:
        raise ValueError("Unknown step configuration field")
    if "title" in config and (
        not isinstance(config["title"], str) or len(config["title"]) > 120
    ):
        raise ValueError("Step title must be at most 120 characters")


def _predicate_config(config: dict) -> None:
    """Validate the shape of a condition before the runner evaluates its data path."""
    if (
        not isinstance(config.get("path"), str)
        or not config["path"].startswith(("payload.", "inputs.", "outputs."))
        or any(not part for part in config["path"].split("."))
    ):
        raise ValueError("Condition paths start with payload., inputs. or outputs.")
    operation = config.get("op")
    if operation not in ("eq", "ne", "exists", "missing", *_ORDER):
        raise ValueError("Unknown condition operator")
    if operation in ("eq", "ne") and "value" not in config:
        raise ValueError("The condition needs a comparison value")
    if operation in tuple(_ORDER) and type(config.get("value")) not in (int, float):
        raise ValueError("The condition needs a numeric comparison value")


def script_language(filename: str) -> str:
    """Validate a profile-local script filename and identify its language."""
    if not isinstance(filename, str) or not _SCRIPT_FILENAME.fullmatch(filename):
        raise ValueError("Script file must be a Python or JavaScript filename")
    return "python" if filename.endswith(".py") else "javascript"


def _script_config(config: dict) -> None:
    """Accept a legacy filename or a bounded inline program as mutually exclusive formats."""
    _fields(config, {"file", "language", "source"})
    if "file" in config:
        if "source" in config or "language" in config:
            raise ValueError("Use a script file or inline source for each step")
        script_language(config["file"])
        return
    if config.get("language") not in ("python", "javascript"):
        raise ValueError("Choose Python or JavaScript for the script")
    source = config.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Script source cannot be empty")
    if len(source.encode("utf-8")) > MAX_SCRIPT_SOURCE_BYTES:
        raise ValueError("Script source must be at most 64 KiB")


def _loop_ports(config: dict) -> set[str]:
    """Validate the loop mode and determine which completion edges it can follow."""
    mode = config.get("mode", "list")
    if mode == "list":
        _fields(config, {"mode", "path", "max_items"})
        path = config.get("path")
        if not isinstance(path, str) or (
            path != "payload"
            and (
                not path.startswith(("payload.", "inputs.", "outputs."))
                or any(not key for key in path.split("."))
            )
        ):
            raise ValueError("Loop array paths start with payload, inputs. or outputs.")
        limit = config.get("max_items", MAX_LOOP_ITEMS)
        if type(limit) is not int or not 1 <= limit <= MAX_LOOP_ITEMS:
            raise ValueError(f"Loop maximum items must be 1–{MAX_LOOP_ITEMS}")
        return {"item", "done"}
    if mode not in ("count", "while"):
        raise ValueError("Unknown loop mode")
    _fields(config, {"mode", "max_attempts", "condition"})
    limit = config.get("max_attempts")
    if type(limit) is not int or not 1 <= limit <= MAX_LOOP_ITEMS:
        raise ValueError(f"Loop attempts must be 1–{MAX_LOOP_ITEMS}")
    if mode == "count" and "condition" not in config:
        return {"item", "done"}
    condition = config.get("condition")
    if not isinstance(condition, dict) or condition.keys() - {"path", "op", "value"}:
        raise ValueError("A conditional loop needs a condition")
    _predicate_config(condition)
    return {"item", "success", "exhausted"}


def plugin_source(config: dict, workflow: str) -> str:
    """Bind a delivery to the plugin, contract version and intended saved workflow."""
    return f"plugin_trigger:{config['block']}:{config['version']}:{workflow}"


def _ports(kind: str, config: dict) -> set[str]:
    """Validate config for the step kind and return the output handles its edges can use."""
    if kind == "channel":
        from .channels import validate

        _fields(config, {"platform", "recipient", "body", "subject"})
        validate(config)
        return {"out"}
    if kind in PLUGIN_KINDS:
        _fields(config, {"block", "version"})
        if (
            not isinstance(config.get("block"), str)
            or not re.fullmatch(
                r"[A-Za-z0-9_./-]{1,160}:[A-Za-z0-9_-]{1,64}", config["block"]
            )
            or type(config.get("version")) is not int
            or config["version"] < 1
        ):
            raise ValueError("Invalid plugin workflow block or version")
        return {"true", "false"} if kind == "plugin_condition" else {"out"}
    if kind == "if":
        _fields(config, {"path", "op", "value"})
        _predicate_config(config)
        return {"true", "false"}
    if kind == "switch":
        _fields(config, {"cases"})
        cases = config.get("cases")
        if not isinstance(cases, list) or not 1 <= len(cases) <= 20:
            raise ValueError("Switch needs 1–20 cases")
        ports = {"default"}
        for case in cases:
            if not isinstance(case, dict) or set(case) - {"id", "path", "op", "value"}:
                raise ValueError("Invalid switch case")
            port = identifier(case.get("id"))
            if port in ports:
                raise ValueError("Duplicate or reserved switch case ID")
            ports.add(port)
            _predicate_config(case)
        return ports
    if kind == "loop":
        return _loop_ports(config)
    if kind == "script":
        _script_config(config)
        return {"out"}
    validators = {
        "trigger": (set(), lambda: True),
        "schedule": (
            {"schedule"},
            lambda: (
                isinstance(config.get("schedule"), str)
                and 0 < len(config["schedule"].strip()) <= 120
            ),
        ),
        "webhook": ({"route"}, lambda: bool(identifier(config.get("route")))),
        "agent": (
            {"profile", "prompt"},
            lambda: (
                bool(identifier(config.get("profile")))
                and isinstance(config.get("prompt"), str)
                and 0 < len(config["prompt"].strip()) <= 16000
            ),
        ),
        "approval": (
            {"message"},
            lambda: (
                isinstance(config.get("message"), str)
                and 0 < len(config["message"].strip()) <= 2000
            ),
        ),
        "wait": (
            {"seconds"},
            lambda: (
                type(config.get("seconds")) is int and 1 <= config["seconds"] <= 604800
            ),
        ),
    }
    fields, valid = validators[kind]
    if kind == "agent":
        fields.update({"model", "provider"})
        if ("model" in config) != ("provider" in config) or any(
            key in config
            and (
                not isinstance(config[key], str)
                or not 0 < len(config[key].strip()) <= 256
            )
            for key in ("model", "provider")
        ):
            raise ValueError("An agent model override requires a model and provider")
    _fields(config, fields)
    if not valid():
        raise ValueError(f"Invalid {kind} step configuration")
    return {"approved", "rejected"} if kind == "approval" else {"out"}


def _steps(raw: list) -> tuple[dict, dict]:
    """Index steps and their valid output handles while rejecting duplicate IDs."""
    steps, ports = {}, {}
    for step in raw:
        if not isinstance(step, dict) or set(step) - {
            "id",
            "kind",
            "config",
            "position",
        }:
            raise ValueError("Invalid workflow step")
        key = identifier(step.get("id"))
        kind, config = step.get("kind"), step.get("config", {})
        if (
            key in steps
            or not isinstance(kind, str)
            or kind not in KINDS
            or not isinstance(config, dict)
        ):
            raise ValueError(f"Invalid or duplicate step {key}")
        point = step.get("position", {"x": 0, "y": 0})
        if (
            not isinstance(point, dict)
            or set(point) != {"x", "y"}
            or any(
                type(value) not in (int, float) or not -10000 <= value <= 10000
                for value in point.values()
            )
        ):
            raise ValueError(f"Invalid position for step {key}")
        ports[key] = _ports(kind, config)
        steps[key] = step
    return steps, ports


def _connections(raw: list, ports: dict) -> tuple[dict, dict]:
    """Index edges in both directions after validating their endpoints and output handles.

    Incoming edges keep their handles so the runner can tell whether a predecessor
    selected that edge.
    """
    incoming, outgoing = defaultdict(list), defaultdict(list)
    seen = set()
    for edge in raw:
        if not isinstance(edge, dict) or set(edge) - {
            "source",
            "target",
            "sourceHandle",
        }:
            raise ValueError("Invalid workflow connection")
        source, target = identifier(edge.get("source")), identifier(edge.get("target"))
        handle = identifier(edge.get("sourceHandle", "out"))
        connection = source, target, handle
        if (
            handle not in ports.get(source, ())
            or target not in ports
            or connection in seen
        ):
            raise ValueError(
                f"Invalid or duplicate connection {source} → {target} ({handle})"
            )
        seen.add(connection)
        incoming[target].append((source, handle))
        outgoing[source].append(target)
    return incoming, outgoing


def _execution_order(steps: dict, incoming: dict, outgoing: dict) -> tuple[str, ...]:
    """Order each connected component from its trigger nodes.

    A step reached through multiple edges enters the order only after every
    incoming edge is counted. Unvisited steps indicate a cycle.
    """
    roots = [key for key in steps if not incoming[key]]
    triggers = [key for key, step in steps.items() if step["kind"] in TRIGGERS]
    if not roots or roots != triggers:
        raise ValueError("Every workflow branch must start at a trigger node")
    if sum(steps[key]["kind"] == "trigger" for key in triggers) > 1:
        raise ValueError("A workflow supports one manual trigger")
    plugins = [
        (steps[key]["config"]["block"], steps[key]["config"]["version"])
        for key in triggers
        if steps[key]["kind"] == "plugin_trigger"
    ]
    if len(plugins) != len(set(plugins)):
        raise ValueError("Each plugin trigger must be unique within a workflow")
    routes = [
        steps[key]["config"]["route"]
        for key in triggers
        if steps[key]["kind"] == "webhook"
    ]
    if len(routes) != len(set(routes)):
        raise ValueError("Each webhook trigger needs its own route")
    ready, order = deque(roots), []
    remaining = {key: len(incoming[key]) for key in steps}
    while ready:
        source = ready.popleft()
        order.append(source)
        for target in outgoing[source]:
            remaining[target] -= 1
            if remaining[target] == 0:
                ready.append(target)
    if len(order) != len(steps):
        raise ValueError("Workflow connections must be acyclic")
    return tuple(order)


def _loop_bodies(steps, incoming, outgoing, order):
    """Find nested item regions and assign each step to its innermost loop."""
    entries = defaultdict(list)
    for target, parents in incoming.items():
        for source, handle in parents:
            if handle == "item" and steps[source]["kind"] == "loop":
                entries[source].append(target)
    regions = {}
    for loop in (key for key in order if steps[key]["kind"] == "loop"):
        pending = list(entries[loop])
        if not pending:
            raise ValueError(f"Loop {loop} needs a connection from its item output")
        body = set()
        while pending:
            key = pending.pop()
            if key in body:
                continue
            body.add(key)
            pending.extend(outgoing[key])
        regions[loop] = body

    owners = {}
    for loop, body in sorted(regions.items(), key=lambda pair: len(pair[1])):
        for key in body:
            if any(
                source not in body and (source, handle) != (loop, "item")
                for source, handle in incoming[key]
            ):
                raise ValueError(
                    f"Step {key} must stay inside loop {loop}'s item branch. Use a completion output to continue."
                )
            if key in owners and owners[key] not in body:
                raise ValueError(
                    f"Step {key} cannot belong to overlapping loop item branches"
                )
            owners.setdefault(key, loop)
    bodies = {
        loop: tuple(key for key in order if key in body)
        for loop, body in regions.items()
    }
    return bodies, owners


def parse(document: dict) -> Graph:
    """Validate a versioned workflow definition and build its execution topology.

    Invalid definitions raise ValueError before they can be saved or executed.
    """
    if not isinstance(document, dict) or set(document) != {"id", "name", "scenario"}:
        raise ValueError("Workflow needs an ID, name and scenario")
    identifier(document["id"])
    if (
        not isinstance(document["name"], str)
        or not 0 < len(document["name"].strip()) <= 120
    ):
        raise ValueError("Workflow name must be 1–120 characters")
    shape = document["scenario"]
    if (
        not isinstance(shape, dict)
        or set(shape) != {"version", "steps", "edges"}
        or shape["version"] != 1
    ):
        raise ValueError("Unsupported workflow scenario")
    if not isinstance(shape["steps"], list) or not 1 <= len(shape["steps"]) <= 80:
        raise ValueError("A workflow needs 1–80 steps")
    if not isinstance(shape["edges"], list) or len(shape["edges"]) > 240:
        raise ValueError("A workflow supports at most 240 connections")
    json_text(document)
    steps, ports = _steps(shape["steps"])
    incoming, outgoing = _connections(shape["edges"], ports)
    order = _execution_order(steps, incoming, outgoing)
    bodies, owners = _loop_bodies(steps, incoming, outgoing, order)
    return Graph(document, order, steps, dict(incoming), ports, bodies, owners)


def path_value(path: str, data: dict) -> Any:
    """Read a JSON path, preserving the distinction between null and a missing value."""
    value = data
    for key in path.split("."):
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif (
            isinstance(value, list)
            and key.isascii()
            and key.isdigit()
            and len(key) < 10
            and int(key) < len(value)
        ):
            value = value[int(key)]
        else:
            return MISSING
    return value


def matches(config: dict, data: dict) -> bool:
    """Evaluate a condition over payload, direct inputs, or ancestor outputs.

    Missing paths are distinct from JSON null. Equality compares normalized JSON,
    so object key order is ignored and booleans retain their JSON type.
    """
    value = path_value(config["path"], data)
    op = config["op"]
    if op in ("exists", "missing"):
        return (value is not MISSING) == (op == "exists")
    if value is MISSING:
        return False
    if op in _ORDER:
        return type(value) in (int, float) and _ORDER[op](value, config["value"])
    same = json.dumps(value, sort_keys=True) == json.dumps(
        config["value"], sort_keys=True
    )
    return same if op == "eq" else not same
