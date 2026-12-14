"""Internal, experimental metadata-only discovery of private SDK wheel installations.

Never extend sys.path or publish a candidate to the legacy entry-point group.
Each site is an installed pure-Python wheel tree, not the host site-packages.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from importlib import import_module, metadata
import json
from pathlib import Path
import re
import sys
from types import ModuleType
from typing import Any
from uuid import uuid4

from hermes_cli import plugins_manifest
from hermes_sdk._runner import digest

GROUP = "hermes_agent.sdk_plugins"


class Refused(ValueError):
    """The exact wheel, target or supported host version could not be established."""


@dataclass(frozen=True, slots=True)
class Identity:
    key: str
    distribution: str
    version: str
    target: str
    root: Path
    digest: str
    requires_hermes: str


def _floor(dist: metadata.Distribution, ep: metadata.EntryPoint) -> str:
    raw = dist.read_text("hermes_sdk.json")  # windows-footgun: ok (importlib.metadata.Distribution reads UTF-8)
    if raw is None:
        floor = dist.metadata.get("Requires-Hermes")
    else:
        try:
            doc = json.loads(raw)
        except ValueError as exc:
            raise Refused("invalid hermes_sdk.json") from exc
        if (
            not isinstance(doc, dict)
            or doc.get("key") != ep.name
            or doc.get("target") != ep.value
            or doc.get("kind", "standalone") != "standalone"
        ):
            raise Refused("entry point metadata mismatch")
        floor = doc.get("requires_hermes")
    if not isinstance(floor, str) or not re.fullmatch(r">=\s*\d+\.\d+(?:\.\d+)?", floor):
        raise Refused("invalid requires_hermes floor")
    return floor


def discover(sites: Iterable[Path]) -> tuple[Identity, ...]:
    """Read installed metadata, not ep.load() or find_spec() on a dotted module."""
    found = []
    for site in sites:
        root = Path(site).resolve(strict=True)
        fingerprint = None
        for dist in metadata.distributions(path=[str(root)]):
            for ep in dist.entry_points.select(group=GROUP):
                if not dist.name or not dist.version or not ep.name:
                    raise Refused("incomplete distribution metadata")
                if not re.fullmatch(r"\w+(?:\.\w+)*(?::\w+(?:\.\w+)*)?", ep.value):
                    raise Refused("invalid entry point target")
                fingerprint = fingerprint or digest(root)
                found.append(
                    Identity(
                        ep.name,
                        dist.name,
                        dist.version,
                        ep.value,
                        root,
                        fingerprint,
                        _floor(dist, ep),
                    )
                )
    return tuple(found)


def resolve(sites: Iterable[Path], key: str) -> Identity:
    """Refuse duplicates rather than using distribution iteration order as priority."""
    choices = [item for item in discover(sites) if item.key == key]
    if len(choices) != 1:
        raise Refused("ambiguous SDK entry point" if choices else "missing SDK entry point")
    chosen = choices[0]
    current = plugins_manifest.running_hermes_version()
    # Unlike legacy manifests a pinned wheel needs positive proof of compatibility.
    if plugins_manifest._version_tuple(current) is None or not plugins_manifest.version_satisfies(
        chosen.requires_hermes, current
    ):
        raise Refused(f"requires hermes {chosen.requires_hermes}, running {current}")
    return chosen


def activate(pin: Identity, ctx: Any) -> Any:
    """Recheck the pin, then load the selected module under its own package root.

    A bare module exposes register; module:attr selects that exact callable. The
    private namespace allows relative imports without exposing this site to
    metadata.entry_points() or reusing an already imported namesake.
    """
    if digest(pin.root) != pin.digest:
        raise Refused("stale site digest")
    if resolve([pin.root], pin.key) != pin:
        raise Refused("entry point identity mismatch")
    module, _, attr = pin.target.partition(":")
    namespace = f"_hermes_sdk_wheel_{uuid4().hex}"
    package = ModuleType(namespace)
    package.__path__ = [str(pin.root)]
    sys.modules[namespace] = package

    def release() -> None:
        for name in tuple(sys.modules):
            if name == namespace or name.startswith(namespace + "."):
                sys.modules.pop(name, None)

    on_unload = getattr(ctx, "on_unload", None)
    retained = False
    try:
        target: Any = import_module(f"{namespace}.{module}")
        for component in (attr or "register").split("."):
            target = getattr(target, component)
        if not callable(target):
            raise Refused("entry point is not callable")
        if on_unload is not None:
            on_unload(release)
        result = target(ctx)
        retained = on_unload is not None
        return result
    finally:
        if not retained:
            release()
