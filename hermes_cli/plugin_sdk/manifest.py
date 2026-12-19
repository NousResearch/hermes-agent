"""Author-owned SDK manifest export and read-only comparison.

Note: ``hermes plugins manifest`` imports and executes plugin code locally in the
caller's environment (inheriting environment variables, filesystem, and network
access). It is intended for trusted local authoring only and is not sandboxed.
"""

import codecs
import io
import sys
from pathlib import Path
from typing import Any

from hermes_yaml import YAMLError, roundtrip_yaml, safe_load
from utils.files import atomic_write_bytes


def capability_lists(recorded: dict[str, Any]) -> dict[str, list[str]]:
    """Require the selected SDK entry point and compare its declarations to actual bindings."""
    declared = recorded.get("sdk")
    if not isinstance(declared, dict):
        raise ValueError(
            "Export a module-level hermes_sdk.Plugin as 'plugin' instead of register(ctx)"
        )
    result = {}
    for kind in ("tools", "hooks", "middleware"):
        field = "provides_" + kind
        bound = set(recorded[kind])
        if sorted(bound) != declared.get(field):
            raise ValueError(f"{field} differs from the registered declarations")
        if kind == "tools":
            bound.update(recorded["memory_tools"])
        result[field] = sorted(bound)
    return result


def drift(manifest: dict[str, Any], expected: dict[str, list[str]]) -> list[str]:
    """Omitted empty lists are equivalent to explicit empty lists."""
    return [
        key
        for key, names in expected.items()
        if manifest.get(key, []) != names
        or (key == "provides_hooks" and key not in manifest and manifest.get("hooks"))
    ]


def _manifest(directory: Path) -> Path:
    paths = [directory / name for name in ("plugin.yaml", "plugin.yml")]
    files = [path for path in paths if path.is_file()]
    if len(files) != 1 or files[0].is_symlink():
        raise ValueError("Expected one regular plugin.yaml or plugin.yml")
    entry = directory / "__init__.py"
    if not entry.is_file() or entry.is_symlink():
        raise ValueError("Expected a regular __init__.py in the plugin directory")
    return files[0]


def _render(original: bytes, expected: dict[str, list[str]]) -> bytes:
    editor = roundtrip_yaml()
    text = original.decode("utf-8-sig")
    data = editor.load(text)
    for field, values in expected.items():
        if field in data or values or (field == "provides_hooks" and "hooks" in data):
            data[field] = values
    stream = io.StringIO()
    editor.dump(data, stream)
    rendered = stream.getvalue()
    before = safe_load(text)
    after = safe_load(rendered)
    if drift(after, expected) or any(
        after.get(k) != v for k, v in before.items() if k not in expected
    ):
        raise ValueError("Manifest update would change author metadata")
    if "\r\n" in text:
        rendered = rendered.replace("\n", "\r\n")
    return rendered.encode(
        "utf-8-sig" if original.startswith(codecs.BOM_UTF8) else "utf-8"
    )


def manifest_command(directory: Path, *, check: bool) -> None:
    """Inspect trusted author code once. Never change a manifest after a failed probe."""
    from hermes_cli.plugin_validate import _run_capability_probe

    try:
        directory = directory.resolve(strict=True)
        path = _manifest(directory)
        original = path.read_bytes()
        manifest = safe_load(original.decode("utf-8-sig"))
        if not isinstance(manifest, dict):
            raise ValueError("Expected a YAML mapping")
        recorded, error = _run_capability_probe(directory, manifest)
        if recorded is None:
            raise ValueError(error)
        expected = capability_lists(recorded)
        changed = drift(manifest, expected)
        if path.is_symlink() or path.read_bytes() != original:
            raise ValueError("Manifest changed during inspection; retry")
        if not changed:
            print(f"{path.name} matches the SDK declarations")
            return
        if check:
            raise ValueError(
                f"Stale {', '.join(changed)}. Run `hermes plugins manifest {directory}`."
            )
        atomic_write_bytes(path, _render(original, expected), preserve_owner=True)
        print(f"Updated {path.name}: {', '.join(changed)}")
    except (OSError, ValueError, YAMLError) as exc:
        print(f"Plugin manifest: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
