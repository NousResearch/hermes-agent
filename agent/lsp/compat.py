"""Which projects a native checker can serve without changing what the project means.

ty and tsrs are the default Python and TypeScript checkers, but each one declines a project that
depends on the behaviour of the checker it replaces, so that project keeps getting pyright or
typescript-language-server, exactly as before:

- tsrs implements TypeScript 7, which removed every option TypeScript 6 deprecated.  A project still
  using one (``baseUrl`` imports, ``moduleResolution: node``, ``target: es5``...) would get false
  "cannot find module" errors and miss real ones.  ``baseUrl`` alone is in a large share of
  real-world tsconfigs.
- ty does not read pyright's configuration, so a project with ``pyrightconfig.json`` or
  ``[tool.pyright]`` (its suppressions, its strictness) stays on pyright unless it also configures ty.

An unreadable configuration counts as "needs the old checker": the fallback costs speed, never
correctness.
"""
from __future__ import annotations

import json
import os
import tomllib
from typing import Any, Optional

# compilerOptions TypeScript 7 rejects; None = any value (typescriptlang.org TypeScript 6.0 release notes:
# "TypeScript 7.0 will not support any of these deprecated options").
_TS7_REMOVED: dict[str, Optional[frozenset]] = {
    "baseUrl": None, "outFile": None, "downlevelIteration": None, "ignoreDeprecations": None,
    "target": frozenset({"es3", "es5"}),
    "moduleResolution": frozenset({"node", "node10", "classic"}),
    "module": frozenset({"amd", "umd", "system", "none"}),
    "esModuleInterop": frozenset({False}), "allowSyntheticDefaultImports": frozenset({False}),
    "alwaysStrict": frozenset({False}),
}
_MAX_CONFIGS = 16


def _strip_jsonc(text: str) -> str:
    """JSON from tsconfig's JSONC: drop comments and trailing commas outside strings."""
    out: list[str] = []
    i, n, in_str = 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 1
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            out.append(c)
        elif text.startswith("//", i):
            i = text.find("\n", i)
            i = n if i < 0 else i
            continue
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        elif c in "}]":
            while out and out[-1].isspace():
                out.pop()
            if out and out[-1] == ",":
                out.pop()
            out.append(c)
        else:
            out.append(c)
        i += 1
    return "".join(out)


def _read_tsconfig(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8-sig") as f:
        data = json.loads(_strip_jsonc(f.read()))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: not an object")
    return data


def _extends_paths(config_path: str, root: str, data: dict[str, Any]) -> list[str]:
    """Files named by ``extends`` (string or list) and by ``references``: relative paths and packages
    under the project's node_modules."""
    here = os.path.dirname(config_path)
    specs = data.get("extends") or []
    if isinstance(specs, str):
        specs = [specs]
    if not (isinstance(specs, list) and all(isinstance(s, str) for s in specs)):
        raise ValueError(f"{config_path}: extends is not a path or a list of paths")
    references = data.get("references") or []
    if not isinstance(references, list):
        raise ValueError(f"{config_path}: references is not a list")
    found = []
    for spec in specs:
        if spec.startswith((".", "/")):
            path = os.path.normpath(os.path.join(here, spec))
        else:
            path = os.path.join(root, "node_modules", spec)
        if os.path.isdir(path):
            path = os.path.join(path, "tsconfig.json")
        elif not path.endswith(".json") and not os.path.exists(path):
            path += ".json"
        found.append(path)
    for ref in references:
        ref_path = ref.get("path") if isinstance(ref, dict) else None
        if isinstance(ref_path, str):
            path = os.path.normpath(os.path.join(here, ref_path))
            found.append(os.path.join(path, "tsconfig.json") if os.path.isdir(path) else path)
    return found


def _uses_removed_option(options: Any) -> bool:
    if not isinstance(options, dict):
        return False
    for key, bad in _TS7_REMOVED.items():
        if key not in options:
            continue
        value = options[key]
        if bad is None or (isinstance(value, (str, bool)) and (value.lower() if isinstance(value, str) else value) in bad):
            return True
    return False


def tsconfig_needs_typescript6(root: str) -> bool:
    """True iff the project's tsconfig/jsconfig (with everything it extends or references) sets an
    option TypeScript 7 removed, or cannot be read."""
    pending = [os.path.join(root, name) for name in ("tsconfig.json", "jsconfig.json")
               if os.path.isfile(os.path.join(root, name))]
    seen: set[str] = set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        if len(seen) >= _MAX_CONFIGS:
            return True
        seen.add(path)
        try:  # UnicodeDecodeError and JSONDecodeError are ValueErrors
            data = _read_tsconfig(path)
            if _uses_removed_option(data.get("compilerOptions")):
                return True
            pending.extend(_extends_paths(path, root, data))
        except (OSError, ValueError):
            return True
    return False


def project_configures_pyright(root: str) -> bool:
    """True iff the project configures pyright (``pyrightconfig.json``, ``[tool.pyright]`` or
    ``[tool.basedpyright]``) and not ty (``ty.toml``, ``[tool.ty]``)."""
    if os.path.isfile(os.path.join(root, "ty.toml")):
        return False
    tool: dict[str, Any] = {}
    pyproject = os.path.join(root, "pyproject.toml")
    if os.path.isfile(pyproject):
        try:
            with open(pyproject, "rb") as f:
                parsed = tomllib.load(f).get("tool")
        except (OSError, ValueError):  # TOMLDecodeError and UnicodeDecodeError are ValueErrors
            return True
        tool = parsed if isinstance(parsed, dict) else {}
    if "ty" in tool:
        return False
    return (os.path.isfile(os.path.join(root, "pyrightconfig.json"))
            or "pyright" in tool or "basedpyright" in tool)


__all__ = ["project_configures_pyright", "tsconfig_needs_typescript6"]
