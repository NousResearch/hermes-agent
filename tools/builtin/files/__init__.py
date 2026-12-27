"""Built-in file tool family: read, write, patch, search, staleness ledger, and guards.

Siblings: ``tool`` (handlers and registry registration), ``state`` (staleness ledger,
baselines, and scoped path locks), ``tracking`` (read UX dedup, loops, and pagination
coverage), ``guards`` (write and patch safety guards), ``operations`` (shell-backed file
operations), ``models`` (result dataclasses and pagination normalizers), ``lint`` (syntax
and LSP diagnostics), ``search`` (ripgrep and shell search), ``native`` (direct local
reads), ``binary`` (binary and opaque document extensions), ``escapes`` (escape-drift
autocorrect), ``fuzzy`` (fuzzy match strategies), ``v4a`` (V4A patch parser and applier),
``extract`` (document extraction), and ``sqlite_snapshot`` (a live database copied with its
write-ahead log).

Exports resolve lazily (PEP 562) so importing a library sibling never triggers tool
registration in ``tool.py`` or backend imports in ``operations.py``.
"""

import importlib

_LAZY_EXPORTS: dict[str, str] = {
    "ShellFileOperations": "tools.builtin.files.operations",
    "patch_tool": "tools.builtin.files.tool",
    "read_file_tool": "tools.builtin.files.tool",
    "search_tool": "tools.builtin.files.tool",
    "write_file_tool": "tools.builtin.files.tool",
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str):
    """Resolve and cache a public facade name on first access."""
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
