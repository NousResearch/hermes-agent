"""Per-call approval: the pre-call verdict every tool dispatch shares, what its card shows, and the
decisions an approval tool's ``apply`` runs under.

Modules: ``gate`` (the verdict: plugin directive, ``approvals.scope: all``, grants, decision
records), ``preview`` (the ``write_file`` / ``patch`` card, rendered from the tool's own plan),
``decisions`` (the exact-args, run-once journal for tools that declare ``preview`` + ``apply``).
Only the names below are cross-package surface.
"""

import importlib

from tools.approval_gate.preview import patch_preview, take_planned_sha256, write_file_preview

# ``gate`` and ``decisions`` import ``approval.gate``, which reads the permanent allowlist (config, and
# with it the profile's home directories) at import. The file tool imports this package to register its
# previews, so they load on first use: importing a tool module stays free of profile side effects.
_LAZY = {
    "apply_approved": "tools.approval_gate.decisions",
    "asks_every_call": "tools.approval_gate.gate",
    "pop_record": "tools.approval_gate.gate",
    "resolve_pre_tool_block": "tools.approval_gate.gate",
}


def __getattr__(name: str):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module), name)

__all__ = [
    "apply_approved",
    "asks_every_call",
    "patch_preview",
    "pop_record",
    "resolve_pre_tool_block",
    "take_planned_sha256",
    "write_file_preview",
]
