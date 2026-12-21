"""Discovery shim: tools.registry auto-imports ``tools/*.py``, so this top-level
module registers ``computer_use`` for the ``tools/computer_use/`` package."""

from __future__ import annotations

from tools.computer_use.schema import COMPUTER_USE_SCHEMA, program_schema
from tools.computer_use.tool import check_computer_use_requirements, handle_computer_use
from tools.registry import registry


registry.register(
    name="computer_use",
    toolset="computer_use",
    schema=COMPUTER_USE_SCHEMA,
    dynamic_schema_overrides=program_schema,
    handler=lambda args, **kw: handle_computer_use(args, **kw),
    check_fn=check_computer_use_requirements,
    requires_env=[],
    description=(
        "Desktop control via cua-driver on macOS, Windows and Linux. Programs default to foreground; "
        "individual inputs try background first. Foreground requires permission."
    ),
)
