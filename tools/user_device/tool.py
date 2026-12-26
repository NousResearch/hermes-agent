"""Registers ``protected_file``. It belongs to no toolset: ``tools.user_device.schema`` offers it only to an agent
built for a session with the user's computer and its file tools (``apply_device_parameter``)."""
from tools.registry import registry
from tools.user_device.protected import PROTECTED_FILE_SCHEMA, protected_file_tool

registry.register(
    name="protected_file",
    toolset="user_device",
    schema=PROTECTED_FILE_SCHEMA,
    handler=lambda args, **kw: protected_file_tool(args, task_id=kw.get("task_id")),
    emoji="🔒",
    self_checked_args=("action", "path", "handle"),
)
