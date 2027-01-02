"""The names one plugin package carries, read without running any plugin code.

- ``desktop_id``: the ``id`` a Desktop entry (``plugin.js``) exports, from its source text
"""

from hermes_cli.plugin_naming.desktop_id import DesktopId, Unresolved, read_desktop_id

__all__ = ["DesktopId", "Unresolved", "read_desktop_id"]
