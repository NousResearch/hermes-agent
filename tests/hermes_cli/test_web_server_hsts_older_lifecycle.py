"""The dashboard module still imports beside a lifecycle module from before ``dashboard.hsts``.

A gateway updated in place keeps the ``web_server_lifecycle`` it loaded at boot and imports the new
``web_server`` when the dashboard is first opened. A name the old module lacks must not be needed at
import: the mount would fail for everyone, whether or not the setting is on.
"""

from __future__ import annotations

import sys


def test_the_dashboard_imports_beside_a_lifecycle_module_without_the_new_name(monkeypatch):
    from hermes_cli import web_server_lifecycle

    assert "hermes_cli.web_server" not in sys.modules, "this file must import the dashboard itself"
    monkeypatch.delattr(web_server_lifecycle, "hsts_app")

    from hermes_cli import web_server

    assert web_server.app is not None
