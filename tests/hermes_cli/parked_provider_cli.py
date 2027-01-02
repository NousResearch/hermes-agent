"""Run the parked-provider notice's CLI command without building a dependency environment."""

import runpy
from unittest.mock import patch

from hermes_cli.runtime_state import finish_publication
from pm.paths import repo_root
from pm.plugin_inputs import Selection
from pm.publication import PluginSelection


def _publish_selection(*, explicit, plugins):
    # The fixture plugin has no dependencies. Keep PM's home checks, config CAS and publication;
    # its toolchain download and dependency build are not part of following a dashboard notice.
    assert explicit and isinstance(plugins, Selection)
    change = PluginSelection(dict(plugins.data))
    assert not change.members
    change.publish(repo_root())
    finish_publication(repo_root())


if __name__ == "__main__":
    with patch("pm.client.sync_venv", _publish_selection):
        runpy.run_module("hermes_cli.main", run_name="__main__", alter_sys=True)
