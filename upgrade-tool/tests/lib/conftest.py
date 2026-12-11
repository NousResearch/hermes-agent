"""Optional host-discovery override for running the same writer tests on any OS."""

import os

import pytest

from hermes_upgrade.lib.writers import WINDOWS, Platform


@pytest.fixture(scope="module", autouse=True)
def _writer_host():
    with pytest.MonkeyPatch.context() as patch:
        if os.environ.get("WRITER_TEST_WINDOWS") == "1":
            patch.setattr(Platform, "current", staticmethod(lambda: WINDOWS))
        yield
