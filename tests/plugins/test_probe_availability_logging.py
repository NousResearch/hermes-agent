"""Regression for #4058: probe_availability logs load/availability exceptions, not plain False."""

import logging

from plugins.plugin_loader import probe_availability

LOG = "plugins.plugin_loader"


def test_load_exception_warns_and_returns_false(caplog):
    def load():
        raise RuntimeError("entry point load failed")

    with caplog.at_level(logging.WARNING, logger=LOG):
        assert probe_availability(load) is False

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("entry point load failed" in msg for msg in warnings)


def test_is_available_false_without_exception_is_silent(caplog):
    class Provider:
        def is_available(self):
            return False

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=LOG):
        assert probe_availability(lambda: Provider()) is False

    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []
