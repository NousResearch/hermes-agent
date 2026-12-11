"""Opt-in release gate for the standalone migration tool."""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption('--complete', action='store_true', help='require all catalogue passes and slots')
