"""Where a plugin keeps files, for the profile that is active when the call runs.

Every function resolves the home on each call, so a value computed in one profile is never reused in
another. Never cache these across a profile switch.
"""

from __future__ import annotations

from pathlib import Path
from sqlite3 import Connection

from hermes_constants import display_hermes_home, get_hermes_home
from plugins.plugin_storage import plugin_data_dir, plugin_db

__all__ = ["data_dir", "db", "display_home", "home"]


def home() -> Path:
    """The active profile's Hermes home (``~/.hermes`` or ``~/.hermes/profiles/<name>``)."""
    return get_hermes_home()


def display_home() -> str:
    """The home as users should see it in messages (``~/.hermes``), never for file access."""
    return display_hermes_home()


def data_dir(plugin: str) -> Path:
    """``<home>/plugin-data/<plugin>/``, created on first use. Not the install directory, which updates replace."""
    return plugin_data_dir(plugin)


def db(plugin: str, filename: str = "data.db") -> Connection:
    """A WAL SQLite connection to ``<data dir>/<filename>``; the caller owns transactions."""
    return plugin_db(plugin, filename)
