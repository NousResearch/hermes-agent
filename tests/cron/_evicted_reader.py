"""Test seam: make the lifecycle guard's reader child treat every FileProvider path as dataless.

A test cannot create a real dataless (evicted) FileProvider item: the SF_DATALESS flag is set by
the kernel, not by chflags. Tests that need the "online-only" branch run the real reader with
``is_evicted`` forced to True through the guard's ``_reader_argv`` seam.
"""

from __future__ import annotations

import sys

from cron import lifecycle_guard, script_reader

_EVICTED_READER = (
    "import importlib.util, sys\n"
    "spec = importlib.util.spec_from_file_location('script_reader', sys.argv[1])\n"
    "reader = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(reader)\n"
    "reader.is_evicted = lambda _path: True\n"
    "sys.stdout.buffer.write(reader.read_script(sys.argv[2], int(sys.argv[3])) + reader.END)\n"
)


def force_evicted_reader(monkeypatch) -> None:
    """Every reader process reports FileProvider paths as not downloaded."""
    monkeypatch.setattr(
        lifecycle_guard,
        "_reader_argv",
        lambda path, limit: [sys.executable, "-I", "-c", _EVICTED_READER, script_reader.__file__, str(path), str(limit)],
    )
