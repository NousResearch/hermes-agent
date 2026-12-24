"""GitHub Actions step I/O: ``$GITHUB_OUTPUT``, ``$GITHUB_STEP_SUMMARY`` and annotations."""
from __future__ import annotations

from collections.abc import Mapping


def _escape_data(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _escape_property(text: str) -> str:
    return _escape_data(text).replace(":", "%3A").replace(",", "%2C")


def annotate(level: str, title: str, message: str) -> None:
    """One ``::<level> title=<title>::<message>`` workflow command on stdout, escaped so no text can
    end the command or start another."""
    print(f"::{level} title={_escape_property(title)}::{_escape_data(message)}", flush=True)


def write_outputs(env: Mapping[str, str], values: Mapping[str, str]) -> None:
    """Append ``key=value`` lines to ``$GITHUB_OUTPUT``. A key or value that could start another
    output line (a newline, or ``=`` in the key) is refused before anything is written."""
    path = env.get("GITHUB_OUTPUT")
    if not path:
        raise RuntimeError("GITHUB_OUTPUT is not set")
    for key, value in values.items():
        if not key or any(char in key for char in "=\r\n") or any(char in value for char in "\r\n"):
            raise ValueError(f"refusing output {key!r}: it could inject another output")
    with open(path, "a", encoding="utf-8") as handle:
        handle.writelines(f"{key}={value}\n" for key, value in values.items())


def append_summary(env: Mapping[str, str], text: str) -> None:
    """Append ``text`` to ``$GITHUB_STEP_SUMMARY`` when the step has one."""
    path = env.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text if text.endswith("\n") else f"{text}\n")
