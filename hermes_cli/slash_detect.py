"""Dependency-free slash-command detection shared across every surface.

The interactive CLI (``cli.py``), the api_server request path and any other importer must agree on
what "the user typed a slash command" means. Keeping the predicate in a module that imports nothing
lets the headless api_server share the one implementation without importing ``cli`` — which pulls in
prompt_toolkit and its ``importlib.metadata`` scanning — from a request path.
"""

from __future__ import annotations

__all__ = ["looks_like_slash_command"]


def looks_like_slash_command(text: str) -> bool:
    """``/help`` yes, ``/Users/x/file.md`` no: a command's first word has no further ``/``.

    A scheme-relative URL (``//host/path``) and an absolute file path fail the same test, so they
    stay plain text and reach the agent unchanged.
    """
    if not text or not text.startswith("/"):
        return False
    return "/" not in text.split()[0][1:]
