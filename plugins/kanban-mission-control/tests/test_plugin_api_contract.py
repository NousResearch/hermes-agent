"""Contract between the desktop pane and this backend.

The 2026-12-14 audit found the pane calling ``/boards/aggregate``, ``/bots``,
``/hist`` and ``/ro-inbox`` while the mounted backend exposed only ``/boards``,
``/board`` and ``/tasks/{id}`` — four 404s, invisible until someone opened the
pane on a profile whose copy was stale. These tests pin both halves together:

- every ``api('/…')`` call in the pane's ``plugin.js`` resolves to a GET route
  of this router, and the call set is exactly the expected one;
- the installed copy of ``plugin.js`` (when this host has one) is byte-identical
  to the copy versioned in ``desktop/plugin.js`` — no drift between repo and
  install.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import plugin_api

PLUGIN_DIR = Path(__file__).resolve().parents[1]
REPO_JS = PLUGIN_DIR / "desktop" / "plugin.js"

# Routes the pane is known to call (path, after normalisation of the id segment).
EXPECTED_CALLS = {
    "/boards",
    "/board",
    "/boards/aggregate",
    "/tasks/{x}",
    "/bots",
    "/hist",
    "/ro-inbox",
}


def _skip_literal(src: str, i: int) -> int:
    """Index just past the string/template literal starting at ``i``."""
    quote = src[i]
    i += 1
    while i < len(src):
        ch = src[i]
        if ch == "\\":
            i += 2
            continue
        if ch == quote:
            return i + 1
        i += 1
    return i


def _api_call_arguments(src: str) -> list[str]:
    """The raw argument text of every ``api(...)`` call in ``src``."""
    out: list[str] = []
    for m in re.finditer(r"(?<![A-Za-z0-9_$])api\(", src):
        start = m.end()
        i, depth = start, 1
        while i < len(src) and depth:
            ch = src[i]
            if ch in "'\"`":
                i = _skip_literal(src, i)
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        out.append(src[start:i])
    return out


def _normalise(literal: str) -> str:
    # `${query}` is the optional '?board=<slug>' suffix built by fetchTaskDetail.
    path = literal.replace("${query}", "").split("?", 1)[0]
    return re.sub(r"\$\{[^}]*\}", "{x}", path)


def _called_paths(src: str) -> set[str]:
    consts = dict(re.findall(r"const\s+([A-Z][A-Z0-9_]*)\s*=\s*'(/[^']*)'", src))
    paths: set[str] = set()
    for arg in _api_call_arguments(src):
        literals = [m.group(1) for m in re.finditer(r"'([^']*)'", arg)]
        literals += [m.group(1) for m in re.finditer(r"`([^`]*)`", arg)]
        for literal in literals:
            if literal.startswith("/"):
                paths.add(_normalise(literal))
        for ident, value in consts.items():
            if re.search(rf"(?<![A-Za-z0-9_$]){ident}(?![A-Za-z0-9_$])", arg):
                paths.add(_normalise(value))
    return paths


def _route_regex(path: str) -> re.Pattern:
    return re.compile("^" + re.sub(r"\\\{[^}]+\\\}", "[^/]+", re.escape(path)) + "$")


def test_every_api_call_of_the_pane_is_a_get_route_here():
    assert REPO_JS.exists(), f"versioned desktop half missing: {REPO_JS}"
    called = _called_paths(REPO_JS.read_text(encoding="utf-8"))
    assert called == EXPECTED_CALLS, called ^ EXPECTED_CALLS

    routes = [
        (getattr(r, "path", ""), set(getattr(r, "methods", set()) or set()))
        for r in plugin_api.router.routes
    ]
    for path in sorted(called):
        matches = [methods for route, methods in routes if _route_regex(route).match(path)]
        assert matches, f"plugin.js calls {path!r} but the backend exposes no such route"
        assert any("GET" in methods for methods in matches), f"{path!r} is not a GET route: {matches}"


def test_pane_never_calls_a_write_route():
    source = REPO_JS.read_text(encoding="utf-8")
    # ctx.rest(path, opts): a write would need an explicit method in the options.
    for call in _api_call_arguments(source):
        assert not re.search(r"\bmethod\s*:", call), f"explicit HTTP method in api({call!r})"
    called = _called_paths(source)
    for route in plugin_api.router.routes:
        methods = set(getattr(route, "methods", set()) or set())
        if methods & {"POST", "PUT", "PATCH", "DELETE"}:
            path = getattr(route, "path", "")
            assert not any(_route_regex(path).match(p) for p in called), (
                f"the pane calls the write route {path}")


def test_installed_desktop_half_matches_the_versioned_one():
    assert REPO_JS.exists()
    from hermes_constants import get_default_hermes_root

    home = Path(get_default_hermes_root())
    if not home.exists():
        pytest.skip("no Hermes home installed on this host")
    candidates = [
        home / "desktop-plugins" / "kanban-mission-control" / "plugin.js",
        home / "profiles" / "orchestrator-kanban" / "desktop-plugins" / "kanban-mission-control" / "plugin.js",
    ]
    present = [p for p in candidates if p.exists()]
    assert present, f"Hermes home {home} exists but the desktop half is not installed"
    expected = REPO_JS.read_bytes()
    for installed in present:
        assert installed.read_bytes() == expected, (
            f"{installed} differs from the versioned desktop/plugin.js — reinstall it")
