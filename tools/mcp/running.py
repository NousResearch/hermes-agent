"""Opt-in Desktop preview of the current user's listening MCP processes.

No sockets are opened. Only public, conventional URL hints leave this process.
"""
from __future__ import annotations

import json
import re
import time

import psutil

_MCP = re.compile(r"(?:^|[./_@-])(?:fastmcp|mcp|modelcontextprotocol)(?:$|[./_-])", re.I)
_RUNTIME = re.compile(r"(?:python[\d.]*|node|bun|deno|uvx?|npx)(?:\.exe)?", re.I)


def _descriptor(process):
    name = process.name()
    if not (_MCP.search(name) or _RUNTIME.fullmatch(name)):
        return None
    args = process.cmdline()[1:32]
    if not _MCP.search(name):
        # Only the program / module position, never arbitrary option values.
        program = args[1:] if args[:1] in (["-m"], ["run"], ["-y"], ["--yes"]) else args
        if not program or program[0].startswith("-") or not _MCP.search(program[0].replace("\\", "/")):
            return None
    flags = {}
    for i, arg in enumerate(args):
        key, sep, value = arg.partition("=")
        if key in ("--transport", "--port", "--path", "--sse", "--ssl-keyfile", "--ssl-certfile"):
            flags[key] = value if sep else next(iter(args[i+1:i+2]), "")
    if "--ssl-keyfile" in flags or "--ssl-certfile" in flags:
        return None
    mode = flags.get("--transport", "sse" if "--sse" in flags else "http")
    if mode not in ("http", "sse", "streamable-http", "streamable_http"):
        return None
    path = flags.get("--path", "/sse" if mode == "sse" else "/mcp")
    if path not in ("/", "/mcp", "/sse"):
        return None
    return path, mode == "sse" or path == "/sse", flags.get("--port")


def preview():
    owner = psutil.Process().username()
    deadline = time.monotonic() + 4
    servers = {}
    skipped = 0
    for process in psutil.process_iter():
        if time.monotonic() >= deadline or len(servers) >= 64:
            skipped += 1
            break
        try:
            if not owner or process.username() != owner:
                continue
            descriptor = _descriptor(process)
            if descriptor is None:
                continue
            path, sse, port = descriptor
            listeners = {
                (conn.laddr.ip, conn.laddr.port)
                for conn in process.net_connections(kind="tcp")
                if conn.status == psutil.CONN_LISTEN and conn.laddr
                and conn.laddr.ip in ("127.0.0.1", "::1")
                and (port is None or str(conn.laddr.port) == port)
            }
            if not listeners or not process.is_running():
                continue
            if len({number for _, number in listeners}) != 1:
                skipped += 1
                continue
            ip, number = min(listeners)
            host = "[::1]" if ip == "::1" else ip
            entry = {"url": f"http://{host}:{number}{path}"}
            if sse:
                entry["transport"] = "sse"
            servers[f"mcp-{'v6-' if ip == '::1' else ''}{number}"] = entry
        except (psutil.Error, OSError, ValueError):
            continue
    return {"mcpServers": servers, "skipped": skipped}


if __name__ == "__main__":
    print(json.dumps(preview()))
