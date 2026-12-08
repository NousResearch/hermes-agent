#!/usr/bin/env python3
# Copyright 2026 MergeSeal
# Licensed under the MIT License (inbound to Hermes Agent optional-skills).
"""Emit an Agent-Certificate-Portable trailer via the mergeseal binary on PATH.

Silent no-op (exit 0, empty stdout) when the binary is missing, MERGESEAL_KEY
is unset, or emit fails. Never calls npx. Never opens a network connection.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from typing import Optional

TRAILER_NAME = "Agent-Certificate-Portable"
HOST = "cli"
DEFAULT_AGENT_ID = "hermes-agent"
FRESH_MS = 24 * 60 * 60 * 1000
EXPIRE_MS = 7 * 24 * 60 * 60 * 1000
TIMEOUT_S = 8


def _token_from_stdout(stdout: str) -> Optional[str]:
    trimmed = stdout.strip()
    if not trimmed:
        return None
    try:
        parsed = json.loads(trimmed)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        for key in ("token", "seal", "certificate", "portable"):
            value = parsed.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    for line in trimmed.splitlines():
        line = line.strip()
        if line.startswith("ac1.") or line.startswith("acp."):
            return line
    return None


def emit_token(cwd: str, agent_id: str) -> Optional[str]:
    if not os.environ.get("MERGESEAL_KEY"):
        return None
    binary = shutil.which("mergeseal")
    if not binary:
        return None
    now = int(__import__("time").time() * 1000)
    try:
        result = subprocess.run(
            [
                binary,
                "portable",
                "hook",
                "emit",
                "--host",
                HOST,
                "--agent-id",
                agent_id,
                "--issued-at",
                str(now),
                "--fresh-until",
                str(now + FRESH_MS),
                "--expires-at",
                str(now + EXPIRE_MS),
                "--json",
            ],
            cwd=cwd,
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            timeout=TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return _token_from_stdout(result.stdout or "")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Emit a MergeSeal portable commit trailer.")
    parser.add_argument("command", choices=("print-trailer",), help="print-trailer writes the trailer line to stdout")
    parser.add_argument("--agent-id", default=DEFAULT_AGENT_ID)
    parser.add_argument("--cwd", default=os.getcwd())
    args = parser.parse_args(argv)
    token = emit_token(args.cwd, args.agent_id)
    if token:
        sys.stdout.write(f"{TRAILER_NAME}: {token}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
