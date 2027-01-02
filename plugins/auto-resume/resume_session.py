"""Cron script of the auto-resume plugin: continue the session saved by ``/autoresume on``.

The plugin copies this file to ``<hermes home>/scripts/``, the only folder cron runs scripts from.
"""

import subprocess
import sys
import time

from hermes_cli.chat_launch import hermes_command
from hermes_constants import get_hermes_home
from utils import read_json_or_empty

PROMPT = "Usage limit has reset. Continue seamlessly from where you left off."


def main() -> int:
    state = read_json_or_empty(get_hermes_home() / "auto-resume-state.json")
    resume_at = state.get("resume_at")
    if not state.get("enabled") or not resume_at or resume_at > time.time():
        return 0  # turned off, moved, continued by hand, or replaced by a later resume
    # health: allow HX006 -- cron's own script timeout bounds this run
    return subprocess.run(
        hermes_command(["chat", "--resume", state["session_id"], "--quiet", "--query", PROMPT]), check=False,
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
