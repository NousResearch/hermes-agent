"""A kill whose literal PID is the Hermes process the command's approval runs in.

No pattern row can say this: the PID is only known at run time. A supervised gateway refuses such a kill outright
(``tools.terminal_tool_guards.gateway_lifecycle_block``); every other local session asks. The kill argv grammar is
``cron.lifecycle_guard``'s, so both layers read a command the same way.
"""

import os

OWN_PROCESS_KILL_DESCRIPTION = "kill the Hermes process running this session (self-termination)"
_MAX_SHELL_PAYLOAD_DEPTH = 4


def kills_own_process(command: str, env_type: str) -> bool:
    """Whether *command* signals this process by PID. Local backend only: in a container or over SSH the same
    number is another process."""
    pid = os.getpid()
    if env_type != "local" or str(pid) not in command:
        return False
    # health: allow PLC0415 -- importing the cron package loads the scheduler; only a command naming our PID needs it
    from cron.lifecycle_guard import _iter_shell_command_payloads, _targets_gateway_pid, lifecycle_scan_root_within_budget

    def signals_us(text: str, depth: int = 0) -> bool:
        if _targets_gateway_pid(text, (pid,), rescan=lambda inner: depth < _MAX_SHELL_PAYLOAD_DEPTH and signals_us(inner, depth + 1)):
            return True
        return depth < _MAX_SHELL_PAYLOAD_DEPTH and any(
            signals_us(payload, depth + 1) for payload in _iter_shell_command_payloads(text))

    return lifecycle_scan_root_within_budget(command) and signals_us(command)
