"""Watchdog plumbing for auxiliary (side-task) LLM calls, extracted from ``auxiliary_client``.

- ``interrupt``: interrupt protection for atomic aux calls and the explicit host hard-cancel signal.
- ``progress``: forward-progress hooks, the host stream deadline and the shared no-progress window default.
- ``codex``: the Codex Responses stream guard: progress-aware deadlines and FD-safe timeout cleanup.
"""
