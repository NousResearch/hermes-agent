"""Watching connected accounts: one cron job polls them in code and runs the agent only when an item matters.

``consent`` (which accounts, and the job), ``feeds`` (reading each app), ``store`` (items and cursors),
``sort`` (the one batched model call), ``check`` (the job's pre-check tying them together), ``status``.
"""
