"""Bounded immutable input references carried by compacting policy callers."""

from session_rules.hosted_tasks import MAX_TASK_INPUT_EVENTS, validate_task_input

__all__ = ["MAX_TASK_INPUT_EVENTS", "validate_task_input"]