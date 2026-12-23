"""Defaults for the loops that keep a session working past one reply: todo reminders, /goal, /loop."""

# Todo list reminders (agent/todo_reminders.py). When the model ends a turn with items still
# pending or in progress on its todo_list, and the list was part of this turn's work, Hermes sends
# one follow-up listing them (shown and persisted like the verify-on-stop gate). Skipped when the
# reply asks the user something or background work will wake the agent; one reminder per pause
# unless the agent ran a tool in between.
TODO_DEFAULTS = {
    "reminders": True,
    # Most reminders per user turn. 0 disables them.
    "reminders_max": 3,
    # One line appended to a tool result after 12 state-changing calls (terminal, execute_code,
    # patch, write_file) with no list update: "capped" = at most 2 until the list is written
    # again, "backoff" = runway doubles after each ignored nudge, "off". Needs reminders.
    "mid_run_nudges": "capped",
    # "suggest": on a session's first task (not a question), add a short plan-first note to the
    # API copy of the user message. "off" (default).
    "eager": "off",
}

# Goals — persistent cross-turn /goal loop: after each turn an aux-model judge checks if the
# goal is satisfied, else a continuation prompt re-enters the session until done, budget
# exhausted, or paused. Judge failures fail OPEN; the budget is the backstop.
GOALS_DEFAULTS = {
    # Max continuation turns before auto-pause (/goal resume) — guards against judge false
    # negatives and unbounded spend.
    "max_turns": 250,
}

# Loops — /loop re-runs a prompt or slash command on a cadence in-session. Fixed interval fires
# on the user's clock; self-paced (no interval) starts at the floor and backs off exponentially
# while replies stop changing.
LOOPS_DEFAULTS = {
    "min_interval_seconds": 30,  # smallest fixed interval; tighter cadences raised to it
    "max_ticks": 100,  # auto-pause after this many wakeups unless --times set; 0 = unlimited
    "self_paced_floor_seconds": 60,  # Self-paced cadence bounds (seconds).
    "self_paced_ceiling_seconds": 900,
}
