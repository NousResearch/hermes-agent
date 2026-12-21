"""Defaults for the ``awareness:`` section: how often noticed changes may wake the agent.

Read at runtime by ``awareness.settings.awareness_settings``; documented in
``website/docs/user-guide/features/watching-accounts.md``. Nothing is watched until the user turns
watching on per account (``tools.connectors.watch``), so these limits only shape what an opted-in
account can cost. Nothing needs setting: the daily wake cap is fixed here, and quiet hours and the
digest time are learned (``awareness.rhythm``); ``AWARENESS_DEFAULTS`` lists only the keys config.yaml
seeds.
"""

# needs_now items wait this long (from when they were queued) so a burst of changes is ONE wake; triage
# waits for it too (or for a full batch), so a trickle of mail is one triage call per window.
WINDOW_MINUTES = 10
# Wakes per local day (the profile's timezone); past it, items go to the digest instead. Fixed: shown
# read-only ("up to 12 times a day"), never seeded into config.yaml.
MAX_WAKES_PER_DAY = 12
# Triage calls (one per batch of up to 50 changes) per Awareness tick and per local day; changes past
# either limit go to the digest unsorted, so a flood of mail can never buy more model calls.
MAX_TRIAGE_CALLS_PER_TICK = 2
MAX_TRIAGE_CALLS_PER_DAY = 48
# Local time of the once-a-day digest (HH:MM) until Hermes has seen when the user's day starts
# (awareness.rhythm learns it); not seeded into config.yaml.
DIGEST_AT = "08:00"
# needs_now items arriving in quiet hours wait until the hours end (start > end wraps midnight). Not
# in AWARENESS_DEFAULTS: unset, they are learned from when the user is active (awareness.rhythm), and
# this window is only the fallback; an explicit ``awareness.quiet_hours: {start, end}`` wins.
QUIET_START, QUIET_END = "22:00", "07:00"

AWARENESS_DEFAULTS = {
    "window_minutes": WINDOW_MINUTES,
    "max_triage_calls_per_tick": MAX_TRIAGE_CALLS_PER_TICK,
    "max_triage_calls_per_day": MAX_TRIAGE_CALLS_PER_DAY,
    # ``important_senders`` (a list of exact addresses / Slack user ids) is read but not defaulted: the
    # people who may break quiet hours are derived (awareness.people); the list is an override.
}
