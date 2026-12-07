"""Defaults for the ``awareness:`` section: how often noticed changes may wake the agent.

Read at runtime by ``awareness.settings.awareness_settings``; documented in
``website/docs/user-guide/features/watching-accounts.md``. Nothing is watched until the user turns
watching on per account (``tools.connectors.watch``), so these limits only shape what an opted-in
account can cost.
"""

# needs_now items wait this long so a burst of changes is ONE wake.
WINDOW_MINUTES = 10
# Wakes per local day (the profile's timezone); past it, items go to the digest instead.
MAX_WAKES_PER_DAY = 12
# Triage calls (one per batch of up to 50 changes) per Awareness tick and per local day; changes past
# either limit go to the digest unsorted, so a flood of mail can never buy more model calls.
MAX_TRIAGE_CALLS_PER_TICK = 2
MAX_TRIAGE_CALLS_PER_DAY = 48
# Local time of the once-a-day digest (HH:MM).
DIGEST_AT = "08:00"
# needs_now items arriving in these hours wait until the hours end (start > end wraps midnight).
QUIET_START, QUIET_END = "22:00", "07:00"

AWARENESS_DEFAULTS = {
    "window_minutes": WINDOW_MINUTES,
    "max_wakes_per_day": MAX_WAKES_PER_DAY,
    "max_triage_calls_per_tick": MAX_TRIAGE_CALLS_PER_TICK,
    "max_triage_calls_per_day": MAX_TRIAGE_CALLS_PER_DAY,
    "digest_at": DIGEST_AT,
    "quiet_hours": {"start": QUIET_START, "end": QUIET_END},
    # Senders whose needs_now items skip quiet hours: exact email addresses (only on mail that passed
    # DMARC for that domain) or Slack user ids, case-insensitive. Display names never match.
    "important_senders": [],
}
