"""The one switch for routine offers (``cron/routine_offer.py``)."""


def routine_offer_enabled() -> bool:
    """Whether this install offers to repeat a finished task on a schedule."""
    return True
