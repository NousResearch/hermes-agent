"""Settle only the suppression produced in this record's current round."""

from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.mail_drain_memory import Record, State


# Original: the release only settles after a live disposition (v1.0.0:cron/bot_chat_legacy.py:138-162).
def pending(record: Record, state: State) -> bool:
    return False


# Original: the live J15 caller did not run, so there is no event to settle.
def run(record: Record, state: State) -> None:
    return


VARIANTS = (Variant("cron-mail-settle-suppression", "1.0.0", pending, run),)
