"""Fixture meeting/calendar plugin: ``/call-state <state> <call_id> [ical_uid] [join_url]``.

Reports through the documented adapter (``speech.meetings.call_state.publish_call_state``); it
records nothing and contacts nothing.
"""

from speech.meetings.call_state import publish_call_state


def register(ctx):
    def _handler(raw_args: str) -> str:
        parts = raw_args.split()
        state, call_id = parts[0], parts[1]
        ical_uid = parts[2] if len(parts) > 2 and parts[2] != "-" else None
        join_url = parts[3] if len(parts) > 3 else None
        payload = publish_call_state("meeting-call-state", call_id=call_id, state=state, title="Standup",
                                     ical_uid=ical_uid, join_url=join_url)
        return f"reported {payload['state']} for {payload['call_id']} ({payload['profile']})"

    ctx.register_command("call-state", _handler, description="Report a fixture call state")
