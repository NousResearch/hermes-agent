"""Live progress for gateway-owned cron sessions. Final delivery stays with the scheduler.

The scheduled agent never runs through ``TurnRunner``, so it publishes here what that runner publishes for
every other gateway-owned turn: through ``publish_execution``, to the viewers admitted to the session.
The callbacks go on the agent when the first viewer joins, so a run nobody opened is the run it always was.
"""

import weakref

from gateway.display_config import local_display_config
from gateway.run_turn_progress import _tool_complete_payload, _tool_lifecycle_payload


class _Onlooker(Exception):
    """The delta was shown, not delivered (``StreamDeliveryMixin._call_quietly`` reads a raise as that)."""


def wire_cron_session_events(agent, execution, config):
    """Publish through the owning claim even when a viewer attaches partway through a run."""
    authority, session_id, _, _ = execution
    generation = getattr(authority, 'executing', {}).get(session_id)
    if generation is None:
        return
    live = authority.sessions.get(session_id)
    if live is None:
        return
    display = local_display_config(config.get('display'))
    shown: list[str] = []  # the open segment's text

    def publish(kind, payload):
        authority.publish_execution(session_id, generation, kind, payload)

    def delta(text):
        if text is None:
            if shown:
                shown.clear()
                publish('message.delta', {'text': None})
            return
        shown.append(text)
        publish('message.delta', {'text': text})
        # A viewer is an onlooker: the job's answer goes to its delivery target. Counting this text as
        # delivered would make a dropped stream end on the part a viewer saw instead of asking again.
        raise _Onlooker

    def interim(text, *, already_streamed=False):
        if text and text.strip():
            streamed = ''.join(shown).split() == text.split()
            shown.clear()
            publish('message.interim', {'text': text, 'already_streamed': already_streamed or streamed})

    def reasoning(text):
        flag = getattr(live, 'show_reasoning', None)
        if (display.get('show_reasoning', True) if flag is None else flag) is True and text:
            publish('reasoning.delta', {'text': text})

    def tool_start(call_id, name, args):
        publish('tool.start', _tool_lifecycle_payload(call_id, name, args))

    def tool_complete(call_id, name, args, result):
        verbose = getattr(live, 'tool_progress_mode', None) == 'verbose'
        publish('tool.complete', _tool_complete_payload(call_id, name, args, result, verbose=verbose))

    def tool_generating(name):
        publish('tool.generating', {'name': str(name or '')})

    def tool_generating_detail(name, detail):
        publish('tool.generating', {'name': name, 'detail': detail})

    delta.onlooker = True  # ty: ignore[missing-attribute]  # read by ``_has_stream_consumers``
    running = weakref.ref(agent)  # the session outlives the run

    def join():
        """They stay for the rest of the run: a viewer whose connection drops finds what it missed in the replay ring."""
        agent = running()
        if agent is None or agent.stream_delta_callback is delta:
            return
        agent.interim_assistant_callback = interim
        agent.reasoning_callback = reasoning
        agent.tool_start_callback = tool_start
        agent.tool_complete_callback = tool_complete
        agent.tool_gen_callback = tool_generating
        agent.tool_gen_detail_callback = tool_generating_detail
        agent.stream_delta_callback = delta

    live.on_viewer = join
    if live.subscribers:  # after the line above, so a viewer joining right now is not missed
        join()
