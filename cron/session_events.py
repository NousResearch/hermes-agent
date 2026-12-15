"""Live progress for gateway-owned cron sessions. Final delivery stays with the scheduler."""

from gateway.display_config import local_display_config
from gateway.run_turn_progress import _tool_complete_payload, _tool_lifecycle_payload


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
    segment_open = False

    def publish(kind, payload):
        return authority.publish_execution(session_id, generation, kind, payload)

    def delta(text):
        nonlocal segment_open
        if text is None and not segment_open:
            return
        segment_open = text is not None
        if not publish('message.delta', {'text': text}) and text is not None:
            # StreamDeliveryMixin._call_quietly treats any normal return as delivery.
            # An unattended run must retain its pre-delivery retry behavior.
            raise RuntimeError('no attached session viewer')

    def interim(text, *, already_streamed=False):
        nonlocal segment_open
        if text and text.strip():
            segment_open = False
            publish('message.interim', {'text': text, 'already_streamed': bool(already_streamed)})

    def reasoning(text):
        shown = getattr(live, 'show_reasoning', None)
        if shown is None:
            shown = display.get('show_reasoning', True)
        if shown is True and text:
            publish('reasoning.delta', {'text': text})

    def tool_start(call_id, name, args):
        publish('tool.start', _tool_lifecycle_payload(call_id, name, args))

    def tool_complete(call_id, name, args, result):
        verbose = getattr(live, 'tool_progress_mode', None) == 'verbose'
        publish('tool.complete', _tool_complete_payload(call_id, name, args, result, verbose=verbose))

    agent.stream_delta_callback = delta
    agent.interim_assistant_callback = interim
    agent.reasoning_callback = reasoning
    agent.tool_start_callback = tool_start
    agent.tool_complete_callback = tool_complete
    agent.tool_gen_callback = lambda name: publish('tool.generating', {'name': str(name or '')})
