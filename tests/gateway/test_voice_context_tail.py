"""voice_context over the limit keeps the newest tail: the request is at the end of the transcript."""

from gateway.session_surface import _VOICE_CONTEXT_LIMIT, admit_surface


def test_oversized_voice_context_keeps_newest_tail():
    context = 'User: old words ' * 1000 + 'User: the actual request'
    committed = admit_surface({'surface': 'voice-live', 'voice_context': context})['surface_v1']
    assert len(committed['voice_context']) == _VOICE_CONTEXT_LIMIT
    assert committed['voice_context'].endswith('User: the actual request')
