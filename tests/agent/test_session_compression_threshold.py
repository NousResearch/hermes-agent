"""Session compression threshold constructor contract."""
from types import SimpleNamespace

from agent.agent_init import _build_context_engine


class _Engine:
    name = 'fixture'
    threshold_tokens = 900_000
    context_length = 1_000_000

    def __init__(self):
        self.applied = []

    def update_model(self, **kwargs):
        self.model_update = kwargs

    def set_session_compression_threshold(self, tokens):
        self.applied.append(tokens)
        self.threshold_tokens = tokens


def _compression_settings():
    return SimpleNamespace(
        threshold=0.45,
        protect_first=3,
        protect_last=6,
        target_ratio=0.2,
        abort_on_summary_failure=False,
        model_thresholds={},
        threshold_tokens=None,
        proactive_prune_tokens=0,
        proactive_prune_min_chars=0,
        proactive_prune_min_reclaim=0,
        min_tail_users=1,
        tail_mode='lean',
        enabled=True,
        preflight_enabled=True,
        in_place=True,
        checkpoint_required=False,
        micro_compact=False,
        micro_compact_every_n_turns=1,
        micro_compact_defrag_tokens=2_000,
        prepare_ahead=False,
        codex_app_server_auto=False,
        codex_responses_native=False,
        codex_responses_compact_threshold=0.0,
        max_attempts=3,
        idle_compact_after_seconds=0,
    )


def test_agent_build_applies_explicit_session_compression_threshold_after_model_resolution(monkeypatch):
    engine = _Engine()
    monkeypatch.setattr('agent.agent_init._select_context_engine', lambda config: engine)
    monkeypatch.setattr('agent.model_metadata.get_model_context_length', lambda *args, **kwargs: 1_050_000)
    monkeypatch.setattr('agent.native_compaction.resolve_native_compaction_capabilities', lambda **kwargs: {})
    agent = SimpleNamespace(
        model='gpt-5.6-sol', provider='custom', base_url='http://127.0.0.1:9/v1', api_key='test',
        api_mode='chat_completions', session_id='s1', quiet_mode=True, max_tokens=32_768,
    )

    _build_context_engine(
        agent,
        {'context': {'engine': 'fixture'}},
        _compression_settings(),
        [],
        None,
        None,
        262_144,
    )

    assert engine.model_update['context_length'] == 1_050_000
    assert engine.applied == [262_144]
    assert engine.threshold_tokens == 262_144


def test_context_threshold_projection_keeps_selected_and_effective_separate():
    from gateway.session_tui_reads import compression_threshold_projection

    policy = SimpleNamespace(config=lambda *args, **kwargs: {
        'compression': {'session_threshold_tokens': 524_288},
    })
    authority = SimpleNamespace()
    agent = SimpleNamespace(context_compressor=SimpleNamespace(threshold_tokens=300_000))

    assert compression_threshold_projection(authority, policy, agent) == {
        'compression_threshold_tokens': 524_288,
        'effective_compression_threshold_tokens': 300_000,
    }


def test_builtin_compressor_keeps_session_threshold_across_model_updates():
    from agent.context_compressor import ContextCompressor

    compressor = ContextCompressor(
        model='large-a', threshold_percent=0.45, config_context_length=1_050_000,
        threshold_tokens_cap=270_000, quiet_mode=True,
    )
    compressor.set_session_compression_threshold(524_288)
    assert compressor.threshold_tokens == 524_288

    compressor.update_model('large-b', 1_050_000, provider='custom')
    assert compressor.threshold_tokens == 524_288
    compressor.update_model('small', 300_000, provider='custom')
    assert compressor.threshold_tokens < 300_000
    assert compressor.context_length == 300_000


def test_builtin_compressor_keeps_tier_after_lazy_cache_invalidation_and_can_clear_it():
    from agent.context_compressor import ContextCompressor

    compressor = ContextCompressor(
        model='large', threshold_percent=0.45, config_context_length=1_050_000,
        threshold_tokens_cap=270_000, quiet_mode=True,
    )
    compressor.set_session_compression_threshold(524_288)
    compressor._threshold_tokens = None
    assert compressor.threshold_tokens == 524_288

    compressor.set_session_compression_threshold(None)
    assert compressor.session_compression_threshold_tokens is None
    assert compressor.threshold_tokens == 270_000


def test_builtin_compressor_keeps_auxiliary_ceiling_when_the_same_tier_is_reapplied():
    from agent.context_compressor import ContextCompressor

    compressor = ContextCompressor(
        model='large', threshold_percent=0.45, config_context_length=1_050_000,
        threshold_tokens_cap=270_000, quiet_mode=True,
    )
    compressor.set_session_compression_threshold(524_288)
    compressor._aux_context_ceiling = 200_000
    compressor.set_session_compression_threshold(524_288)

    assert compressor.session_compression_threshold_tokens == 524_288
    assert compressor.threshold_tokens == 200_000
    compressor._threshold_tokens = None
    assert compressor.threshold_tokens == 200_000