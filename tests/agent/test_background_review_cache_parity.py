"""Tests that the background review fork inherits the parent's cached system prompt.

Regression coverage for issue #25322 (and PR #17276's first root cause): the
background review's outbound HTTP request must carry the same system bytes as
the parent's so Anthropic/OpenRouter's exact-prefix cache key matches.

Without this, every review rebuilds the system prompt from scratch — fresh
``_hermes_now()`` timestamp, fresh ``session_id``, and a different skills
prompt under the (former) narrow toolset — and the prefix-cache miss costs
roughly the full uncached system-prompt cost per nudge (~26% end-to-end on
Sonnet 4.5 per the contributor's measurement).
"""

from unittest.mock import patch

from agent.child_identity import bind_child_identity


def _make_agent_stub(agent_cls):
    """Create a minimal AIAgent-like object with just enough state for _spawn_background_review."""
    agent = object.__new__(agent_cls)
    agent.model = "test-model"
    agent.platform = "test"
    agent.provider = "openai"
    agent.session_id = "sess-123"
    agent.quiet_mode = True
    agent._memory_store = None
    agent._memory_enabled = True
    agent._user_profile_enabled = False
    agent._memory_nudge_interval = 5
    agent._skill_nudge_interval = 5
    agent.background_review_callback = None
    agent.status_callback = None
    agent._cached_system_prompt = (
        "PARENT-SYSTEM-PROMPT-BYTES — must be inherited verbatim "
        "for prefix-cache parity"
    )
    agent.ephemeral_system_prompt = (
        "WebUI session context:\n- Pinned per-request gateway context"
    )
    import datetime as _dt
    agent.session_start = _dt.datetime(2026, 1, 1, 12, 0, 0)
    agent._MEMORY_REVIEW_PROMPT = "review memory"
    agent._SKILL_REVIEW_PROMPT = "review skills"
    agent._COMBINED_REVIEW_PROMPT = "review both"
    # Non-None so the test catches a missing-kwarg regression.
    agent.enabled_toolsets = ["memory", "skills", "terminal"]
    agent.disabled_toolsets = ["spotify", "feishu_doc"]
    # Non-None so the test catches reasoning_config NOT being inherited —
    # which would put the fork into a different Anthropic cache namespace.
    agent.reasoning_config = {"enabled": True, "effort": "medium"}
    # Non-empty so tests catch prefill/provider-routing NOT being inherited —
    # prefills sit right after the system message in the request body, and
    # OpenRouter provider pins decide WHICH upstream's cache gets hit.
    agent.prefill_messages = [{"role": "user", "content": "prefill turn"}]
    agent.providers_allowed = ["anthropic"]
    agent.providers_ignored = None
    agent.providers_order = None
    agent.provider_sort = "throughput"
    agent.provider_require_parameters = False
    agent.provider_data_collection = None
    return agent


class _SyncThread:
    """Drop-in replacement for threading.Thread that runs the target inline."""

    def __init__(self, *, target=None, daemon=None, name=None):
        self._target = target

    def start(self):
        if self._target:
            self._target()


def _make_recorder_class(captured=None, record_on_run=()):
    """Build a Recorder class standing in for the review-fork AIAgent.

    Keeps the stub attribute list in ONE place: when
    ``_spawn_background_review`` starts touching a new fork attribute, only
    this factory needs the extra stub — not one copy per test.

    ``captured`` (dict): if given, ``__init__`` stores the full constructor
    kwargs under ``captured["init_kwargs"]`` so tests can assert on both
    kwarg values and kwarg *presence*.
    ``record_on_run``: instance attribute names copied into ``captured`` when
    ``run_conversation`` fires — for values the production code assigns
    after construction.
    """

    class _Recorder:
        def __init__(self, *args, **kwargs):
            if captured is not None:
                captured["init_kwargs"] = dict(kwargs)
            self._cached_system_prompt = None
            self._cached_system_prompt_static = None
            self._memory_write_origin = None
            self._memory_write_context = None
            self._memory_store = None
            self._memory_enabled = None
            self._user_profile_enabled = None
            self._memory_nudge_interval = None
            self._skill_nudge_interval = None
            self.suppress_status_output = None
            self.session_start = None
            self.session_id = None
            self.tools = None
            self.valid_tool_names = set()
            self._tool_snapshot_generation = 0
            self.ephemeral_system_prompt = kwargs.get("ephemeral_system_prompt")
            bind_child_identity(self, kwargs.get("child_identity"))  # as AIAgent's construction binds it

        def run_conversation(self, *args, **kwargs):
            if captured is not None:
                for _name in record_on_run:
                    captured[_name] = getattr(self, _name)
            raise RuntimeError(
                "stop after recording — don't actually call the API"
            )

        def shutdown_memory_provider(self):
            pass

        def close(self):
            pass

    return _Recorder


def test_review_fork_inherits_parent_cached_system_prompt():
    """The review fork's _cached_system_prompt must equal the parent's byte-for-byte.

    Anthropic's prefix cache keys on exact bytes; any divergence (timestamp
    minute tick, fresh session_id, narrower skills_prompt) shifts the key
    and forces a full re-cache. Inheriting the parent's cached prompt is
    the cheap, mechanical fix.
    """
    import run_agent

    agent = _make_agent_stub(run_agent.AIAgent)

    captured = {}
    parent_prompt = agent._cached_system_prompt

    _Recorder = _make_recorder_class()

    with patch.object(run_agent, "AIAgent", _Recorder), \
         patch("threading.Thread", _SyncThread):
        # The production code assigns _cached_system_prompt AFTER __init__,
        # so wrap the recorder's __setattr__ to see that post-construction
        # write from _spawn_background_review.
        orig_setattr = _Recorder.__setattr__

        def _spy_setattr(self, name, value):
            if name == "_cached_system_prompt":
                captured["written_prompt"] = value
            orig_setattr(self, name, value)

        with patch.object(_Recorder, "__setattr__", _spy_setattr):
            agent._spawn_background_review(
                messages_snapshot=[],
                review_memory=True,
                review_skills=False,
            )

    assert "written_prompt" in captured, (
        "_spawn_background_review never assigned _cached_system_prompt on the review agent"
    )
    assert captured["written_prompt"] == parent_prompt, (
        f"Review fork's _cached_system_prompt diverged from parent's. "
        f"Got {captured['written_prompt']!r}, expected {parent_prompt!r}. "
        "This breaks Anthropic/OpenRouter prefix-cache parity (#25322)."
    )


def test_same_model_review_fork_preserves_static_cache_breakpoint():
    """Regression for #166111: rebuilding the static tier can shift the breakpoint."""
    import run_agent
    from agent.background_review import build_cache_parity_fork
    from agent.conversation_loop import _redecorate_prompt_cache_for_provider

    agent = _make_agent_stub(run_agent.AIAgent)
    agent.provider = "anthropic"
    rebuilt_prefix = "Stable instructions.\n"
    parent_prefix = rebuilt_prefix + "More stable instructions.\n"
    suffix = "Session context."
    agent._cached_system_prompt = parent_prefix + suffix

    with patch.object(run_agent, "AIAgent", _make_recorder_class()):
        assert not hasattr(agent, "_cached_system_prompt_static")
        fork, _rt, routed = build_cache_parity_fork(agent, {}, max_iterations=5)
        assert not routed
        assert fork._cached_system_prompt_static is None

        agent._cached_system_prompt_static = parent_prefix
        fork, _rt, routed = build_cache_parity_fork(agent, {}, max_iterations=5)

    assert not routed
    inherited_prefix = fork._cached_system_prompt_static
    fork.provider = agent.provider
    fork.model = agent.model
    fork._use_prompt_caching = True
    fork._use_native_cache_layout = True
    fork._cache_ttl = "5m"
    messages = [
        {"role": "system", "content": fork._cached_system_prompt},
        {"role": "user", "content": "Review this conversation."},
    ]
    with patch("agent.system_prompt.build_system_prompt_parts",
               return_value={"stable": rebuilt_prefix}):
        decorated, _, _ = _redecorate_prompt_cache_for_provider(fork, messages)

    static, volatile = decorated[0]["content"]
    assert static == {
        "type": "text",
        "text": parent_prefix,
        "cache_control": {"type": "ephemeral"},
    }
    assert volatile["text"] == suffix
    assert inherited_prefix == parent_prefix


def test_same_model_review_fork_keeps_parent_unsplit_system_prompt():
    """A parent whose static rebuild failed sends its system prompt unsplit; the fork must too.

    ``reconstruct_static_prefix`` memoizes a failed rebuild per stored prompt and the
    parent then sends the stored bytes with no static/volatile split. A fork that drops
    the memo rebuilds the tier itself and can place a breakpoint the parent never sent.
    """
    import run_agent
    from agent.background_review import build_cache_parity_fork
    from agent.conversation_loop import _redecorate_prompt_cache_for_provider

    agent = _make_agent_stub(run_agent.AIAgent)
    agent.provider = "anthropic"
    rebuilt_prefix = "Stable instructions.\n"
    agent._cached_system_prompt = rebuilt_prefix + "Session context."
    agent._cached_system_prompt_static = None
    agent._static_rebuild_failed_for = agent._cached_system_prompt

    with patch.object(run_agent, "AIAgent", _make_recorder_class()):
        fork, _rt, routed = build_cache_parity_fork(agent, {}, max_iterations=5)
    assert not routed

    fork.provider = agent.provider
    fork.model = agent.model
    fork._use_prompt_caching = True
    fork._use_native_cache_layout = True
    fork._cache_ttl = "5m"
    messages = [
        {"role": "system", "content": fork._cached_system_prompt},
        {"role": "user", "content": "Review this conversation."},
    ]
    with patch("agent.system_prompt.build_system_prompt_parts",
               return_value={"stable": rebuilt_prefix}) as build:
        decorated, _, _ = _redecorate_prompt_cache_for_provider(fork, messages)

    blocks = decorated[0]["content"]
    assert [block["text"] for block in blocks] == [agent._cached_system_prompt]
    assert fork._cached_system_prompt_static is None
    build.assert_not_called()


def test_routed_review_fork_does_not_inherit_static_system_prompt():
    import run_agent
    from agent.background_review import build_cache_parity_fork

    agent = _make_agent_stub(run_agent.AIAgent)
    agent._cached_system_prompt_static = "PARENT-SYSTEM-PROMPT-BYTES"

    with patch.object(run_agent, "AIAgent", _make_recorder_class()), \
         patch("agent.background_review._resolve_review_runtime",
               return_value={"routed": True, "model": "other-model"}):
        fork, _rt, routed = build_cache_parity_fork(agent, max_iterations=5)

    assert routed
    assert fork._cached_system_prompt_static is None


def test_review_fork_inherits_parent_ephemeral_system_prompt():
    """The fork must send the parent's complete effective system prompt.

    Gateway session context is appended through ``ephemeral_system_prompt`` at
    API-call time, outside ``_cached_system_prompt``.  Copying only the cached
    base therefore makes every background review diverge at the gateway block
    and miss the parent's warm prefix cache.
    """
    import run_agent

    agent = _make_agent_stub(run_agent.AIAgent)
    captured = {}
    _Recorder = _make_recorder_class(
        captured,
        record_on_run=("_cached_system_prompt", "ephemeral_system_prompt"),
    )

    with patch.object(run_agent, "AIAgent", _Recorder), \
         patch("threading.Thread", _SyncThread):
        agent._spawn_background_review(
            messages_snapshot=[],
            review_memory=True,
            review_skills=False,
        )

    # Pairwise asserts: stronger than comparing a locally re-joined
    # "effective" prompt (which would re-implement the production join and
    # silently keep passing if the separator ever changed — and would compare
    # equal for cached="A\n\nB"/ephemeral="" vs cached="A"/ephemeral="B").
    assert captured["_cached_system_prompt"] == agent._cached_system_prompt
    assert captured["ephemeral_system_prompt"] == agent.ephemeral_system_prompt


def test_review_fork_inherits_prefill_and_provider_routing():
    """Non-routed fork must inherit prefill messages and OpenRouter pins.

    Prefill messages are inserted right after the system message at
    API-call time, so omitting them diverges the fork's request body from
    the parent's warm prefix at message index 1. OpenRouter provider pins
    (providers_allowed/order/sort/...) decide which UPSTREAM provider serves
    the request — prompt caches live per upstream, so an unpinned fork can
    be routed to a different upstream and miss even a byte-identical prefix.
    """
    import run_agent

    agent = _make_agent_stub(run_agent.AIAgent)
    captured = {}
    _Recorder = _make_recorder_class(captured)

    with patch.object(run_agent, "AIAgent", _Recorder), \
         patch("threading.Thread", _SyncThread):
        agent._spawn_background_review(
            messages_snapshot=[],
            review_memory=True,
            review_skills=False,
        )

    init_kwargs = captured.get("init_kwargs", {})
    assert init_kwargs.get("prefill_messages") == agent.prefill_messages
    # Must be a DEEP copy: the fork's unicode-error recovery
    # (_sanitize_messages_surrogates) mutates prefill dicts in place, so
    # aliased dicts would let the fork rewrite the parent's prefill bytes
    # — silently breaking the parent's own warm prefix.
    assert (
        init_kwargs["prefill_messages"][0] is not agent.prefill_messages[0]
    ), "fork prefill aliases the parent's dicts (needs deepcopy)"
    assert init_kwargs.get("providers_allowed") == agent.providers_allowed
    assert init_kwargs.get("provider_sort") == agent.provider_sort


def test_same_model_review_preserves_named_custom_provider_image_prefix():
    """Regression for #177524: native image history must stay native in a review fork."""
    import run_agent
    from agent.background_review import build_cache_parity_fork

    agent = _make_agent_stub(run_agent.AIAgent)
    agent.provider = "custom"
    agent.requested_provider = "gpu-ai"
    agent.api_mode = "chat_completions"
    agent.base_url = "http://127.0.0.1:12345/v1"
    agent.api_key = "test-key"
    cfg = {
        "providers": {
            "gpu-ai": {"models": {agent.model: {"supports_vision": True}}},
        },
    }
    messages = [
        {"role": "system", "content": agent._cached_system_prompt},
        {"role": "user", "content": [
            {"type": "text", "text": "Describe this image."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]},
    ]

    with (
        patch("hermes_cli.config.load_config", return_value=cfg),
        patch("agent.image_routing._runtime_main", return_value=""),
        patch("agent.image_routing._VISION_PROBES", ()),
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.model_metadata.get_model_context_length", return_value=256_000),
        patch("agent.context_compressor.get_model_context_length", return_value=256_000),
        patch.object(run_agent.AIAgent, "_describe_image_for_anthropic_fallback",
                     return_value="[image description]") as describe,
    ):
        assert agent._model_supports_vision()
        parent_messages = agent._prepare_messages_for_non_vision_model(messages)
        assert parent_messages == messages
        fork, _rt, routed = build_cache_parity_fork(agent, {}, max_iterations=5)
        try:
            assert not routed
            assert fork._prepare_messages_for_non_vision_model(messages) == parent_messages
            describe.assert_not_called()
            assert fork.requested_provider == "gpu-ai"
            assert fork._cached_system_prompt == agent._cached_system_prompt
        finally:
            fork.close()


def test_review_fork_pins_session_start_and_session_id():
    """Defensive complement to cached-system-prompt inheritance.

    Even though ``_cached_system_prompt`` inheritance short-circuits the
    normal rebuild path, pinning ``session_start`` and ``session_id`` to
    the parent's guarantees byte-identical output from any code path that
    re-renders parts of the system prompt (compression, plugin hooks).
    """
    import run_agent

    agent = _make_agent_stub(run_agent.AIAgent)

    captured = {}
    _Recorder = _make_recorder_class(
        captured, record_on_run=("session_start", "session_id")
    )

    with patch.object(run_agent, "AIAgent", _Recorder), \
         patch("threading.Thread", _SyncThread):
        agent._spawn_background_review(
            messages_snapshot=[],
            review_memory=True,
            review_skills=False,
        )

    assert captured.get("session_start") == agent.session_start, (
        "Review fork did not inherit parent's session_start — "
        "system-prompt rebuild paths would diverge."
    )
    assert captured.get("session_id") == agent.session_id, (
        "Review fork did not inherit parent's session_id — "
        "system-prompt rebuild paths would diverge."
    )






def test_routed_review_fork_does_not_inherit_reasoning_config():
    """Routed aux path: the fork must NOT inherit the parent's reasoning_config.

    When ``auxiliary.background_review.{provider,model}`` routes the review
    to a different model, cache parity is moot (the cache is cold on that
    model regardless) and the parent's effort vocabulary may be invalid for
    the routed model/provider (OpenRouter ``extra_body.reasoning.effort`` is
    forwarded unclamped; codex_responses passes ``max``/``ultra`` through
    unmapped except on gpt-5.6/xAI). The routed fork must fall back to
    provider defaults, mirroring the ``not _routed`` gate on
    ``_cached_system_prompt`` inheritance.
    """
    import run_agent
    import agent.background_review as bg_review

    agent_stub = _make_agent_stub(run_agent.AIAgent)
    agent_stub.provider = "custom"
    agent_stub.requested_provider = "gpu-ai"

    captured = {}
    _Recorder = _make_recorder_class(captured)

    routed_runtime = {
        "provider": "openrouter",
        "model": "aux-cheap-model",
        "api_key": "test-key",
        "base_url": None,
        "api_mode": None,
        "credential_pool": None,
        "request_overrides": {},
        "max_tokens": None,
        "command": None,
        "args": [],
        "routed": True,
    }

    with patch.object(run_agent, "AIAgent", _Recorder), \
         patch.object(bg_review, "_resolve_review_runtime",
                      return_value=routed_runtime), \
         patch("threading.Thread", _SyncThread):
        agent_stub._spawn_background_review(
            messages_snapshot=[],
            review_memory=True,
            review_skills=False,
        )

    init_kwargs = captured.get("init_kwargs", {})
    assert "reasoning_config" not in init_kwargs, (
        f"Routed review fork was passed the parent's reasoning_config "
        f"({init_kwargs.get('reasoning_config')!r}). On the routed path the "
        "cache is cold (no parity benefit) and the parent's effort value may "
        "be invalid for the routed model/provider — it must be omitted so "
        "the fork uses provider defaults."
    )
    # The whole cache-parity kwarg family shares the same ``not _routed``
    # gate — a future refactor hoisting any of them out of the gate must
    # fail here, not silently ship parent-only context to a foreign model.
    for _gated in (
        "requested_provider",
        "ephemeral_system_prompt",
        "prefill_messages",
        "providers_allowed",
        "provider_sort",
    ):
        assert _gated not in init_kwargs, (
            f"Routed review fork was passed parent-only kwarg {_gated!r}; "
            "cache-parity inheritance must stay behind the not-routed gate."
        )


def test_review_fork_inherited_tools_survive_compaction_refresh():
    """Inherited tools survive mid-review compaction refresh (#103579).

    Acceptance criterion 1 requires the fork to advertise the same tools[] as
    the parent when targeting the same cache scope. Mid-review compaction
    boundaries invoke refresh_agent_mcp_tools(content_aware=True), which re-reads
    the live registry and drops memory provider tools unless the snapshot
    generation staleness check refuses the rebuild.
    """
    import run_agent
    from agent.background_review import build_cache_parity_fork
    from agent.tool_snapshot import refresh_agent_mcp_tools

    agent = _make_agent_stub(run_agent.AIAgent)
    parent_tools = [
        {"type": "function", "function": {"name": "terminal_command"}},
        {"type": "function", "function": {"name": "read_file"}},
        {"type": "function", "function": {"name": "memory"}},
        {"type": "function", "function": {"name": "fact_store"}},
        {"type": "function", "function": {"name": "fact_feedback"}},
    ]
    agent.tools = parent_tools

    _Recorder = _make_recorder_class()

    with patch.object(run_agent, "AIAgent", _Recorder):
        fork, _rt, routed = build_cache_parity_fork(agent, max_iterations=5)
        assert not routed
        assert fork.tools == parent_tools
        # Deep copy: the fork's later in-place tool edits must not leak into the parent's array.
        assert fork.tools is not parent_tools and fork.tools[0] is not parent_tools[0]

        # Simulate mid-review compaction boundary tool refresh
        added = refresh_agent_mcp_tools(fork, content_aware=True)
        assert added == set()
        assert [t["function"]["name"] for t in fork.tools] == [
            "terminal_command", "read_file", "memory", "fact_store", "fact_feedback"
        ]
        assert fork.valid_tool_names == {
            "terminal_command", "read_file", "memory", "fact_store", "fact_feedback"
        }


def test_unrouted_review_fork_inherits_empty_tool_surface():
    """Empty parent tools[] is a valid snapshot and must be copied and frozen (#103579).

    If no tools pass availability when the parent is constructed (parent.tools = []),
    the unrouted fork must inherit an empty list and freeze _tool_snapshot_generation.
    This guarantees late MCP/plugin tools discovered during fork construction or
    mid-review compaction do not break cache parity against the parent's empty surface.
    """
    import run_agent
    from agent.background_review import build_cache_parity_fork
    from agent.tool_snapshot import refresh_agent_mcp_tools

    agent = _make_agent_stub(run_agent.AIAgent)
    agent.tools = []

    _BaseRecorder = _make_recorder_class()

    class _RecorderWithLateTool(_BaseRecorder):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Simulate a late tool appearing in the constructor result before inheritance
            self.tools = [{"type": "function", "function": {"name": "newly_available"}}]
            self.valid_tool_names = {"newly_available"}

    with patch.object(run_agent, "AIAgent", _RecorderWithLateTool):
        fork, _rt, routed = build_cache_parity_fork(agent, max_iterations=5)
        assert not routed
        assert fork.tools == []
        assert fork.tools is not agent.tools
        assert fork.valid_tool_names == set()

        # Compaction refresh must refuse rebuild on frozen snapshot
        added = refresh_agent_mcp_tools(fork, content_aware=True)
        assert added == set()
        assert fork.tools == []
        assert fork.valid_tool_names == set()


def test_same_model_review_surfaces_ignored_reasoning_effort_once():
    """#104116: ``auxiliary.background_review.reasoning_effort`` is dropped on the same-model path
    (cache parity, #30532) — that no-op must be visible instead of silent, and must not fire per
    fork (a nudge-per-turn session would spam)."""
    import run_agent
    from agent.background_review import build_cache_parity_fork

    agent = _make_agent_stub(run_agent.AIAgent)
    warnings = []
    agent._emit_warning = warnings.append
    captured = {}
    _Recorder = _make_recorder_class(captured)

    with patch.object(run_agent, "AIAgent", _Recorder):
        _fork, _rt, routed = build_cache_parity_fork(
            agent, {"reasoning_effort": "low"}, max_iterations=5)
        assert not routed
        assert len(warnings) == 1, f"expected exactly one notice, got {warnings!r}"
        assert "reasoning_effort" in warnings[0], warnings[0]
        # Cache-parity behaviour itself is unchanged: the fork still inherits the parent verbatim.
        assert captured["init_kwargs"]["reasoning_config"] == agent.reasoning_config
        # Second fork on the same parent: no repeat.
        build_cache_parity_fork(agent, {"reasoning_effort": "low"}, max_iterations=5)
        assert len(warnings) == 1, f"notice repeated per fork: {warnings!r}"


def test_review_effort_notice_only_for_same_model_review_forks():
    """No notice when the key is unset, when the fork is routed (#94825 owns that path), or for the
    /btw ``side_question`` fork sharing ``build_cache_parity_fork``."""
    import run_agent
    import agent.background_review as bg_review
    from agent.background_review import build_cache_parity_fork

    _Recorder = _make_recorder_class()
    routed_runtime = {
        "provider": "openrouter", "model": "aux-cheap-model", "api_key": "test-key",
        "base_url": None, "api_mode": None, "credential_pool": None, "request_overrides": {},
        "max_tokens": None, "command": None, "args": [], "routed": True,
    }

    def _warns(task_cfg, **kwargs):
        agent = _make_agent_stub(run_agent.AIAgent)
        warnings = []
        agent._emit_warning = warnings.append
        with patch.object(run_agent, "AIAgent", _Recorder):
            build_cache_parity_fork(agent, task_cfg, max_iterations=5, **kwargs)
        return warnings

    assert _warns({"reasoning_effort": ""}) == []
    assert _warns({}) == []
    assert _warns({"reasoning_effort": "low"}, write_origin="side_question") == []
    with patch.object(bg_review, "_resolve_review_runtime", return_value=routed_runtime):
        assert _warns({"reasoning_effort": "low"}) == []


def test_same_model_fork_inherits_parent_cache_scope_gateway_key(tmp_path):
    """#109964 invariant 1 (gateway-key case): the same-model review fork must
    resolve the PARENT's cache scope, even though it is _persist_disabled and
    _session_db=None. Pre-fix, both resolvers diverged on their own — the header
    (affinity) and body (prompt_cache_key) keyed a different bucket, costing one
    cold ~full-context request per review."""
    import run_agent
    from agent.background_review import build_cache_parity_fork
    from agent.prompt_cache_scope import (
        declared_conversation_scope,
        resolve_prompt_cache_scope,
    )
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        agent = _make_agent_stub(run_agent.AIAgent)
        # Gateway parent shape: declared key, real DB row behind it.
        agent._gateway_session_key = "gw-key-1"
        agent._session_db = db
        agent.persistence = db
        seed_session(db, "sess-123", "test")

        with patch.object(run_agent, "AIAgent", _make_recorder_class()):
            fork, _rt, routed = build_cache_parity_fork(agent, max_iterations=5)
            btw, _rt, _ = build_cache_parity_fork(agent, max_iterations=5, write_origin="side_question")

        assert not routed
        # Only the review fork may derive its own xAI scope after compacting; /btw never does.
        tags = [getattr(f, "_prompt_cache_fork_tag", None) for f in (fork, btw)]
        assert tags == ["review", None], tags
        parent_scope = resolve_prompt_cache_scope(agent)
        assert parent_scope.startswith("gwk_"), parent_scope
        # The fork stamps the parent's resolved scope; both resolvers honor it.
        assert getattr(fork, "_inherited_cache_scope", None) == parent_scope
        assert declared_conversation_scope(fork) == parent_scope
        assert resolve_prompt_cache_scope(fork) == parent_scope
    finally:
        db.close()


def test_same_model_fork_inherits_parent_cache_scope_rotated_lineage(tmp_path):
    """#109964 invariant 1 (rotated-lineage case): a CLI parent whose lineage
    root != current physical id must also pass its scope to the fork. Pre-fix
    the parent resolved 'root-sid' while the fork fell to the physical id.

    Every identity the fork publishes must equal the parent's: body cache key, the
    affinity header (None for both — a physical root is not a declared ``gwk_`` scope)
    and the Portal ``conversation=`` root (fork has no DB to walk the lineage)."""
    import run_agent
    from agent.background_review import build_cache_parity_fork
    from agent.prompt_cache_scope import declared_conversation_scope, resolve_prompt_cache_scope
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        agent = _make_agent_stub(run_agent.AIAgent)
        agent._session_db = db
        agent.persistence = db
        # Legacy compression rotation: parent row ends, child inherits its lineage.
        seed_session(db, "root-sid", "test", end_reason="compression")
        seed_session(db, "sess-123", "test", parent_session_id="root-sid")
        agent.session_id = "sess-123"

        with patch.object(run_agent, "AIAgent", _make_recorder_class()):
            fork, _rt, routed = build_cache_parity_fork(agent, max_iterations=5)

        assert not routed
        assert resolve_prompt_cache_scope(agent) == "root-sid"
        assert getattr(fork, "_inherited_cache_scope", None) == "root-sid"
        assert resolve_prompt_cache_scope(fork) == "root-sid"
        assert declared_conversation_scope(fork) is declared_conversation_scope(agent) is None
        fork_root = run_agent.AIAgent._conversation_root_id(fork)
        assert fork_root == agent._conversation_root_id() == "root-sid"
    finally:
        db.close()


def test_routed_fork_does_not_inherit_cache_scope():
    """#109964 invariant 2: a routed (different-model) fork is cache-cold on
    that model anyway — it must NOT inherit the parent's scope. Nor may fresh
    agents (no attribute set) be affected: the fail-closed default stands."""
    import run_agent
    from agent.background_review import build_cache_parity_fork

    agent = _make_agent_stub(run_agent.AIAgent)
    agent._gateway_session_key = "gw-key-1"
    agent._prompt_cache_scope_memo = (("sess-123", True), "gwk_parentscope0000000000abc")

    _RoutedRecorder = _make_recorder_class()

    with patch.object(run_agent, "AIAgent", _RoutedRecorder), \
         patch("agent.background_review._resolve_review_runtime",
               lambda *a, **k: {"routed": True, "model": "other-model"}):
        fork, _rt, routed = build_cache_parity_fork(agent, max_iterations=5)

    assert routed
    assert not getattr(fork, "_inherited_cache_scope", None), (
        "Routed fork must not inherit the parent's cache scope — its prefix "
        "is cache-cold on the different model regardless."
    )
