"""The Bot Chat composer pick contract on the API-server route (#161017).

A canonical Bot Chat's composer pick runs on the provider saved beside it while
``composer_override_profile`` still matches the profile's current config; a stale,
provider-less or unresolvable pick does not pin the session at all. The
session-persisted branch used to pin every row's model on the profile's provider, so a
cross-provider composer pick 400'd (Codex) or 404'd (Anthropic) on every
``hermes peer dm`` turn. The call site resolves the contract where the row is in hand
and passes a JSON-safe projection (``bot_chat_pick``) — the full row never reaches the
durable admission JSON.

The adapter tests drive the guarded ``_create_agent`` chain: on hosts whose repo
checkout lives inside the real Hermes home they trip ``tests/home_io_guard.py``
(verified environmental on the untouched tree — the pre-existing
``TestModelRoutesAgentCreation`` tests fail identically); CI is the arbiter there.
"""

from tests.gateway.test_api_server import _make_routing_adapter, _patch_create_agent_runtime


class TestBotChatComposerPickProvider:
    """A canonical Bot Chat's composer pick runs on the provider saved beside it while
    ``composer_override_profile`` still matches the profile's current config; a stale,
    provider-less or unresolvable pick does not pin the session at all (#161017). The
    session-persisted branch used to pin every row's model on the profile's provider, so
    a cross-provider composer pick 400'd (Codex) or 404'd (Anthropic) on every
    ``hermes peer dm`` turn. The call site resolves the contract where the row is in hand
    and passes a JSON-safe projection (``bot_chat_pick``) — the full row never reaches
    the durable admission JSON."""

    PROFILE = {"model": {"default": "gpt-5.2", "provider": "openai-codex"}}
    COMPOSER = {"model": "gpt-5.2", "provider": "openai-codex"}

    def _row(self, *, provider: "str | None" = "anthropic", composer=COMPOSER, title="Bot Chat", follow=True):
        model_config: dict = {"model": "claude-sonnet-4-6"}
        if follow:
            model_config["follow_profile_config"] = True
        if composer is not None:
            model_config["composer_override_profile"] = composer
        if provider is not None:
            model_config["provider"] = provider
        return {"id": "bot1", "title": title, "model": "claude-sonnet-4-6",
                "model_config": model_config}

    def _patch_env(self, monkeypatch, captured, *, pick_resolvable=True):
        class FakeAgent:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        _patch_create_agent_runtime(monkeypatch, captured, FakeAgent)
        monkeypatch.setattr("gateway.run._load_gateway_config", lambda: dict(self.PROFILE))

        def _unresolvable(provider, target_model=None):
            raise RuntimeError(f"no runtime for {provider!r} in tests")

        # Hermetic: the first resolver stage must fail so the tested stage is the one
        # under test (a real credential resolution here would leak the host's keys into
        # the captured kwargs).
        monkeypatch.setattr(
            "gateway.platforms.api_server._resolve_request_runtime_agent_kwargs", _unresolvable)
        if pick_resolvable:
            monkeypatch.setattr(
                "gateway.run._resolve_runtime_agent_kwargs_for_provider",
                lambda provider, target_model=None: {
                    "provider": provider, "api_key": f"sk-{provider}",
                    "base_url": f"https://{provider}.example/v1", "api_mode": "chat_completions"})
        else:
            monkeypatch.setattr(
                "gateway.run._resolve_runtime_agent_kwargs_for_provider", _unresolvable)
        adapter = _make_routing_adapter({})
        monkeypatch.setattr(adapter, "_ensure_store", lambda: None)
        monkeypatch.setattr(adapter, "_session_model_override_for", lambda *_: None)
        return adapter

    def test_live_pick_runs_on_its_own_provider(self, monkeypatch):
        captured: dict = {}
        adapter = self._patch_env(monkeypatch, captured)

        adapter._create_agent(
            session_id="s1", session_model="claude-sonnet-4-6",
            bot_chat_pick={"provider": "anthropic"})

        assert captured["model"] == "claude-sonnet-4-6"
        assert captured["provider"] == "anthropic"
        assert captured["api_key"] == "sk-anthropic"

    def test_stale_pick_does_not_pin_the_session(self, monkeypatch):
        captured: dict = {}
        adapter = self._patch_env(monkeypatch, captured)

        adapter._create_agent(
            session_id="s1", session_model="claude-sonnet-4-6",
            bot_chat_pick={"stale": True})

        # The profile's current config owns the turn: global default model + provider.
        assert captured["model"] == "global/model"
        assert captured["provider"] == "openrouter"

    def test_unresolvable_pick_provider_does_not_mispair(self, monkeypatch):
        """The reporter's spec: a pick whose provider cannot be resolved (logged out,
        removed, renamed) falls back to the profile config — sending the pick's model on
        the profile's provider is the original 400/404 (#161017)."""
        captured: dict = {}
        adapter = self._patch_env(monkeypatch, captured, pick_resolvable=False)

        adapter._create_agent(
            session_id="s1", session_model="claude-sonnet-4-6",
            bot_chat_pick={"provider": "ghost"})

        assert captured["model"] == "global/model"
        assert captured["provider"] == "openrouter"

    def test_non_bot_row_keeps_profile_pairing(self, monkeypatch):
        captured: dict = {}
        adapter = self._patch_env(monkeypatch, captured)

        adapter._create_agent(
            session_id="s1", session_model="claude-sonnet-4-6", bot_chat_pick=None)

        # POST /api/sessions {"model": ...} keeps today's behaviour: the row model on
        # the profile's provider.
        assert captured["model"] == "claude-sonnet-4-6"
        assert captured["provider"] == "openrouter"

    def test_pick_provider_unit_rows(self):
        from gateway.platforms.api_server_bot_chat import _BOT_PICK_STALE, bot_chat_pick_provider
        from gateway.session_policy import profile_target
        target = profile_target(self.PROFILE)
        assert target == ("gpt-5.2", "openai-codex")
        assert profile_target({"model": "foo/bar"}) == ("foo/bar", "")
        assert profile_target({"model": {"default": "m", "provider": "auto"}}) == ("m", "")
        assert profile_target({}) == ("", "")

        live = self._row()
        assert bot_chat_pick_provider(live, config_model_target=target) == "anthropic"
        stale = self._row(composer=dict(self.COMPOSER, provider="anthropic"))
        assert bot_chat_pick_provider(stale, config_model_target=target) is _BOT_PICK_STALE
        no_provider = self._row(provider=None)
        assert bot_chat_pick_provider(no_provider, config_model_target=target) is _BOT_PICK_STALE
        title_only = self._row(follow=False)
        assert bot_chat_pick_provider(title_only, config_model_target=target) == "anthropic"
        plain = self._row(title="session", follow=False)
        assert bot_chat_pick_provider(plain, config_model_target=target) is None
        assert bot_chat_pick_provider(None, config_model_target=target) is None
