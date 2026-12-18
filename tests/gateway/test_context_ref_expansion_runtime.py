"""Regression test for the "@" context-reference-expansion block in
``GatewayRunner._prepare_inbound_message_text``.

Bug: the block read ``self._model`` / ``self._base_url`` to resolve the
model/base_url for ``get_model_context_length_async``. ``GatewayRunner``
never assigns either attribute (that pattern was copy-pasted from
``HermesCLI``, which does carry ``self.model``/``self.base_url`` — see
commit da44c196b). Every message containing "@" raised ``AttributeError``
inside the ``try`` block, which the surrounding ``except Exception`` silently
swallowed at debug level, so ``preprocess_context_references_async`` never
ran in the gateway and @-references (``@file:``, ``@folder:``, ``@diff``,
etc.) passed through to the model completely unexpanded.

These tests pin the fix: the block must resolve model/provider/base_url via
``self._resolve_session_agent_runtime`` (the same session-aware resolution
the hygiene-compression block already uses) and must actually reach
``preprocess_context_references_async`` with a real context length.
"""
import logging
import threading
from contextlib import contextmanager

import pytest

import gateway.run as gateway_run
from agent.context_references import ContextReferenceResult
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource


def _make_runner() -> GatewayRunner:
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="fake")},
    )
    runner.adapters = {}
    # Attrs touched by _resolve_session_agent_runtime on a bare test runner
    # (mirrors tests/gateway/test_empty_model_recovery.py).
    runner._session_model_overrides = {}
    runner._service_tier = None
    runner._agent_cache = {}
    runner._agent_cache_lock = threading.Lock()
    return runner


def _source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="123",
        chat_name="DM",
        chat_type="private",
        user_name="Alice",
    )


def _patch_runtime_resolution(monkeypatch) -> None:
    """Stub the module-level runtime resolution so the test never hits the
    network — mirrors _patch_resolution() in test_empty_model_recovery.py."""
    monkeypatch.setattr(
        gateway_run, "_resolve_gateway_model", lambda cfg=None: "openai/gpt-4.1-mini"
    )
    monkeypatch.setattr(
        gateway_run,
        "_resolve_runtime_agent_kwargs",
        lambda: {
            "provider": "openai",
            "api_key": "test-key",
            "base_url": "https://api.openai.com/v1",
            "api_mode": "chat_completions",
        },
    )
    # config_context_length is int > 0, so get_model_context_length_async's
    # config-override short-circuit (agent/model_metadata.py) fires and
    # returns it directly — no network probe needed.
    monkeypatch.setattr(
        gateway_run,
        "_load_gateway_config",
        lambda: {"model": {"default": "openai/gpt-4.1-mini", "context_length": 128000}},
    )


@pytest.mark.asyncio
async def test_at_reference_reaches_preprocessor_with_real_context_length(
    monkeypatch, caplog
):
    """A message containing "@" must reach preprocess_context_references_async
    with a real (int > 0) context_length, and the except branch must not
    fire. This fails on unfixed code with AttributeError:
    'GatewayRunner' object has no attribute '_model' (swallowed as a debug
    log, so pre-fix this assertion sees no expansion and no captured call)."""
    runner = _make_runner()
    source = _source()
    _patch_runtime_resolution(monkeypatch)

    captured: dict = {}

    async def _fake_preprocess(message, *, cwd, context_length, url_fetcher=None, allowed_root=None, **_):
        captured["message"] = message
        captured["cwd"] = cwd
        captured["context_length"] = context_length
        captured["allowed_root"] = allowed_root
        # As the real preprocessor does: the message as typed, then what it attached.
        return ContextReferenceResult(
            message=f"{message}\n\n[expanded body]",
            original_message=message,
            expanded=True,
        )

    import agent.context_references as ctx_mod

    monkeypatch.setattr(ctx_mod, "preprocess_context_references_async", _fake_preprocess)

    caplog.set_level(logging.DEBUG, logger="gateway.run")

    event = MessageEvent(text="please look at @file:notes.txt", source=source)

    result = await runner._prepare_inbound_message_text(
        event=event,
        source=source,
        history=[],
    )

    # The except branch (AttributeError on self._model/self._base_url,
    # pre-fix) must not have fired.
    assert not any(
        "@ context reference expansion failed" in record.getMessage()
        for record in caplog.records
    ), "the except branch swallowed an exception instead of reaching the preprocessor"

    # preprocess_context_references_async must actually have been called,
    # with a real positive context length (not skipped by the AttributeError).
    assert captured, "preprocess_context_references_async was never called"
    assert isinstance(captured["context_length"], int)
    assert captured["context_length"] > 0
    assert captured["context_length"] == 128000

    # The expanded result from the (stubbed) preprocessor must have been
    # adopted as the final message text.
    assert captured["message"] == "please look at @file:notes.txt"
    assert result == "please look at @file:notes.txt\n\n[expanded body]"


@pytest.mark.asyncio
async def test_at_reference_ignores_global_context_for_runtime_route_override(monkeypatch):
    """Context expansion must not inherit a global pin from another route."""
    runner = _make_runner()
    source = _source()
    captured = {}

    monkeypatch.setattr(
        gateway_run,
        "_load_gateway_config",
        lambda: {
            "model": {
                "default": "shared-model",
                "provider": "custom",
                "base_url": "https://large.example/v1",
                "context_length": 1_048_576,
            }
        },
    )
    monkeypatch.setattr(
        runner,
        "_resolve_session_agent_runtime",
        lambda **_kwargs: (
            "shared-model",
            {
                "provider": "custom",
                "api_key": "test",
                "base_url": "https://small.example/v1",
            },
        ),
    )

    import agent.context_references as ctx_mod
    import agent.model_metadata as model_meta_mod

    async def _fake_get_context(_model, **kwargs):
        captured["config_context_length"] = kwargs["config_context_length"]
        return 32_768

    async def _passthrough(message, **_kwargs):
        return ContextReferenceResult(message=message, original_message=message)

    monkeypatch.setattr(model_meta_mod, "get_model_context_length_async", _fake_get_context)
    monkeypatch.setattr(ctx_mod, "preprocess_context_references_async", _passthrough)

    await runner._prepare_inbound_message_text(
        event=MessageEvent(text="@file:note", source=source), source=source, history=[]
    )
    assert captured["config_context_length"] is None


@pytest.mark.asyncio
async def test_oversized_file_reference_reaches_gateway_as_tool_readable_path(
    tmp_path, monkeypatch
):
    runner = _make_runner()
    source = _source()
    _patch_runtime_resolution(monkeypatch)

    payload = tmp_path / "large.txt"
    payload.write_text("FULL-CONTENT-MARKER\n" + ("x" * 300_000), encoding="utf-8")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))

    result = await runner._prepare_inbound_message_text(
        event=MessageEvent(text=f"Inspect @file:{payload.name}", source=source),
        source=source,
        history=[],
    )

    assert result is not None
    assert str(payload) in result
    assert "too large to inline safely" in result
    assert "FULL-CONTENT-MARKER" not in result
    assert "context injection refused" not in result


def _profile_home(root, name, config, workspace):
    """A profile whose terminal cwd is *workspace* (the scope binds its terminal policy)."""
    home = root / "profiles" / name
    home.mkdir(parents=True)
    (home / "config.yaml").write_text(f"terminal:\n  cwd: {workspace}\n{config}", encoding="utf-8")
    return home


def _workspace(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("NOTES-MARKER\n", encoding="utf-8")
    return workspace


@pytest.mark.asyncio
async def test_routed_profile_with_references_disabled_keeps_message_literal(tmp_path, monkeypatch):
    """Multiplexed A -> B -> A: the profile a message runs in decides, read under its own scope."""
    runner = _make_runner()
    runner.config.multiplex_profiles = True
    _patch_runtime_resolution(monkeypatch)
    workspace = _workspace(tmp_path)
    homes = {
        "alice": _profile_home(tmp_path, "a", "", workspace),
        "bob": _profile_home(tmp_path, "b", "context_references:\n  enabled: false\n", workspace),
    }
    monkeypatch.setattr(runner, "_resolve_profile_home_for_source", lambda source: homes[source.user_id])

    async def prepare(user_id):
        source = SessionSource(platform=Platform.TELEGRAM, chat_id="123", chat_type="private", user_id=user_id)
        return await runner._prepare_profile_scoped_inbound_message_text(
            event=MessageEvent(text="read @file:notes.txt", source=source), source=source, history=[])

    assert "NOTES-MARKER" in await prepare("alice")
    literal = await prepare("bob")
    assert "read @file:notes.txt" in literal and "NOTES-MARKER" not in literal
    assert "NOTES-MARKER" in await prepare("alice")


@pytest.mark.asyncio
async def test_queued_follow_up_keeps_references_literal_when_the_profile_disables_them(tmp_path, monkeypatch):
    from hermes_constants import get_hermes_home
    from tests.gateway.test_run_progress_topics import _run_with_agent

    workspace = _workspace(tmp_path)
    (get_hermes_home() / "config.yaml").write_text("context_references:\n  enabled: false\n", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_CWD", str(workspace))

    async def _context_length(self, source, session_key):
        return 128000

    monkeypatch.setattr(GatewayRunner, "_inbound_model_context_length", _context_length)
    seen = []

    class _Agent:
        def __init__(self, **kwargs):
            self.tools = []

        def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
            seen.append(message)
            return {"final_response": f"answer {len(seen)}", "messages": [], "api_calls": 1}

    await _run_with_agent(monkeypatch, tmp_path, _Agent, session_id="sess-literal-follow-up",
                          pending_text="read @file:notes.txt")

    assert len(seen) == 2
    assert "read @file:notes.txt" in seen[1] and "NOTES-MARKER" not in seen[1]


_DISABLED = {"context_references": {"enabled": False}}


@pytest.mark.asyncio
@pytest.mark.parametrize("bypass, session_config, ambient, expands", [
    (True, {}, "context_references:\n  enabled: false\n", True),
    (False, {}, "context_references:\n  enabled: false\n", True),
    (False, _DISABLED, "", False),
], ids=["ignore-user-config", "managed-unset", "managed-disabled"])
async def test_managed_worker_text_follows_its_session_config_not_the_profile_in_scope(
        tmp_path, bypass, session_config, ambient, expands):
    """A managed session's own policy config (what its worker reads) decides, never the profile the
    owner's drain happens to run in; a bypass session (code defaults) expands as before."""
    from types import SimpleNamespace

    from agent.runtime_scope import bind_profile_scope
    from gateway.session_context_refs import managed_turn_text

    workspace = _workspace(tmp_path)
    policy = SimpleNamespace(
        config=lambda authority: {"model": {"context_length": 128000}, **session_config},
        current_model=lambda authority: "m", base_url="", provider="", cwd=str(workspace),
        ignore_user_config=bypass, source="kanban")
    row = {"payload": {"text": "read @file:notes.txt"}}

    home = _profile_home(tmp_path, "ambient", ambient, workspace)
    # The owning profile's home: upstream judges the turn's own-profile confinement from it.
    authority = SimpleNamespace(profile_id=str(home))
    with bind_profile_scope(home, hydrate_secrets=False):
        text, refusal = await managed_turn_text(authority, row, policy)

    assert refusal is None
    # ``None`` is the admitted text as committed.
    assert ("NOTES-MARKER" in (text or row["payload"]["text"])) is expands
