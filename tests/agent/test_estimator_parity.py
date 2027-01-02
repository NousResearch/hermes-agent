"""Regression tests for #84371 — compaction dead-loop on reasoning-heavy
codex_responses sessions.

Root cause: the compaction TRIGGER (``estimate_messages_tokens_rough`` /
``estimate_request_tokens_rough``) charged stale ``reasoning`` /
``reasoning_content`` on EVERY assistant message, while the tail-protection
walk (``_find_tail_cut_by_tokens``) charged them on the newest turn only
(#73624).  On a session where most tokens live in stale reasoning replay the
trigger fires above threshold while the walk protects everything —
``middle_window_tokens == 0`` / "insufficient progress" — and the same
compaction re-fires every turn, each attempt burning a full aux
summarization.

Wire truth (``_chat_messages_to_responses_input``): the codex_responses
input builder never reads the text thinking keys; reasoning continuity rides
the encrypted ``codex_reasoning_items`` sidecar, which both estimators charge
unconditionally.  So the TRIGGER overcounted reality and the fix makes the
trigger route-aware (charge stale thinking only when the route echoes it),
while echo-back chat-completions routes (DeepSeek/Kimi/MiMo thinking mode)
now charge it in the walk too — one policy per session shape, chosen by
``message_sanitization.stale_thinking_reaches_wire``.
"""

import gc
from unittest.mock import patch

import pytest

from agent.compaction.context_compressor import (
    ContextCompressor,
    _estimate_msg_budget_tokens,
)
from agent.context_engine import ContextEngine
from agent.message_sanitization import record_reasoning_field_rejection, stale_thinking_reaches_wire
from agent.model_metadata import (
    estimate_messages_tokens_rough,
)

STALE_THINKING = "considering the next move carefully... " * 200  # ~2K tok

def _reasoning_heavy_session(n_turns: int = 40) -> list:
    """Transcript whose bulk is stale reasoning replay (the #84371 shape)."""
    msgs = [{"role": "system", "content": "You are Hermes."}]
    msgs.append({"role": "user", "content": "do the big task"})
    for i in range(n_turns):
        msgs.append(
            {
                "role": "assistant",
                "content": f"step {i}",
                "reasoning_content": STALE_THINKING,
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {"name": "t", "arguments": "{}"},
                    }
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"r{i}"})
    return msgs

class TestWireTruthPredicate:
    def test_codex_responses_never_ships_stale_thinking_text(self):
        assert stale_thinking_reaches_wire(
            "codex_responses", "deepseek", "deepseek-v4-flash", ""
        ) is False

    def test_chat_completions_echo_family_ships_it(self):
        # DeepSeek thinking mode over chat_completions echoes stored
        # reasoning_content back on every assistant turn.
        assert stale_thinking_reaches_wire(
            "", "deepseek", "deepseek-reasoner", "https://api.deepseek.com"
        ) is True

    def test_strict_chat_completions_strips_it(self):
        assert stale_thinking_reaches_wire(
            "", "mistral", "mistral-large", "https://api.mistral.ai"
        ) is False

    def test_a_rejection_leaves_the_carriers_it_does_not_name(self):
        assert stale_thinking_reaches_wire(
            "chat_completions", "openrouter", "m", "https://openrouter.ai/api/v1", rejected={"reasoning_content"}
        ) is True

class TestEstimatorParity:
    """Trigger-fires must imply the walk finds a compactable middle."""


    def test_newest_turn_thinking_still_charged(self):
        msgs = _reasoning_heavy_session(n_turns=2)
        stripped = estimate_messages_tokens_rough(
            msgs, charge_stale_thinking=False
        )
        no_thinking = estimate_messages_tokens_rough(
            [
                {k: v for k, v in m.items()
                 if k not in ("reasoning", "reasoning_content")}
                for m in msgs
            ]
        )
        # The newest assistant turn's thinking survives the stale strip.
        assert stripped > no_thinking

    def test_walk_charges_stale_thinking_on_echo_route(self):
        """Echo-back chat_completions route: the walk now charges stale
        thinking on every turn, matching the trigger's full charge; the
        codex_responses route keeps newest-turn-only.  Assert the per-route
        charge policy directly — for each route, the walk's per-message sum
        must land in the same size class as that route's trigger estimate."""
        msgs = _reasoning_heavy_session()
        from agent.compaction.context_compressor import _last_assistant_index

        cc_echo = ContextCompressor(
            model="deepseek-reasoner",
            provider="deepseek",
            api_mode="",
            base_url="https://api.deepseek.com",
            quiet_mode=True,
            config_context_length=200_000,
        )
        cc_codex = ContextCompressor(
            model="deepseek-v4-flash",
            provider="deepseek",
            api_mode="codex_responses",
            quiet_mode=True,
            config_context_length=200_000,
        )
        assert cc_echo._stale_thinking_on_wire() is True
        assert cc_codex._stale_thinking_on_wire() is False

        newest = _last_assistant_index(msgs)

        def walk_sum(cc):
            charge_all = cc._stale_thinking_on_wire()
            return sum(
                _estimate_msg_budget_tokens(
                    m, charge_stale_thinking=(charge_all or i == newest)
                )
                for i, m in enumerate(msgs)
            )

        trigger_echo = estimate_messages_tokens_rough(
            msgs, charge_stale_thinking=True
        )
        trigger_codex = estimate_messages_tokens_rough(
            msgs, charge_stale_thinking=False
        )
        walk_echo = walk_sum(cc_echo)
        walk_codex = walk_sum(cc_codex)

        # Per route, trigger and walk agree within a small rough-estimator
        # factor — the pre-fix codex disagreement was >3x.
        assert walk_echo <= trigger_echo * 2 and trigger_echo <= walk_echo * 2
        assert walk_codex <= trigger_codex * 2 and trigger_codex <= walk_codex * 2
        # And the echo route genuinely charges the stale thinking bulk.
        assert walk_echo > 3 * walk_codex


class _HostedEngine(ContextEngine):
    """A plugin engine that asks its host for a stock compressor after the agent is built."""

    name = "hosted"
    host = None

    def bind_host(self, host):
        self.host = host

    def update_from_response(self, usage):
        pass

    def should_compress(self, prompt_tokens=None):
        return False

    def compress(self, messages, current_tokens=None, **kwargs):
        return messages


def _agent_and_stock_compressor(engine=None):
    """A real agent on a route with one text carrier, and the stock compressor the host built for it."""
    from run_agent import AIAgent

    cfg = {"model": {"context_length": 204_800}, "context": {"engine": "hosted" if engine else "compressor"}}
    with (
        patch("hermes_cli.config.load_config", return_value=cfg),
        patch("hermes_cli.config.load_config_readonly", return_value=cfg),
        patch("plugins.context_engine.load_context_engine", return_value=engine),
    ):
        agent = AIAgent(
            api_key="test-key", provider="fireworks", base_url="https://api.fireworks.ai/inference/v1",
            api_mode="chat_completions", model="test/model", quiet_mode=True,
            skip_context_files=True, skip_memory=True,
        )
        return agent, engine.host.stock_compressor() if engine else agent.context_compressor


_REJECTION = "Extra inputs are not permitted, field: 'messages[2].reasoning_content'"


@pytest.mark.parametrize("hosted", [False, True], ids=["selected", "engine_factory"])
def test_a_rejected_carrier_leaves_both_estimates(hosted):
    """The endpoint refuses the only text carrier mid-session: preflight and tail both stop charging the stale
    text it no longer receives, on the compressor picked at init and on one an engine asks its host for later."""
    from agent.turn_context import _preflight_request_tokens

    agent, compressor = _agent_and_stock_compressor(_HostedEngine() if hosted else None)
    msgs = _reasoning_heavy_session()
    newest_only = [
        m if i == len(msgs) - 2 else {k: v for k, v in m.items() if k != "reasoning_content"}
        for i, m in enumerate(msgs)
    ]

    def charges(rows):
        tail = compressor._walk_tail_budget(rows, 0, 10**9, 0, cut_at_break=False)[1]
        return _preflight_request_tokens(agent, rows, ""), tail

    before = charges(msgs)
    assert record_reasoning_field_rejection(agent, _REJECTION, msgs) == {"reasoning_content"}
    after = charges(msgs)

    assert after == charges(newest_only)
    assert all(b > 3 * a for b, a in zip(before, after))

    # The must-echo opt-in does not bring a rejected carrier back.
    agent._reasoning_echo_flag = True
    assert agent._reasoning_replay_route() == (False, frozenset())
    assert charges(msgs) == after


class _RouteOwner:
    """A route owner no other code holds a strong reference to, so the reader's
    weakref really dies when the test drops it."""

    def __init__(self):
        self.api_mode = "chat_completions"
        self.provider = "fireworks"
        self.model = "test/model"
        self.base_url = "https://api.fireworks.ai/inference/v1"
        self.session_id = None


def test_a_stock_compressor_charges_in_full_once_its_agent_is_gone():
    from agent.context_engine.host import stale_thinking_reader

    owner = _RouteOwner()
    compressor = ContextCompressor(
        model="m", provider="fireworks", api_mode="chat_completions",
        quiet_mode=True, config_context_length=200_000)
    compressor.bind_stale_thinking_reader(stale_thinking_reader(owner))
    assert compressor._stale_thinking_on_wire() is True
    record_reasoning_field_rejection(owner, _REJECTION, _reasoning_heavy_session())
    assert compressor._stale_thinking_on_wire() is False
    del owner
    gc.collect()
    assert compressor._stale_thinking_on_wire() is True


def test_a_failing_reader_charges_in_full():
    compressor = ContextCompressor(
        model="m", provider="mistral", api_mode="codex_responses", quiet_mode=True, config_context_length=200_000)
    assert compressor._stale_thinking_on_wire() is False

    def broken():
        raise RuntimeError("no route facts")

    compressor.bind_stale_thinking_reader(broken)
    assert compressor._stale_thinking_on_wire() is True


class TestReasoningDoubleCount:
    """``reasoning`` and ``reasoning_content`` carrying the same text must be
    charged once — the wire ships at most one of them."""

    def test_trigger_counts_identical_pair_once(self):
        base = [{"role": "assistant", "content": "x"}]
        rc_only = [{"role": "assistant", "content": "x",
                    "reasoning_content": "y" * 4000}]
        both = [{"role": "assistant", "content": "x",
                 "reasoning": "y" * 4000, "reasoning_content": "y" * 4000}]
        e0 = estimate_messages_tokens_rough(base)
        e1 = estimate_messages_tokens_rough(rc_only)
        e2 = estimate_messages_tokens_rough(both)
        # Adding a duplicate `reasoning` key must not (materially) grow the
        # estimate: the increment over rc_only stays far below a second copy.
        assert (e2 - e0) < 1.5 * (e1 - e0)

    def test_walk_counts_identical_pair_once(self):
        base = {"role": "assistant", "content": "x"}
        rc_only = {"role": "assistant", "content": "x",
                   "reasoning_content": "y" * 4000}
        both = {"role": "assistant", "content": "x",
                "reasoning": "y" * 4000, "reasoning_content": "y" * 4000}
        w0 = _estimate_msg_budget_tokens(base, charge_stale_thinking=True)
        w1 = _estimate_msg_budget_tokens(rc_only, charge_stale_thinking=True)
        w2 = _estimate_msg_budget_tokens(both, charge_stale_thinking=True)
        assert (w2 - w0) < 1.5 * (w1 - w0)

    def test_reasoning_alone_still_charged(self):
        """No reasoning_content to displace it → `reasoning` is the
        promotion proxy and must stay counted."""
        base = [{"role": "assistant", "content": "x"}]
        r_only = [{"role": "assistant", "content": "x",
                   "reasoning": "y" * 4000}]
        assert (
            estimate_messages_tokens_rough(r_only)
            > estimate_messages_tokens_rough(base) + 500
        )
        w_base = _estimate_msg_budget_tokens(
            {"role": "assistant", "content": "x"}, charge_stale_thinking=True
        )
        w_r = _estimate_msg_budget_tokens(
            {"role": "assistant", "content": "x", "reasoning": "y" * 4000},
            charge_stale_thinking=True,
        )
        assert w_r > w_base + 500

    def test_pad_reasoning_content_does_not_displace(self):
        """A one-space echo pad is not real content; `reasoning` still
        carries the chargeable text."""
        msg = {"role": "assistant", "content": "x",
               "reasoning": "y" * 4000, "reasoning_content": " "}
        w = _estimate_msg_budget_tokens(msg, charge_stale_thinking=True)
        w_base = _estimate_msg_budget_tokens(
            {"role": "assistant", "content": "x", "reasoning_content": " "},
            charge_stale_thinking=True,
        )
        assert w > w_base + 500

class TestNoProgressDeadLoopBreaker:
    """A fired compaction that returns the transcript unchanged must arm the
    structural backoff so it cannot re-fire (and re-summarize) every turn."""

    def test_no_progress_arms_structural_backoff(self):
        import time

        cc = ContextCompressor(
            model="deepseek-v4-flash",
            provider="deepseek",
            api_mode="codex_responses",
            quiet_mode=True,
            config_context_length=200_000,
        )
        assert cc._structural_no_op_backoff_until <= time.monotonic()
        cc._record_structural_no_op("compaction returned unchanged")
        assert cc._structural_no_op_backoff_until > time.monotonic()
        # Over-threshold but blocked: no second aux summarization this turn.
        over = cc.threshold_tokens + 1
        assert cc.should_compress(over) is False
        reason = cc._compression_block_reason() or ""
        assert reason.startswith("structural_backoff")
