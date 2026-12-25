"""A cron job's pinned reasoning_effort must survive a mid-run provider fallback.

``cron/scheduler.py::_resolve_job_reasoning_config`` documents the per-job pin as
model-independent and as governing an auth/fallback swap. It did not: the production fallback
callsite (``agent/route_binding.py::bind_route_entry``) calls
``_reresolve_fallback_reasoning_config`` unconditionally, and that helper replaced the pin with ``resolve_reasoning_config(load_config(),
agent.model)``. With a pin of ``medium`` and a global of ``max``, the run silently escalated
part-way through; with a pin of ``false`` it silently re-enabled thinking. A global that happens to
match the pin masks this, which is why it needs a test rather than an observation.

Two behaviour invariants, both through real objects:

1. the real ``_construct_cron_agent`` boundary stamps provenance from the real job store contract;
2. the fallback path (``_reresolve_unless_pinned`` around the real helper) honours it, and still re-resolves when it is
   absent or false.

No network, no agent turn, no config file: ``load_config`` is stubbed in-process so the contrast
between pin and global is explicit rather than dependent on this host's config.
"""

import pytest

from agent.chat_completion_helpers import _reresolve_fallback_reasoning_config as _reresolve_raw
from agent.route_binding import _reresolve_unless_pinned


def _reresolve_fallback_reasoning_config(agent):
    """The production fallback path: bind_route_entry's pin-aware re-resolve."""
    _reresolve_unless_pinned(agent, _reresolve_raw)
from cron.scheduler import (
    _construct_cron_agent,
    _CronAgentSetup,
    _job_pins_reasoning_effort,
    _resolve_job_reasoning_config,
)

# Global config that CONTRASTS with the pin in both directions the resolver can be steered:
# a higher global level AND a per-model override keyed on the FALLBACK model.
CONTRASTING_CFG = {
    "model": {"default": "primary-model"},
    "agent": {"reasoning_effort": "max", "reasoning_overrides": {"fallback-model": "xhigh"}},
}


class _FakeAgent:
    """Only what the helper touches. Constructed here so the helper runs against a real object."""

    def __init__(self, reasoning_config, model="fallback-model"):
        self.model = model
        self.reasoning_config = reasoning_config


@pytest.fixture()
def contrasting_config(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: CONTRASTING_CFG)
    return CONTRASTING_CFG


# ── invariant 1: the cron construction boundary stamps provenance ────────────────────────────

@pytest.mark.parametrize(
    "job, expect_pinned, expect_effort",
    [
        ({"id": "j", "reasoning_effort": "medium"}, True, "medium"),
        ({"id": "j", "reasoning_effort": False}, True, None),      # disabled IS a pin
        ({"id": "j"}, False, "max"),                               # unpinned -> global
        ({"id": "j", "reasoning_effort": "banana"}, False, "max"),  # bad pin degrades to config
    ],
    ids=["pinned-medium", "pinned-disabled", "unpinned", "unparseable-pin"],
)
def test_cron_construction_stamps_reasoning_provenance(job, expect_pinned, expect_effort):
    """Provenance must agree with what _resolve_job_reasoning_config actually returned."""
    resolved = _resolve_job_reasoning_config(job, CONTRASTING_CFG, "primary-model")
    assert resolved.get("effort") == expect_effort
    assert _job_pins_reasoning_effort(job) is expect_pinned

    captured = {}

    def FakeAIAgent(**kwargs):
        captured.update(kwargs)
        return _FakeAgent(kwargs["reasoning_config"], model="primary-model")

    setup = _CronAgentSetup(model="primary-model", runtime={}, reasoning_config=resolved)
    agent = _construct_cron_agent(
        FakeAIAgent, job, {}, setup, workdir=None, session_id="s", session_db=None,
    )

    assert agent._reasoning_config_pinned is expect_pinned
    # The resolved config still reaches the constructor unchanged — provenance is additive.
    assert captured["reasoning_config"] == resolved


# ── invariant 2: the real fallback helper honours provenance ─────────────────────────────────

def test_pinned_medium_survives_fallback_despite_global_max(contrasting_config):
    """The regression: pin medium, global max, per-model override xhigh on the fallback model."""
    agent = _FakeAgent({"enabled": True, "effort": "medium"})
    agent._reasoning_config_pinned = True

    _reresolve_fallback_reasoning_config(agent)

    assert agent.reasoning_config == {"enabled": True, "effort": "medium"}


def test_pinned_disabled_reasoning_is_not_re_enabled(contrasting_config):
    """``reasoning_effort: false`` on a job must not come back on mid-run."""
    agent = _FakeAgent({"enabled": False})
    agent._reasoning_config_pinned = True

    _reresolve_fallback_reasoning_config(agent)

    assert agent.reasoning_config.get("enabled") is False


@pytest.mark.parametrize(
    "set_flag", [False, None], ids=["flag-false", "flag-absent"],
)
def test_unpinned_agent_still_re_resolves_for_the_fallback_model(contrasting_config, set_flag):
    """Unpinned behaviour is unchanged — including an agent built before this change.

    The fallback model's per-model override must win, exactly as upstream intends.
    """
    agent = _FakeAgent({"enabled": True, "effort": "low"})
    if set_flag is not None:
        agent._reasoning_config_pinned = set_flag
    else:
        assert not hasattr(agent, "_reasoning_config_pinned")

    _reresolve_fallback_reasoning_config(agent)

    assert agent.reasoning_config == {"enabled": True, "effort": "xhigh"}


def test_pinned_flag_with_no_config_does_not_freeze_none(contrasting_config):
    """A True flag but no active config means nothing was pinned — re-resolve normally.

    Otherwise the provider default is silently locked in for the rest of the run.
    """
    agent = _FakeAgent(None)
    agent._reasoning_config_pinned = True

    _reresolve_fallback_reasoning_config(agent)

    assert agent.reasoning_config == {"enabled": True, "effort": "xhigh"}
