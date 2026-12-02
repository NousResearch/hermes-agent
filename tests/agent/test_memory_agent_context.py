"""Regression for #80646: the ``agent_context`` handed to memory providers follows the platform
(``cron`` / ``subagent`` skip writes per the ``MemoryProvider.initialize`` contract) instead of a
hardcoded ``"primary"`` that let cron turns land in stores configured to skip them.
"""

from types import SimpleNamespace

import pytest

from agent.agent_init import _GATEWAY_IDENTITY_PARAMS, _memory_provider_init_kwargs


def _fake_agent():
    """The attribute surface ``_memory_provider_init_kwargs`` reads."""
    return SimpleNamespace(
        session_id="sess-80646", _session_db=None, _emit_warning=None, _emit_status=None,
        session_cwd=None, **{f"_{name}": None for name in _GATEWAY_IDENTITY_PARAMS},
    )


@pytest.fixture(autouse=True)
def _no_single_query_marker(monkeypatch):
    """The suite may run inside a ``chat -q``; the marker it would inherit decides ``automation``."""
    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)
    monkeypatch.delenv("HERMES_SESSION_SOURCE", raising=False)


@pytest.mark.parametrize(
    ("platform", "expected"),
    [("cron", "cron"), ("subagent", "subagent"), ("telegram", "primary"), (None, "primary"),
     ("webhook", "automation")],
)
def test_agent_context_follows_the_platform(platform, expected):
    assert _memory_provider_init_kwargs(_fake_agent(), platform)["agent_context"] == expected


def _context_under(tmp_path, source, *, finite=None):
    """The label a gateway-owned session gets: its frozen launch policy, plus the turn's finite flag when bound."""
    from dataclasses import replace

    from gateway.session_finite import finite_turn_scope
    from gateway.session_policy import build_policy, policy_scope

    # ``kanban`` and ``a2a`` are not creation surfaces: the board's worker and the A2A forwarder mint a CLI
    # policy carrying that source (gateway.session_a2a.build_forward_policy).
    base = "cli" if source in ("kanban", "a2a") else source
    policy = build_policy({"source": base, "cwd": str(tmp_path), "model": "m"}, {})
    policy = replace(policy, source=source)
    with policy_scope(policy):
        if finite is None:
            return _memory_provider_init_kwargs(_fake_agent(), "cli")["agent_context"]
        with finite_turn_scope(finite):
            return _memory_provider_init_kwargs(_fake_agent(), "cli")["agent_context"]


@pytest.mark.parametrize(("source", "expected"), [
    ("oneshot", "automation"), ("tool", "automation"), ("kanban", "automation"), ("a2a", "automation"),
    ("cli", "primary"), ("gui", "primary"),
])
def test_a_session_nobody_types_is_automation(tmp_path, source, expected):
    """A script's ``hermes chat -q`` the daemon runs, a third-party launch and a board worker: their prompts are
    not the user's words. Before, every one of them reached the provider as ``primary``."""
    assert _context_under(tmp_path, source) == expected


def test_the_label_does_not_copy_the_turn_it_was_built_in(tmp_path):
    """The gateway keeps one agent per session across turns, so an agent first built for a ``-c -q`` turn on a
    person's conversation must not carry that turn into the person's next ones: the per-turn gate decides it."""
    assert _context_under(tmp_path, "cli", finite=True) == "primary"


def test_a_standalone_one_shot_reads_the_single_query_marker(monkeypatch):
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    assert _memory_provider_init_kwargs(_fake_agent(), "cli")["agent_context"] == "automation"
    assert _memory_provider_init_kwargs(_fake_agent(), "cron")["agent_context"] == "cron"


class _Store:
    def __init__(self, rows, answered=()):
        self.rows, self.answered = rows, set(answered)

    def get_session_list_row(self, session_id):
        return self.rows.get(session_id)

    def latest_message_row_id(self, session_id, *, role="user", require_text=True):
        return 7 if role == "assistant" and session_id in self.answered else None

    def get_session_title(self, session_id):
        return None


@pytest.mark.parametrize(
    ("rows", "answered", "expected"),
    [
        ({"sess-80646": {"message_count": 12}}, {"sess-80646"}, (True, 12)),  # continuing a stored transcript
        ({"sess-80646": {"message_count": 1}}, (), (False, 1)),   # TUI stored the prompt being submitted
        ({"sess-80646": {"message_count": 0}}, (), (False, 0)),   # row created, nothing said yet
        ({}, (), (False, 0)),                                     # new session id (subagent, cron run)
    ],
)
def test_initialize_is_told_whether_it_continues_a_stored_session(rows, answered, expected):
    agent = _fake_agent()
    agent._session_db = _Store(rows, answered)
    kwargs = _memory_provider_init_kwargs(agent, "telegram")
    assert (kwargs["resumed"], kwargs["message_count"]) == expected


def test_no_session_store_reads_as_a_new_session():
    kwargs = _memory_provider_init_kwargs(_fake_agent(), "cli")
    assert (kwargs["resumed"], kwargs["message_count"]) == (False, 0)
