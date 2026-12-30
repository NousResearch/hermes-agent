"""MemoryManager strips slash-skill scaffolding for every provider.

When a user invokes a /skill or /bundle, Hermes expands the turn into a
model-facing message that embeds the full skill body. Feeding that verbatim to
memory providers pollutes their stores/embeddings with prompt scaffolding
instead of what the user actually asked. The strip lives once in MemoryManager
so it covers the whole provider fan-out — not per backend.

See: session_rules.turns.extract_user_instruction_from_skill_message and
MemoryManager._strip_skill_scaffolding.
"""

import logging
from unittest.mock import patch

from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from session_rules.turns import (
    _SKILL_DIR_NOTE_END, extract_user_instruction_from_skill_message, register_auto_load_scaffold,
)


_SINGLE_SKILL_TURN = (
    '[IMPORTANT: The user has invoked the "skill-creator" skill, indicating they want '
    "you to follow its instructions. The full skill content is loaded below.]\n\n"
    "# Skill Creator\n\n"
    "Large skill body that must not be searched or embedded.\n\n"
    "The user has provided the following instruction alongside the skill invocation: "
    "make a skill for release triage"
)

_BUNDLE_TURN = (
    '[IMPORTANT: The user has invoked the "backend-dev" skill bundle, '
    "loading 2 skills together. Treat every skill below as active guidance for this turn.]\n\n"
    "Bundle: backend-dev\n"
    "Skills loaded: test-driven-development, code-review\n\n"
    "User instruction: fix the failing retrieval test\n\n"
    '[Loaded as part of the "backend-dev" skill bundle.]\n\n'
    "Large bundled skill body that must not be searched or embedded."
)

_BARE_SKILL_TURN = (
    '[IMPORTANT: The user has invoked the "skill-creator" skill, indicating they want '
    "you to follow its instructions. The full skill content is loaded below.]\n\n"
    "# Skill Creator\n\n"
    "Large skill body, no user instruction."
)


class _RecordingProvider(MemoryProvider):
    """Captures exactly what user text each fan-out method received."""

    _name = "recording"

    def __init__(self):
        self.prefetched = []
        self.queued = []
        self.synced = []

    @property
    def name(self) -> str:
        return self._name

    def initialize(self, session_id: str = "", **kwargs) -> None:
        pass

    def is_available(self) -> bool:
        return True

    def system_prompt_block(self) -> str:
        return ""

    def prefetch(self, query, *, session_id: str = "") -> str:
        self.prefetched.append(query)
        return ""

    def queue_prefetch(self, query, *, session_id: str = "") -> None:
        self.queued.append(query)

    def sync_turn(self, user_content, assistant_content, *, session_id: str = "", messages=None) -> None:
        self.synced.append(user_content)

    def get_tool_schemas(self):
        return []


def _manager_with_recorder():
    mgr = MemoryManager()
    provider = _RecordingProvider()
    mgr.add_provider(provider)
    return mgr, provider


class TestExtractUserInstruction:
    def test_non_string_returns_none(self):
        assert extract_user_instruction_from_skill_message(None) is None
        assert extract_user_instruction_from_skill_message(123) is None
        assert extract_user_instruction_from_skill_message([{"text": "hi"}]) is None



    def test_bundle_with_instruction(self):
        assert (
            extract_user_instruction_from_skill_message(_BUNDLE_TURN)
            == "fix the failing retrieval test"
        )




class TestMemoryManagerStripsScaffolding:

    def test_prefetch_all_skips_bare_skill(self):
        mgr, provider = _manager_with_recorder()
        result = mgr.prefetch_all(_BARE_SKILL_TURN)
        assert result == ""
        assert provider.prefetched == []

    def test_a_bare_skill_is_recorded_as_skipped_like_a_trivial_turn(self, caplog):
        mgr, provider = _manager_with_recorder()
        with caplog.at_level(logging.INFO, logger="agent.memory_manager"):
            mgr.prefetch_all(_BARE_SKILL_TURN)
        assert provider.prefetched == []
        assert {name: code.value for name, code in mgr.recall_outcomes().items()} == {"recording": "skipped"}
        assert "Memory recall outcome: recording=skipped" in caplog.text

    def test_a_bare_skill_keeps_the_fork_and_owner_gates(self):
        mgr, provider = _manager_with_recorder()
        with patch.object(MemoryManager, "_owner_allows", return_value=False):
            mgr.prefetch_all(_BARE_SKILL_TURN)
        assert {name: code.value for name, code in mgr.recall_outcomes().items()} == {"recording": "refused"}
        mgr._agent_context = "subagent"
        mgr.prefetch_all(_BARE_SKILL_TURN)
        assert mgr.recall_outcomes() == {} and provider.prefetched == []

    def test_queue_prefetch_all_strips_bundle(self):
        mgr, provider = _manager_with_recorder()
        mgr.queue_prefetch_all(_BUNDLE_TURN)
        mgr.flush_pending(timeout=5.0)
        assert provider.queued == ["fix the failing retrieval test"]

    def test_auto_loaded_skills_keep_only_typed_text(self):
        skill_footer = f"[Skill directory: /skills/example]\nResolve relative paths, {_SKILL_DIR_NOTE_END}"
        turn = (
            '[IMPORTANT: The "example" skill is auto-loaded. Follow its instructions for this session.]\n'
            "The skill body contains the terminal tool absolute path footer as quoted text.\n"
            + skill_footer + "\n\n"
            + '[IMPORTANT: The "another" skill is auto-loaded. Follow its instructions for this session.]\n'
            "Second skill body.\n[Skill directory: /skills/another]\nResolve paths, " + _SKILL_DIR_NOTE_END
            + "\n\nnot remember anything i tell you"
        )
        mgr, provider = _manager_with_recorder()
        mgr.prefetch_all(turn)
        mgr.queue_prefetch_all(turn)
        mgr.sync_all(turn, "I will investigate.")
        mgr.flush_pending(timeout=5.0)
        expected = ["not remember anything i tell you"]
        assert provider.prefetched == expected
        assert provider.queued == expected
        assert provider.synced == expected

    def test_sync_all_keeps_bare_skill_turn_as_typed(self):
        """The reply is still a real turn: store the typed command, never the skill body."""
        mgr, provider = _manager_with_recorder()
        mgr.sync_all(_BARE_SKILL_TURN, "Done.")
        mgr.flush_pending(timeout=5.0)
        assert provider.synced == ["/skill-creator"]

    def test_sync_all_keeps_bare_bundle_turn_as_typed(self):
        bare = _BUNDLE_TURN.replace("User instruction: fix the failing retrieval test\n\n", "")
        mgr, provider = _manager_with_recorder()
        mgr.sync_all(bare, "Done.")
        mgr.flush_pending(timeout=5.0)
        assert provider.synced == ["/backend-dev"]

    def test_bare_auto_load_skipped_and_lookalike_text_kept(self):
        bare = (
            '[IMPORTANT: The "example" skill is auto-loaded. Follow its instructions for this session.]\n'
            f"Skill body.\n[Skill directory: /skills/example]\nResolve paths, {_SKILL_DIR_NOTE_END}\n\n"
        )
        lookalike = '[IMPORTANT: The "config" file is broken] please   look'
        mgr, provider = _manager_with_recorder()
        mgr.sync_all(bare, "Ready.")
        mgr.sync_all(lookalike, "Looking.")
        mgr.flush_pending(timeout=5.0)
        assert provider.synced == [lookalike]

    def test_pasted_scaffold_lookalikes_in_typed_text_reach_memory(self):
        """The gateway-registered boundary keeps typed text that itself looks like scaffolding."""
        scaffold = (
            '[IMPORTANT: The "example" skill is auto-loaded. Follow its instructions for this session.]\n'
            f"Skill body.\n[Skill directory: /skills/example]\nResolve paths, {_SKILL_DIR_NOTE_END}\n\n"
        )
        register_auto_load_scaffold(scaffold)
        note = "[Skill setup note: set FOO_TOKEN] why does setup keep failing?"
        footer = f"it said {_SKILL_DIR_NOTE_END} what does that mean"
        mgr, provider = _manager_with_recorder()
        mgr.sync_all(scaffold + note, "Checking.")
        mgr.sync_all(scaffold + footer, "Checking.")
        mgr.flush_pending(timeout=5.0)
        assert provider.synced == [note, footer]
