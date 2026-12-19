"""Tests for /learn — open-ended skill distillation.

Covers the shared prompt builder (agent.learn_prompt.build_learn_prompt) and
the slash-command registry wiring. /learn has no engine and no model tool: it
builds a standards-guided prompt that the live agent runs as a normal turn, so
these are the load-bearing behavior contracts.
"""

from agent.learn_prompt import build_learn_prompt


class TestBuildLearnPrompt:
    def test_embeds_the_user_request_verbatim(self):
        req = "the REST client in ~/projects/acme-sdk, focus on auth"
        prompt = build_learn_prompt(req)
        assert req in prompt

    def test_every_lesson_gets_a_destination_with_evidence_before_any_write(self):
        # A correction can be a repo convention, a reusable setup, a personal fact or a one-off;
        # /learn used to force all of them into a skill.
        prompt = " ".join(build_learn_prompt("we always run the tests with scripts/run_tests.sh here").split())
        for destination in ("PROJECT RULE", "SKILL", "MEMORY", "NOTHING"):
            assert f"- {destination}" in prompt
        table = prompt[prompt.index("lesson table"):]
        assert all(field in table for field in ("evidence excerpt", "reason", "proposed destination", "overlap"))
        assert "Personal facts never go into a shared file" in prompt
        assert "PROPOSAL ONLY" not in prompt


class TestLearnRegistryWiring:
    def test_learn_is_not_cli_only(self):
        from hermes_cli.commands import resolve_command

        cmd = resolve_command("learn")
        assert cmd is not None and cmd.name == "learn"
        assert not cmd.cli_only
