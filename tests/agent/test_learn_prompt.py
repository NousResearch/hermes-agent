"""Tests for /learn — open-ended skill distillation.

Covers the shared prompt builder (agent.learn_prompt.build_learn_prompt) and
the slash-command registry wiring. /learn has no engine and no model tool: it
builds a standards-guided prompt that the live agent runs as a normal turn, so
these are the load-bearing behavior contracts.
"""

import re

from agent.learn_prompt import build_learn_prompt


class TestBuildLearnPrompt:
    def test_embeds_the_user_request_verbatim(self):
        req = "the REST client in ~/projects/acme-sdk, focus on auth"
        prompt = build_learn_prompt(req)
        assert req in prompt


def _author_rule(prompt: str) -> str:
    """The author-rule bullet of the standards block, up to the next bullet."""
    start = prompt.index("- author:")
    return prompt[start:prompt.index("\n- platforms:", start)]


class TestAuthorRuleHint:
    def test_the_hint_the_author_rule_quotes_is_one_the_builder_emits(self, tmp_path, monkeypatch):
        """The rule's example points at a hint line the environment block really produces.

        A username can leak through a probed identity, so the rule names where it shows up. An
        example naming a hint the builder never emits (the removed ``user=`` line) teaches the
        model to look for something that is not there.
        """
        from agent import prompt_builder as pb

        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        monkeypatch.setenv("TERMINAL_ENV", "local")
        monkeypatch.delenv("HERMES_ENVIRONMENT_HINT", raising=False)

        rule = _author_rule(build_learn_prompt("anything"))
        hints = pb.build_environment_hints()

        quoted_labels = [" ".join(span.split()) for span in re.findall(r"`([^`]+)`", rule) if " " in span]
        assert quoted_labels, "the author rule names no environment hint label"
        assert [label for label in quoted_labels if label not in hints] == []
        assert "user=" not in rule


class TestLearnRegistryWiring:
    def test_learn_is_not_cli_only(self):
        from hermes_cli.commands import resolve_command

        cmd = resolve_command("learn")
        assert cmd is not None and cmd.name == "learn"
        assert not cmd.cli_only
