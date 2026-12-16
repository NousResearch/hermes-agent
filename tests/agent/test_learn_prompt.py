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


class TestProposalMode:
    def test_cli_learn_propose_queues_a_versioned_proposal_turn(self, monkeypatch):
        # Drive the real CLI /learn handler: the flag must reach the queued turn, not ride along as text.
        import queue
        import types

        import cli
        from hermes_cli.cli_commands_mixin import CLICommandsMixin
        monkeypatch.setattr(cli, "_cli_visible_print", lambda *_a: None)
        host = types.SimpleNamespace(_pending_input=queue.Queue())
        host._queue_prompt_turn = lambda *a: CLICommandsMixin._queue_prompt_turn(host, *a)
        CLICommandsMixin._handle_learn_command(host, "/learn --propose the test convention we just agreed on")
        prompt = host._pending_input.get_nowait()
        assert prompt.startswith("[/learn:propose] ")
        assert '"lessons"' in prompt and "When done, tell the user what you saved" not in prompt
        for request in ("--revise v1 change the test runner", "--revise\tfix the scope"):
            assert build_learn_prompt(request).startswith("[/learn:revise] ")
        assert build_learn_prompt("--propose\nreview this").startswith("[/learn:propose] ")
        assert build_learn_prompt("--approve v1").startswith("[/learn:propose] ")
        start = prompt.index("THE REQUEST:")
        request = prompt[start:prompt.index("\n\n", start)]
        assert "the test convention we just agreed on" in request and "--propose" not in request
        proposal = " ".join(prompt[prompt.index("PROPOSAL ONLY"):].split())
        assert "Do not change any file, skill or memory in this turn" in proposal
        assert "unified diff" in proposal and "Proposal v1" in proposal
        assert "only the user's /learn --approve of the current version saves it" in proposal


class TestLearnRegistryWiring:
    def test_learn_is_not_cli_only(self):
        from hermes_cli.commands import resolve_command

        cmd = resolve_command("learn")
        assert cmd is not None and cmd.name == "learn"
        assert not cmd.cli_only
