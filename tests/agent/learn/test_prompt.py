"""Proposal-mode /learn prompts (agent/learn/prompt.py), reached through the real /learn entry points."""

from agent.learn_prompt import build_learn_prompt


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
