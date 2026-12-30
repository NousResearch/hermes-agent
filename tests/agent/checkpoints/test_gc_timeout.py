import pytest


@pytest.mark.parametrize(
    "section, expected",
    [({}, 90), ({"gc_timeout_s": 600}, 600), (True, 90), ({"gc_timeout_s": False}, 90), ({"gc_timeout_s": 0}, 90)],
)
def test_checkpoint_gc_timeout_only_applies_to_gc(tmp_path, monkeypatch, section, expected):
    from unittest.mock import Mock
    from agent.checkpoints.pruning import Pruner

    monkeypatch.setattr("hermes_cli.config.load_config_readonly",
                        lambda: {"checkpoints": section})
    run_git = Mock(return_value=(True, "", ""))
    pruner = Pruner(run_git, tmp_path, str(tmp_path), 30, lambda path: 0, "refs/heads/")
    pruner.reclaim()
    expire, repack = run_git.call_args_list
    assert expire.args[0][:2] == ["reflog", "expire"]
    assert "timeout" not in expire.kwargs
    assert repack.args[0][0] == "gc"
    assert repack.kwargs["timeout"] == expected
