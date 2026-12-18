"""``hermes chat --worker ROUTE --dry-run`` previews the paired chat and exits before any chat exists."""
import pytest

CONFIG = """model:
  default: cloud-planner
  provider: openrouter
delegation:
  model: profile-default-worker
model_aliases:
  local-coder:
    model: qwen-local
    provider: custom
    base_url: http://127.0.0.1:18080/v1
"""


def test_dry_run_previews_the_pair_and_a_missing_worker_refuses(tmp_path, monkeypatch, capsys):
    from hermes_cli.main import cmd_chat, _light_chat_parser
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(CONFIG)
    monkeypatch.setenv("HERMES_HOME", str(home))

    parser = _light_chat_parser()
    with pytest.raises(SystemExit) as done:
        cmd_chat(parser.parse_args(["chat", "--cli", "--worker", "local-coder", "--dry-run"]))
    out = capsys.readouterr().out
    assert done.value.code == 0
    assert "Planner: cloud-planner via openrouter - cloud (metered)" in out
    assert "Worker (local-coder): qwen-local via custom at http://127.0.0.1:18080/v1 - local" in out
    assert "no chat was created" in out
    assert (home / "config.yaml").read_text() == CONFIG  # the profile's defaults are untouched

    with pytest.raises(SystemExit) as refused:
        cmd_chat(parser.parse_args(["chat", "--cli", "--worker", "not-installed", "--dry-run"]))
    assert refused.value.code == 2
    assert "no configured route named 'not-installed'" in capsys.readouterr().err
