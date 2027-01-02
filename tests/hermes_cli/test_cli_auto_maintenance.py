"""Guard the classic CLI maintenance boundary against accidental zero-day pruning."""

from unittest.mock import Mock

import pytest

from hermes_cli.cli_auto_maintenance import _run_state_db_auto_maintenance


@pytest.mark.parametrize("value", ["0.5", "false", "0"])
def test_only_explicit_zero_requests_immediate_pruning(tmp_path, monkeypatch, caplog, value):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        f"sessions:\n  auto_prune: true\n  retention_days: {value}\n", encoding="utf-8",
    )
    session_db = Mock()
    _run_state_db_auto_maintenance(session_db)

    prune = session_db.maybe_auto_prune_and_vacuum
    if value == "0":
        prune.assert_called_once()
        assert prune.call_args.kwargs["retention_days"] == 0
    else:
        prune.assert_not_called()
        assert "sessions.retention_days" in caplog.text
