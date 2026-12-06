"""Regression for #161421: show the configured compression tail policy."""

import pytest

from hermes_cli.config_show import show_config


@pytest.mark.parametrize(
    ("configured_mode", "expected_mode"),
    [
        (None, "lean"),
        ("lean", "lean"),
        ("legacy", "legacy"),
        (" LEGACY ", "legacy"),
        ("unknown", "lean"),
    ],
)
def test_config_show_reports_compression_tail_policy(
    configured_mode, expected_mode, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "no-managed-policy"))
    config = "compression:\n  enabled: true\n  target_ratio: 0.35\n"
    if configured_mode is not None:
        config += f'  tail_mode: "{configured_mode}"\n'
    (tmp_path / "config.yaml").write_text(config, encoding="utf-8")

    show_config()

    output = capsys.readouterr().out
    if expected_mode == "legacy":
        assert "Target ratio: 35% of threshold preserved" in output
    else:
        # lean never sizes the tail from target_ratio; it only sets the re-compaction floor.
        assert "Target ratio: 35% of threshold (re-compaction floor, not tail size)" in output
        assert "of threshold preserved" not in output
    assert f"Tail mode:    {expected_mode}" in output
