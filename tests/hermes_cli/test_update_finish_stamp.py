"""Historical takeover publishes source identity before restarting runtimes."""

from hermes_cli.update_finish import finish_update


def test_successful_historical_completion_stamps_before_restart(tmp_path, monkeypatch):
    from hermes_cli import source_stamp
    from hermes_cli import update_cmd

    events = []
    monkeypatch.setattr(update_cmd, "_run_post_update_maintenance", lambda **kwargs: True)
    monkeypatch.setattr(
        source_stamp, "write_source_stamp", lambda root: events.append(("stamp", root)),
    )
    monkeypatch.setattr(
        update_cmd, "_restart_gateway_fleet_after_update",
        lambda plan, gateway_mode: events.append(("restart", plan)) or object(),
    )
    monkeypatch.setattr(
        update_cmd, "_resume_windows_gateways_and_merge_outcome", lambda *args: None,
    )
    monkeypatch.setattr(update_cmd, "_verify_fleet_after_update", lambda *args, **kwargs: None)

    finish_update(
        root=tmp_path,
        assume_yes=True,
        gateway_mode=False,
        pre_update_snapshot_id=None,
        had_desktop_app_before_update=False,
        pre_update_version=None,
        plan=None,
        windows_resume=None,
    )

    assert events == [("stamp", tmp_path), ("restart", None)]


def test_forced_update_passes_force_to_the_fleet_restart(tmp_path, monkeypatch):
    """``hermes update --force`` carries the token's force flag into the post-update restart
    (the completion child has no in-process pause token of its own)."""
    from hermes_cli import source_stamp
    from hermes_cli import update_cmd

    seen = []
    monkeypatch.setattr(update_cmd, "_run_post_update_maintenance", lambda **kwargs: True)
    monkeypatch.setattr(source_stamp, "write_source_stamp", lambda root: None)
    monkeypatch.setattr(
        update_cmd, "_restart_gateway_fleet_after_update",
        lambda plan, gateway_mode, **kw: seen.append((plan, gateway_mode, kw)) or object(),
    )
    monkeypatch.setattr(update_cmd, "_resume_windows_gateways_and_merge_outcome", lambda *args: None)
    monkeypatch.setattr(update_cmd, "_verify_fleet_after_update", lambda *args, **kwargs: None)

    finish_update(
        root=tmp_path, assume_yes=True, gateway_mode=False, pre_update_snapshot_id=None,
        had_desktop_app_before_update=False, pre_update_version=None, plan=None,
        windows_resume={"force": True},
    )

    assert seen == [(None, False, {"force": True})]
