"""Tests for saved loop files — ``/loop save <name>`` · ``/loop list`` · ``/loop load <name>``."""

from __future__ import annotations

import pytest

ROUTE = {"platform": "telegram", "chat_id": "-9", "chat_type": "group"}


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    from pathlib import Path

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))

    from hermes_cli import goals

    cache = getattr(goals, "_DB_CACHE", None)
    if cache is None:
        from hermes_cli.goals import manager as goals_manager

        cache = goals_manager._DB_CACHE
    cache.clear()
    yield home
    cache.clear()


def _mgr(session_id="files-s"):
    from hermes_cli.loops import LoopManager

    return LoopManager(session_id=session_id)


class TestSave:
    def test_save_writes_a_loop_file(self, hermes_home):
        from hermes_cli.loops import _loops_dir, dispatch_loop_command

        mgr = _mgr()
        mgr.set("check the deploy", interval_seconds=1800, grace=900)
        out = dispatch_loop_command(mgr, "save deploy")
        assert "Saved loop file deploy.md" in out["output"]
        path = _loops_dir() / "deploy.md"
        assert path.exists()
        text = path.read_text(encoding="utf-8")
        assert "interval: 30m" in text and "grace: 15m" in text and "---" in text
        assert text.rstrip().endswith("check the deploy")

    def test_saving_over_an_existing_name_needs_force(self, hermes_home):
        from hermes_cli.loops import _loops_dir, dispatch_loop_command

        mgr = _mgr()
        mgr.set("check the deploy", interval_seconds=1800)
        dispatch_loop_command(mgr, "save deploy")
        mgr.set("other thing", interval_seconds=300)
        refused = dispatch_loop_command(mgr, "save deploy")
        assert "already exists" in refused["output"] and "--force" in refused["output"]
        replaced = dispatch_loop_command(mgr, "save --force deploy")
        assert "Replaced loop file deploy.md" in replaced["output"]
        assert "other thing" in (_loops_dir() / "deploy.md").read_text(encoding="utf-8")
        assert len(list(_loops_dir().glob("deploy*"))) == 1

    def test_no_loop_to_save(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        out = dispatch_loop_command(_mgr("empty"), "save deploy")
        assert "No loop to save" in out["output"]

    @pytest.mark.parametrize("name", ["../evil", "a/b"])
    def test_bad_name_is_refused(self, hermes_home, name):
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr()
        mgr.set("check the deploy", interval_seconds=1800)
        out = dispatch_loop_command(mgr, f"save {name}")
        assert "not a usable loop-file name" in out["output"]


class TestLoad:
    def test_load_starts_a_live_file_loop(self, hermes_home):
        from hermes_cli.heartbeat import load_orders
        from hermes_cli.loops import _loops_dir, dispatch_loop_command

        _loops_dir().mkdir(parents=True, exist_ok=True)
        (_loops_dir() / "deploy.md").write_text(
            "interval: 30m\ngrace: 15m\n---\ncheck the deploy\n", encoding="utf-8"
        )
        mgr = _mgr()
        out = dispatch_loop_command(mgr, "load deploy", route=ROUTE)
        assert out["created"] is True
        state = mgr.state
        assert state.prompt.startswith("file:") and state.prompt.endswith("loops/deploy.md")
        assert state.interval_seconds == 1800 and state.grace_seconds == 900

        dormant, orders = load_orders(state.prompt)
        assert not dormant and orders.strip() == "check the deploy"

    def test_load_with_md_extension(self, hermes_home):
        from hermes_cli.loops import _loops_dir, dispatch_loop_command

        _loops_dir().mkdir(parents=True, exist_ok=True)
        (_loops_dir() / "deploy.md").write_text("interval: 10m\n---\norders\n", encoding="utf-8")
        out = dispatch_loop_command(_mgr(), "load deploy.md")
        assert out["created"] is True

    def test_live_false_freezes_the_text(self, hermes_home):
        from hermes_cli.loops import _loops_dir, dispatch_loop_command

        _loops_dir().mkdir(parents=True, exist_ok=True)
        (_loops_dir() / "static.md").write_text(
            "interval: 10m\nlive: false\n---\nfrozen orders here\n", encoding="utf-8"
        )
        mgr = _mgr()
        dispatch_loop_command(mgr, "load static")
        assert mgr.state.prompt == "frozen orders here" and mgr.state.interval_seconds == 600

    def test_orders_pointer(self, hermes_home, tmp_path):
        from hermes_cli.heartbeat import load_orders
        from hermes_cli.loops import _loops_dir, dispatch_loop_command

        orders = tmp_path / "orders.md"
        orders.write_text("external orders\n", encoding="utf-8")
        _loops_dir().mkdir(parents=True, exist_ok=True)
        (_loops_dir() / "ext.md").write_text(
            f"interval: 1h\norders: {orders}\n---\n", encoding="utf-8"
        )
        mgr = _mgr()
        out = dispatch_loop_command(mgr, "load ext")
        assert out["created"] is True and mgr.state.prompt == f"file:{orders}"
        assert load_orders(mgr.state.prompt)[1].strip() == "external orders"

    def test_missing_orders_pointer_fails_loudly(self, hermes_home, tmp_path):
        from hermes_cli.loops import _loops_dir, dispatch_loop_command

        _loops_dir().mkdir(parents=True, exist_ok=True)
        (_loops_dir() / "ext2.md").write_text(
            f"interval: 1h\norders: {tmp_path / 'nope.md'}\n---\n", encoding="utf-8"
        )
        out = dispatch_loop_command(_mgr(), "load ext2")
        assert "does not exist" in out["output"]

    @pytest.mark.parametrize("name", ["nope", "../evil"])
    def test_unknown_name_is_a_message(self, hermes_home, name):
        from hermes_cli.loops import dispatch_loop_command

        out = dispatch_loop_command(_mgr(), f"load {name}")
        assert "No saved loop" in out["output"]


class TestList:
    def test_empty_listing(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        out = dispatch_loop_command(_mgr(), "list")
        assert "No saved loops" in out["output"]

    def test_lists_saved_loops_with_cadence(self, hermes_home):
        from hermes_cli.loops import _loops_dir, dispatch_loop_command

        _loops_dir().mkdir(parents=True, exist_ok=True)
        (_loops_dir() / "deploy.md").write_text(
            "interval: 30m\n---\ncheck the deploy\n", encoding="utf-8"
        )
        (_loops_dir() / "static.md").write_text(
            "interval: 10m\nlive: false\n---\nfrozen orders here\n", encoding="utf-8"
        )
        out = dispatch_loop_command(_mgr(), "list")
        assert "deploy.md" in out["output"] and "every 30m" in out["output"]
        assert "static.md" in out["output"]


class TestBrokenFiles:
    def test_bad_interval_is_named_not_loaded(self, hermes_home):
        from hermes_cli.loops import _loops_dir, dispatch_loop_command

        _loops_dir().mkdir(parents=True, exist_ok=True)
        (_loops_dir() / "broken.md").write_text("interval: banana\n---\nrun the thing\n", encoding="utf-8")
        out = dispatch_loop_command(_mgr(), "load broken")
        assert "is broken" in out["output"] and "interval" in out["output"]
        assert "banana" in out["output"]

    def test_a_broken_load_leaves_the_running_loop_alone(self, hermes_home):
        from hermes_cli.loops import _loops_dir, dispatch_loop_command

        _loops_dir().mkdir(parents=True, exist_ok=True)
        (_loops_dir() / "broken.md").write_text("interval: banana\n---\nrun\n", encoding="utf-8")
        mgr = _mgr()
        mgr.set("keep me", interval_seconds=600)
        out = dispatch_loop_command(mgr, "load broken")
        assert "is broken" in out["output"]
        assert mgr.state.prompt == "keep me" and mgr.state.status == "active"

    def test_a_plain_orders_file_with_a_markdown_rule_is_read_whole(self, hermes_home):
        from hermes_cli.heartbeat import load_orders
        from hermes_cli.loops import _loops_dir, dispatch_loop_command

        _loops_dir().mkdir(parents=True, exist_ok=True)
        orders = "# Standing orders\n\n---\n\nRotate the logs and prune old sessions."
        (_loops_dir() / "notes.md").write_text(orders, encoding="utf-8")
        mgr = _mgr()
        out = dispatch_loop_command(mgr, "load notes")
        assert out["created"] is True
        dormant, text = load_orders(mgr.state.prompt)
        assert not dormant and text.strip() == orders


class TestLoadOverrides:
    def _file(self, text="interval: 30m\n---\ncheck the deploy\n"):
        from hermes_cli.loops import _loops_dir

        _loops_dir().mkdir(parents=True, exist_ok=True)
        path = _loops_dir() / "deploy.md"
        path.write_text(text, encoding="utf-8")
        return path

    def test_flags_override_the_header_for_this_start_only(self, hermes_home):
        import time

        from hermes_cli.loops import dispatch_loop_command

        path = self._file()
        before = path.read_text(encoding="utf-8")
        mgr = _mgr()
        out = dispatch_loop_command(mgr, "load deploy --delay 30m")
        assert out["created"] is True
        assert mgr.state.interval_seconds == 1800
        assert abs((mgr.state.next_due_at - time.time()) - 1800) < 3
        assert path.read_text(encoding="utf-8") == before  # the file is never rewritten by a load

    def test_a_leading_interval_overrides_the_cadence(self, hermes_home):
        import time

        from hermes_cli.loops import dispatch_loop_command

        self._file()
        mgr = _mgr()
        out = dispatch_loop_command(mgr, "15m load deploy --delay 30m")
        assert out["created"] is True
        assert mgr.state.interval_seconds == 900
        assert abs((mgr.state.next_due_at - time.time()) - 1800) < 3

    def test_a_prompt_starting_with_load_is_still_a_loop(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr()
        out = dispatch_loop_command(mgr, "15m load the truck")
        assert out["created"] is True
        assert mgr.state.prompt == "load the truck" and mgr.state.interval_seconds == 900

    def test_grace_can_be_overridden_too(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        self._file()
        mgr = _mgr()
        dispatch_loop_command(mgr, "load deploy --grace 15m")
        assert mgr.state.grace_seconds == 900

    def test_a_clock_time_delay_in_the_header_is_supported(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        self._file("interval: 30m\ndelay: 22:00\n---\ncheck the deploy\n")
        mgr = _mgr()
        out = dispatch_loop_command(mgr, "load deploy")
        assert out["created"] is True and mgr.state.next_due_at > 0


class TestSaveHoldAndReport:
    def test_save_reports_the_parameters(self, hermes_home):
        from hermes_cli.loops import dispatch_loop_command

        mgr = _mgr()
        mgr.set("check the deploy", interval_seconds=1800, grace=900)
        out = dispatch_loop_command(mgr, "save deploy")
        assert "every 30m" in out["output"] and "grace 15m" in out["output"]

    def test_a_pending_hold_is_part_of_the_snapshot(self, hermes_home):
        import time

        from hermes_cli.loops import _loops_dir, dispatch_loop_command

        mgr = _mgr()
        mgr.set("check the deploy", interval_seconds=1800, delay=3600)
        out = dispatch_loop_command(mgr, "save deploy")
        assert "delay 1h" in out["output"]
        text = (_loops_dir() / "deploy.md").read_text(encoding="utf-8")
        assert "delay: 1h" in text

    def test_after_the_first_wake_there_is_no_hold_to_save(self, hermes_home):
        import time

        from hermes_cli.loops import _loops_dir, dispatch_loop_command

        mgr = _mgr()
        mgr.set("check the deploy", interval_seconds=1800, delay=3600)
        mgr.state.next_due_at = time.time() - 1
        mgr.fire_tick()
        mgr.state.next_due_at = time.time() + 3600  # a normal next tick, not a first-wake hold
        mgr.complete_tick("still working")
        mgr.state.next_due_at = time.time() + 3600
        dispatch_loop_command(mgr, "save deploy")
        text = (_loops_dir() / "deploy.md").read_text(encoding="utf-8")
        assert "delay:" not in text
