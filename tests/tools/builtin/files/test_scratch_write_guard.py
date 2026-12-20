"""Scratch overwrites do not require a prior full read; real files still do."""

from tools.builtin.files import guards


def test_unseen_scratch_overwrite_is_allowed(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_DISABLE_FILE_STATE_GUARD", raising=False)
    scratch = tmp_path / "cache" / "scratch"
    scratch.mkdir(parents=True)
    target = scratch / "probe.txt"
    target.write_text("old")
    resolved = str(target.resolve())

    assert guards._stale_overwrite_blocker(str(target), resolved, "task-1", current_version="v1") is None


def test_unseen_non_scratch_overwrite_is_still_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_DISABLE_FILE_STATE_GUARD", raising=False)
    target = tmp_path / "real.txt"
    target.write_text("old")
    resolved = str(target.resolve())

    reason = guards._stale_overwrite_blocker(str(target), resolved, "task-1", current_version="v1")
    assert reason is not None and "has not seen its full current content" in reason
