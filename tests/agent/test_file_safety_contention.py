"""Linux read checks coordinate work, never cache decisions or skip a check."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import pytest

from agent import file_safety


def test_concurrent_checks_yield_to_an_active_validator(monkeypatch, tmp_path):
    monkeypatch.setattr(file_safety, "os_family", lambda: "linux")
    entered, release, second, started = Event(), Event(), Event(), Event()
    original = file_safety._credential_store_dirs

    def coordinated_dirs():
        if entered.is_set():
            second.set()
        else:
            entered.set()
            assert release.wait(5)
        return original()

    def read_second():
        started.set()
        return file_safety.get_read_block_error(str(tmp_path / ".env"))

    monkeypatch.setattr(file_safety, "_credential_store_dirs", coordinated_dirs)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(file_safety.get_read_block_error, str(tmp_path / "ok.txt"))
        try:
            assert entered.wait(5)
            other = pool.submit(read_second)
            assert started.wait(5)
            assert not second.wait(0.02)
        finally:
            release.set()
        assert first.result(timeout=5) is None
        assert other.result(timeout=5)
        assert second.is_set()


def test_recheck_after_symlink_change(monkeypatch, tmp_path):
    monkeypatch.setattr(file_safety, "os_family", lambda: "linux")
    lock = Mock()
    monkeypatch.setattr(file_safety, "_read_validation_lock", lock)
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path / "ordinary.txt")
    assert file_safety.get_read_block_error(str(alias)) is None
    alias.unlink()
    alias.symlink_to(tmp_path / ".env")
    assert file_safety.get_read_block_error(str(alias))
    assert lock.acquire.call_count == lock.release.call_count == 2


def test_slow_peer_does_not_skip_validation(monkeypatch, tmp_path):
    monkeypatch.setattr(file_safety, "os_family", lambda: "linux")
    lock = Mock()
    lock.acquire.return_value = False
    monkeypatch.setattr(file_safety, "_read_validation_lock", lock)
    assert file_safety.get_read_block_error(str(tmp_path / ".env"))
    assert 0 < lock.acquire.call_args.kwargs["timeout"] < 1
    lock.release.assert_not_called()


def test_exception_releases_lock(monkeypatch, tmp_path):
    monkeypatch.setattr(file_safety, "os_family", lambda: "linux")
    lock = Mock()
    monkeypatch.setattr(file_safety, "_read_validation_lock", lock)
    monkeypatch.setattr(
        file_safety, "_credential_store_dirs", Mock(side_effect=OSError)
    )
    with pytest.raises(OSError):
        file_safety.get_read_block_error(str(tmp_path / "ordinary.txt"))
    lock.release.assert_called_once_with()


def test_other_platforms_do_not_wait(monkeypatch, tmp_path):
    monkeypatch.setattr(file_safety, "os_family", lambda: "darwin")
    lock = Mock()
    monkeypatch.setattr(file_safety, "_read_validation_lock", lock)
    assert file_safety.get_read_block_error(str(tmp_path / ".env"))
    lock.acquire.assert_not_called()
