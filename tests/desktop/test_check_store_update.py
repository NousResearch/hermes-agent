"""Store update contracts use the actual API's sequence and result shapes."""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from enum import IntEnum
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
MODULE = "hermes_cli.windows_store_update"


class State(IntEnum):
    DOWNLOADING = 1
    COMPLETED = 3
    CANCELED = 4
    OTHER_ERROR = 5


class Operation:
    def __init__(self, result):
        self.result = result
        self.progress = None


class Context:
    def __init__(self, updates, state=State.COMPLETED):
        self.updates = updates
        self.state = state
        self.calls = []

    def get_app_and_optional_store_package_updates_async(self):
        self.calls.append("check")
        return Operation(self.updates)

    def request_download_store_package_updates_async(self, updates):
        assert updates is self.updates
        self.calls.append("download")
        return Operation(SimpleNamespace(overall_state=self.state))

    def request_download_and_install_store_package_updates_async(self, updates):
        assert updates is self.updates
        self.calls.append("install")
        return Operation(SimpleNamespace(overall_state=self.state))


@pytest.fixture
def checker():
    return importlib.import_module(MODULE)


@pytest.mark.parametrize("mode", ["check", "download", "install"])
@pytest.mark.parametrize("state", [State.COMPLETED, State.CANCELED, State.DOWNLOADING])
def test_store_operation_passes_update_sequence_and_requires_completed(checker, mode, state):
    updates = [SimpleNamespace(package=SimpleNamespace(id=SimpleNamespace(full_name="package-v2", family_name="package")))]
    context = Context(updates, state)
    result = checker.perform(context, mode, lambda operation, queue=None: operation.result, State.COMPLETED)
    assert context.calls == (["check"] if mode == "check" else ["check", mode])
    assert result["available"] is True
    assert result["packages"] == ["package-v2"]
    if mode != "check":
        assert result["ok"] is (state == State.COMPLETED)
        assert ("error" in result) is (state != State.COMPLETED)
        assert result.get("state") == (None if state == State.COMPLETED else state.name)
    empty = Context([])
    assert checker.perform(empty, mode, lambda operation, queue=None: operation.result, State.COMPLETED) == {
        "available": False, "packages": [], "ok": True,
    }
    assert empty.calls == ["check"]


class Queue(IntEnum):
    ACTIVE_DOWNLOADING = 3
    PAUSED = 8
    PAUSED_WI_FI_REQUIRED = 13
    PAUSED_READY_TO_INSTALL = 14


@pytest.mark.parametrize("moves_as, stops_as, failed_reads, ends_after", [
    (Queue.ACTIVE_DOWNLOADING, Queue.PAUSED_READY_TO_INSTALL, (), 100),
    (Queue.ACTIVE_DOWNLOADING, Queue.PAUSED_WI_FI_REQUIRED, (), None),
    # Already downloaded: the prompt pauses the item, then its active phase is too short for the poll to see.
    (Queue.PAUSED, Queue.PAUSED_READY_TO_INSTALL, (), 100),
    # A failed read is tried again, and one during the final wait starts that wait over.
    (Queue.ACTIVE_DOWNLOADING, Queue.PAUSED_READY_TO_INSTALL, (0, 95), 105),
])
def test_download_ends_once_the_store_has_staged_the_package(
        checker, monkeypatch, moves_as, stops_as, failed_reads, ends_after):
    """The Store call stays open for good. The item is parked before the request, downloads, then parks
    again: only that last "ready to install" ends the wait, never the first one or another kind of pause."""
    clock = SimpleNamespace(now=0.0)
    status = SimpleNamespace(STARTED=0, COMPLETED=1)
    cancelled = []

    class Pending:
        status = 0

        def cancel(self):
            cancelled.append(clock.now)

    def item():
        state = Queue.PAUSED_READY_TO_INSTALL if clock.now < 30 else moves_as
        return SimpleNamespace(package_family_name="package", get_current_status=lambda: SimpleNamespace(
            package_install_extended_state=stops_as if clock.now >= 90 else state))

    def read():
        if any(start <= clock.now < start + 1 for start in failed_reads):
            raise OSError("Store service is busy")
        return [item()]

    updates = [SimpleNamespace(package=SimpleNamespace(id=SimpleNamespace(full_name="package-v2", family_name="package")))]
    context = SimpleNamespace(
        get_app_and_optional_store_package_updates_async=lambda: SimpleNamespace(status=1, get_results=lambda: updates),
        request_download_store_package_updates_async=lambda _: Pending(),
        request_download_and_install_store_package_updates_async=lambda _: Pending(),
        get_associated_store_queue_items_async=lambda: SimpleNamespace(status=1, get_results=read))

    def pump(*_):
        clock.now += 0.05

    for name, module in {
        "win32con": SimpleNamespace(QS_ALLINPUT=0), "win32event": SimpleNamespace(MsgWaitForMultipleObjects=pump),
        "win32gui": SimpleNamespace(PumpWaitingMessages=lambda: 0), "winrt": SimpleNamespace(),
        "winrt.windows": SimpleNamespace(), "winrt.windows.foundation": SimpleNamespace(AsyncStatus=status),
        "winrt.windows.services": SimpleNamespace(),
        "winrt.windows.services.store": SimpleNamespace(StoreQueueItemExtendedState=Queue),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(checker, "time", SimpleNamespace(monotonic=lambda: clock.now))

    if ends_after:
        assert checker.perform(context, "download", checker._waiter(), State.COMPLETED) == {
            "available": True, "packages": ["package-v2"], "ok": True}
        assert ends_after <= clock.now < 150 and not cancelled
    else:
        with pytest.raises(TimeoutError, match="PAUSED_WI_FI_REQUIRED"):
            checker.perform(context, "download", checker._waiter(), State.COMPLETED)
        assert clock.now >= checker.REQUEST_BUDGET_SECONDS and cancelled


@pytest.mark.platforms("windows")
def test_native_projection_has_required_update_contract(tmp_path):
    code = (
        "from winrt.runtime import init_apartment,uninit_apartment,ApartmentType; "
        "from winrt.runtime.interop import initialize_with_window; "
        "from winrt.windows.services.store import StoreContext,StorePackageUpdateState; "
        "from winrt.windows.foundation import IAsyncOperation, IAsyncOperationWithProgress; "
        "import winrt.windows.foundation.collections,win32gui; "
        "init_apartment(ApartmentType.SINGLE_THREADED); "
        "c=StoreContext.get_default(); "
        "assert callable(c.get_app_and_optional_store_package_updates_async); "
        "assert callable(c.request_download_store_package_updates_async); "
        "assert callable(c.request_download_and_install_store_package_updates_async); "
        "assert callable(initialize_with_window); "
        "from winrt.windows.services.store import StoreQueueItem,StoreQueueItemExtendedState,StoreQueueItemStatus; "
        "assert callable(c.get_associated_store_queue_items_async); "
        "assert callable(StoreQueueItem.get_current_status); "
        "assert hasattr(StoreQueueItem,'package_family_name'); "
        "assert hasattr(StoreQueueItemStatus,'package_install_extended_state'); "
        "assert StoreQueueItemExtendedState.PAUSED_READY_TO_INSTALL == 14; "
        "assert StorePackageUpdateState.COMPLETED != StorePackageUpdateState.DOWNLOADING; "
        "assert callable(IAsyncOperation.get); "
        "assert callable(IAsyncOperationWithProgress.get); "
        "op=c.get_app_and_optional_store_package_updates_async(); "
        "assert callable(op.get_results); op.cancel(); del op; "
        "assert callable(win32gui.PumpWaitingMessages); "
        "del c; uninit_apartment(); print('store projection ready')"
    )
    result = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path,
                            capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "store projection ready"


def test_entry_reports_json_when_the_projection_is_unavailable(tmp_path):
    # The desktop spawns `python -P -m <module>` and parses stdout as JSON; a
    # failure inside the checker must still reach it as JSON, never as nothing.
    (tmp_path / "winrt.py").write_text("raise ImportError('fixture unavailable')", encoding="utf-8")
    child = subprocess.run([sys.executable, "-P", "-m", MODULE, "--mode", "check"], capture_output=True,
                           text=True, timeout=30,
                           env={**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO), str(tmp_path)])}, check=False)
    assert child.returncode == 1, child.stderr
    payload = json.loads(child.stdout)
    assert payload["ok"] is False and payload["available"] is None
    assert "fixture unavailable" in payload["error"]
