"""Run a Store check, download, or install with the packaged interpreter.

The desktop keeps the backend alive during download, then stops it before
requesting installation. Each invocation reports one final JSON result.
Exit 0 means success, 2 means a check found updates, and 1 means failure.

Run with the bundled payload python: ``python -P -m hermes_cli.windows_store_update``.
"""
from __future__ import annotations

import argparse
import json
import os
import site
import sys
import time


# One budget for the query and the operation together, inside Desktop's 1830 s
# (STORE_INSTALL_TIMEOUT_MS): Electron must never kill this before WinRT is cancelled.
REQUEST_BUDGET_SECONDS = 1800
# The Store can stage the package, park it for the install, and still leave the download call open.
# A call that is going to finish does so well within this long of the package being ready.
STAGED_GRACE_SECONDS = 10


class _DownloadQueue:
    """Whether the Store's own queue says every requested package is downloaded and ready to install."""

    def __init__(self, context, updates):
        self._context = context
        self._families = {update.package.id.family_name for update in updates}
        self._moved = set()  # an item can be parked from an earlier attempt until this request resumes it
        self._ready_since = None
        self._query = None
        self._next_query = 0.0
        self.seen = "no item"

    def staged(self, now) -> bool:
        try:
            return self._poll(now)
        except Exception as exc:  # health: allow BLE001 -- a queue that cannot be read must not fail the download
            self._next_query, self._query, self._ready_since, self.seen = now + 1, None, None, str(exc)
            return False

    def _poll(self, now) -> bool:
        if now < self._next_query:
            return False
        from winrt.windows.foundation import AsyncStatus
        from winrt.windows.services.store import StoreQueueItemExtendedState

        if self._query is None:
            self._query = self._context.get_associated_store_queue_items_async()
        if self._query.status == AsyncStatus.STARTED:
            return False
        items, self._query, self._next_query = self._query.get_results(), None, now + 1
        states = {item.package_family_name: item.get_current_status().package_install_extended_state
                  for item in items if item.package_family_name in self._families}
        self.seen = ", ".join(state.name for state in states.values()) or "no item"
        ready = {family for family, state in states.items()
                 if state == StoreQueueItemExtendedState.PAUSED_READY_TO_INSTALL}
        # Any other state counts: a package that was already downloaded is active too briefly to be seen here.
        self._moved |= states.keys() - ready
        if ready & self._moved != self._families:
            self._ready_since = None
            return False
        if self._ready_since is None:
            self._ready_since = now
        return now - self._ready_since >= STAGED_GRACE_SECONDS


def perform(context, mode, wait, completed_state) -> dict:
    """Use the same update objects for the query and the requested operation."""
    updates = wait(context.get_app_and_optional_store_package_updates_async())
    packages = [update.package.id.full_name for update in updates]
    result = {"available": bool(updates), "packages": packages, "ok": True}
    if mode == "check" or not updates:
        return result
    request = {
        "download": context.request_download_store_package_updates_async,
        "install": context.request_download_and_install_store_package_updates_async,
    }[mode]
    outcome = wait(request(updates), _DownloadQueue(context, updates) if mode == "download" else None)
    if outcome is not None and outcome.overall_state != completed_state:
        state = outcome.overall_state.name
        result.update(ok=False, state=state, error=f"Microsoft Store {mode}: {state}")
    return result


def _waiter():
    """A wait for this invocation's operations, all against one shared deadline."""
    deadline = time.monotonic() + REQUEST_BUDGET_SECONDS
    return lambda operation, queue=None: _wait(operation, deadline, queue)


def _wait(operation, deadline, queue=None):
    """Keep the STA responsive while Store displays consent and progress UI.

    None means the operation is still open but *queue* says its packages are staged. It is left
    uncancelled: cancelling asks the Store to drop the download."""
    import win32con
    import win32event
    import win32gui
    from winrt.windows.foundation import AsyncStatus

    while operation.status == AsyncStatus.STARTED:
        now = time.monotonic()
        if queue is not None and queue.staged(now):
            return None
        if now >= deadline:
            operation.cancel()
            raise TimeoutError("Microsoft Store request timed out" + (f" (queue: {queue.seen})" if queue else ""))
        win32event.MsgWaitForMultipleObjects((), False, 50, win32con.QS_ALLINPUT)
        if win32gui.PumpWaitingMessages():
            operation.cancel()
            raise RuntimeError("Microsoft Store request was interrupted")
    return operation.get_results()


def _execute(mode: str, window_handle: int | None) -> dict:
    from winrt.runtime.interop import initialize_with_window
    from winrt.windows.services.store import StoreContext, StorePackageUpdateState
    import winrt.windows.applicationmodel
    import winrt.windows.foundation.collections

    if mode != "check" and not window_handle:
        raise ValueError("A desktop window is required for Microsoft Store consent")
    context = StoreContext.get_default()
    if window_handle:
        initialize_with_window(context, window_handle)
    return perform(context, mode, _waiter(), StorePackageUpdateState.COMPLETED)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("check", "download", "install"), default="check")
    parser.add_argument("--hwnd", type=int)
    args = parser.parse_args(argv)
    # The packaged interpreter receives its dependencies through PYTHONPATH.
    # Process their .pth files so pywin32 can find its extensions and DLLs.
    for directory in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if directory:
            site.addsitedir(directory)
    try:
        from winrt.runtime import ApartmentType, init_apartment, uninit_apartment

        init_apartment(ApartmentType.SINGLE_THREADED)
    except Exception as exc:
        print(json.dumps({"available": None, "ok": False, "error": str(exc)}), flush=True)
        return 1
    try:
        try:
            result = _execute(args.mode, args.hwnd)
        except Exception as exc:
            # Missing Store acquisition is not evidence that the app is current.
            result = {"available": None, "ok": False, "error": f"Microsoft Store request failed: {exc}"}
    finally:
        # _execute's COM objects must be released before apartment shutdown.
        uninit_apartment()
    print(json.dumps(result), flush=True)
    if not result["ok"]:
        return 1
    return 2 if args.mode == "check" and result["available"] else 0


if __name__ == "__main__":
    sys.exit(main())
