"""CDPSupervisor keeps its fire-and-forget tasks alive until they finish.

The event loop holds tasks only weakly, so a task whose handle is dropped can be
garbage-collected while it is still waiting. Each test drives one spawn site
through its real entry point (auto-policy dialog response, dialog watchdog,
OOPIF child-domain enable) with ``_cdp`` replaced by a stub that waits on a
future nothing outside the task references, then forces a collection.
"""

from __future__ import annotations

import asyncio
import gc
import weakref

import pytest

from browser.supervisor import CDPSupervisor
from browser.supervisor_dialogs import DIALOG_POLICY_AUTO_DISMISS, DIALOG_POLICY_MUST_RESPOND


def _supervisor(policy: str) -> tuple[CDPSupervisor, list[str]]:
    # dialog_timeout_s=0 fires the watchdog on the next loop pass, so no real sleep is needed.
    sup = CDPSupervisor("bg-tasks", "ws://127.0.0.1:9/devtools/browser/x", dialog_policy=policy,
                        dialog_timeout_s=0.0)
    calls: list[str] = []

    async def _cdp(method, params=None, *, session_id=None, timeout=10.0):
        calls.append(method)
        await asyncio.Event().wait()  # reachable only from the awaiting task

    sup._cdp = _cdp  # type: ignore[method-assign]
    return sup, calls


async def _admit_dialog(sup: CDPSupervisor) -> None:
    sup._admit_dialog(type="alert", message="hi", default_prompt="", session_id="page", frame_id=None)


async def _attach_iframe(sup: CDPSupervisor) -> None:
    await sup._on_target_attached({"sessionId": "child", "targetInfo": {"type": "iframe", "targetId": "T1"}})


_SITES = {
    "auto_policy_response": (DIALOG_POLICY_AUTO_DISMISS, _admit_dialog, "Page.handleJavaScriptDialog"),
    "dialog_watchdog": (DIALOG_POLICY_MUST_RESPOND, _admit_dialog, "Page.handleJavaScriptDialog"),
    "child_domain_enable": (DIALOG_POLICY_MUST_RESPOND, _attach_iframe, "Page.enable"),
}


@pytest.mark.parametrize("site", sorted(_SITES))
def test_spawned_task_survives_gc_and_is_released_when_done(site):
    policy, trigger, expected_method = _SITES[site]
    sup, calls = _supervisor(policy)

    async def scenario() -> None:
        await trigger(sup)
        for _ in range(5):  # let the watchdog timer fire and the spawned task reach _cdp
            await asyncio.sleep(0)
        assert calls == [expected_method]
        refs = [weakref.ref(t) for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        assert len(refs) == 1

        gc.collect()
        task = refs[0]()
        assert task is not None and not task.done(), "pending task was garbage-collected mid-flight"

        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert not sup._background_tasks, "finished task must be dropped from the retention set"

    asyncio.run(scenario())
