"""Same-user control of a single acceptor generation. No service restart fallback."""

import asyncio
import os


def listener_identity(runner) -> dict:
    acceptor = getattr(getattr(runner, "session_api", None), "acceptor", None)
    return {"listener_pid": acceptor.pid} if acceptor is not None else {}


def replace_listener_verb(runner, loop):
    async def replace(params):
        descriptor = runner.session_runtime_descriptor
        if (not descriptor.get("instance_id") or params.get("instance_id") != descriptor["instance_id"]
                or descriptor.get("state") != "ready" or getattr(runner, "_draining", False)
                or getattr(runner, "_restart_requested", False)):
            raise RuntimeError("Gateway changed or is not accepting a listener replacement")
        expected = params.get("listener_pid")
        if type(expected) is not int or expected <= 0 or runner.session_api.acceptor is None:
            raise RuntimeError("No running isolated listener")
        pid = await runner.session_api.acceptor.replace(expected)
        return {"pid": os.getpid(), "instance_id": descriptor["instance_id"], "listener_pid": pid}

    def handler(params, _peer):
        # The control executor cannot run a second event loop over the live owner's sockets.
        return asyncio.run_coroutine_threadsafe(replace(params), loop).result(timeout=8)

    return handler
