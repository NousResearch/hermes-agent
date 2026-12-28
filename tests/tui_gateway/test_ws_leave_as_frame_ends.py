"""A client that leaves in the same event-loop pass in which its last queued request ends must not stop the loop."""
import os
import subprocess
import sys

CHILD = '''
import asyncio, json, random
from tui_gateway import server, ws
ws._start_backend_liveness = server._ensure_skin_watcher = server._ensure_lease_watcher = lambda: None
server._close_sessions_for_transport = lambda transport, end_reason: (0, 0)
server._skin_home_for = lambda profile_id: None
ws._WS_HEAD_START_S = 0  # as after a first request slower than the head start

class Owner:
    authority = type("Authority", (), {"sessions": {"a": None}})()
    actor = type("Actor", (), {"profile_id": "home"})()
    host_scoped = False
    def awaits_profile_start(self, req, held=()): return None
    def serving_connection(self, params): return self
    async def close(self): pass

class Socket:
    query_params, headers, client = {}, {}, None
    def __init__(self): self.inbound = asyncio.Queue()
    async def accept(self, subprotocol=None): pass
    async def send_text(self, line): pass
    async def close(self, code=1000, reason=None): pass
    async def receive_text(self):
        frame = await self.inbound.get()
        if frame is None: raise ws._WebSocketDisconnect
        return json.dumps(frame)

FRAMES = (("shell.exec", "cold"), ("session.resume", "a"), ("projects.create", None), ("prompt.submit", "cold"))

async def one(rng):
    async def dispatch(_authority, req, method, _transport):
        for _ in range(rng.choice((0, 0, 1, 3, 9, 30))): await asyncio.sleep(0)
        return {"jsonrpc": "2.0", "id": req["id"], "result": {}}
    ws._authority_connection, ws._dispatch_request = (lambda *a: Owner()), dispatch
    sock = Socket()
    task = asyncio.create_task(ws.handle_ws(sock))
    for n, (method, chat) in enumerate(FRAMES):
        params = {"session_id": chat} if chat else {}
        sock.inbound.put_nowait({"jsonrpc": "2.0", "id": str(n), "method": method, "params": params})
        if rng.random() < 0.3: await asyncio.sleep(0)
    sock.inbound.put_nowait(None)
    await task

async def main():
    for seed in range(400):
        print("SEED", seed, flush=True)
        await one(random.Random(seed))
    print("DONE", flush=True)
asyncio.run(main())
'''


def test_a_client_leaving_as_its_last_request_ends_does_not_stop_the_loop():
    """In a child process: a loop that spins without a yield cannot be timed out from inside."""
    try:
        out = subprocess.run([sys.executable, "-c", CHILD], env={**os.environ, "PYTHONPATH": os.getcwd()},
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False, timeout=30)
    except subprocess.TimeoutExpired as stuck:
        seen = (stuck.stdout or b"").decode().split("\n")
        raise AssertionError(f"the event loop stopped at {seen[-2] if len(seen) > 1 else 'the start'}") from None
    assert "DONE" in out.stdout, out.stdout[-2000:]
