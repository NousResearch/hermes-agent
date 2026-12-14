"""Signed peer-only job endpoints. Membership is resolved inside the API profile scope."""
from __future__ import annotations

import asyncio
import contextvars
from dataclasses import dataclass
import hashlib
import hmac
import json
import os
import re
import time

from agent.subagents.cluster.policy import Cluster, Peer, capabilities, membership, project_revision
from agent.subagents.registry import is_spawn_paused, local_child_count
from gateway.cluster.worker import Worker
from gateway.platforms.api_server_drain import STORE_CLOSE_WAIT_S
from gateway.platforms.api_server_run_idempotency import RunIdempotencyStore
from gateway.platforms.api_server_runs import _owner_alive, _submit_api_worker
from gateway.status import get_process_start_time
from hermes_constants import get_hermes_home


MAX_BODY_BYTES = 262144
_JOB = re.compile(r"jobs/([a-f0-9]{32})(?:/(stop|call|heartbeat|finish))?")


class Rejected(Exception):
    """An unsigned refusal, before the peer is trusted or after it loses access."""

    def __init__(self, status: int):
        super().__init__(status)
        self.status = status


@dataclass(frozen=True)
class Reply:
    body: bytes
    status: int
    headers: dict[str, str]


def _target(method: str, path: str) -> tuple[str | None, str | None]:
    if path == "capacity" and method == "POST":
        return None, None
    job = _JOB.fullmatch(path)
    if job is None:
        raise Rejected(404)
    if method != "POST" and not (method == "GET" and job[2] is None):
        raise Rejected(405)
    return job[1], job[2]


def _incoming(origin: str, *, saved: bool) -> tuple[Cluster, Peer]:
    cluster = membership(incoming=True)
    peer = cluster.peers.get(origin) if cluster else None
    if cluster is None or peer is None or not peer.accept or peer.saved != saved:
        raise Rejected(404)
    return cluster, peer


@dataclass(frozen=True)
class Grant:
    cluster: Cluster
    peer: Peer
    path: str
    signature: str
    scope: str

    def revalidate(self):
        cluster, _ = _incoming(self.peer.name, saved=self.peer.saved)
        if cluster != self.cluster:
            raise Rejected(404)

    def reply(self, data: dict, code: int = 200) -> Reply:
        body = json.dumps(data).encode()
        signature = self.peer.sign(self.cluster.name, self.peer.name, "reply", self.path, self.signature, body)
        return Reply(body, code, {"X-Hermes-Signature": signature, "Cache-Control": "no-store"})


def _authenticate(method: str, path: str, headers, body: bytes, *, saved: bool) -> Grant:
    cluster, peer = _incoming(headers.get("X-Hermes-Origin", ""), saved=saved)
    stamp = headers.get("X-Hermes-Time", "")
    if not re.fullmatch(r"[0-9]{1,11}", stamp) or abs(time.time() - int(stamp)) > 60:
        raise Rejected(403)
    expected = peer.sign(peer.name, cluster.name, method, path, stamp, body)
    signature = headers.get("X-Hermes-Signature", "")
    if not signature.isascii() or not hmac.compare_digest(expected, signature):
        raise Rejected(403)
    identity = f"{get_hermes_home()}:{cluster.name}:{peer.name}".encode()
    prefix = "device:" if saved else "cluster:"
    scope = prefix + hmac.new(peer.key, identity, hashlib.sha256).hexdigest()
    return Grant(cluster, peer, path, signature, scope)


async def _compatible(cluster: Cluster, data: dict) -> bool:
    project = data.get("project")
    if not isinstance(project, str) or project not in cluster.projects:
        return False
    revision = await asyncio.to_thread(project_revision, cluster.projects[project])
    if not revision:
        return False
    return capabilities(cluster, project, revision) == data


class ClusterRoutes:
    """One listener's jobs. Only the manual transport has an api_server adapter."""

    def __init__(self, adapter=None, *, runner=None):
        self.adapter = adapter
        self.runner = runner
        self._closing = False
        self._pending: set[asyncio.Future] = set()
        self._pid = os.getpid()
        self._started = get_process_start_time(self._pid) or 0
        self.stores: dict[str, RunIdempotencyStore] = {}
        self.workers: dict[str, Worker] = {}

    def _store(self) -> RunIdempotencyStore:
        # Receipts must follow a profile that moves from /p/<profile> to its own listener.
        home = get_hermes_home()
        if self.adapter is not None and str(home) == self.adapter._response_store_home:
            return self.adapter._run_idempotency_store
        if str(home) not in self.stores:
            self.stores[str(home)] = RunIdempotencyStore(str(home / "runs_idempotency.db"))
        return self.stores[str(home)]

    def close(self):
        for store in self.stores.values():
            store.close()
        self.stores.clear()

    async def shutdown(self):
        self._closing = True
        for worker in self.workers.values():
            worker.interrupt()
        if self._pending:
            await asyncio.wait(self._pending, timeout=STORE_CLOSE_WAIT_S)
        else:
            self.close()

    def routes(self):
        return [(method, "/v1/cluster/" + path, self.handle) for method, path in (
            ("POST", "capacity"), ("POST", "jobs/{job_id}"),
            ("GET", "jobs/{job_id}"), ("POST", "jobs/{job_id}/stop"),
            ("POST", "jobs/{job_id}/{op:call|heartbeat|finish}"))]

    def _unavailable(self) -> bool:
        if self.adapter is not None:
            return (self.adapter._draining_response() is not None
                    or self.adapter._concurrency_limited_response() is not None)
        return bool(getattr(self.runner, "_draining", False) or getattr(self.runner, "_external_drain_active", False))

    def _capacity(self, grant):
        active = local_child_count() + sum(w.home == get_hermes_home() for w in self.workers.values())
        if (grant.peer.mode == "paused" or (grant.peer.mode == "idle" and active) or is_spawn_paused()
                or self._unavailable()):
            return 0, 0
        return active, grant.cluster.slots

    def _read(self, grant, record, stop=False):
        if not record:
            return grant.reply({"status": "unknown"}, 404)
        status = record["status"]
        if status["status"] == "running":
            worker = self.workers.get(record["run_id"])
            if worker:
                if stop:
                    worker.interrupt("Stopped by originating device")
                status = {**status, "cwd": worker.cwd}
            elif stop or not _owner_alive(record["owner_pid"], record["owner_started"]):
                return grant.reply({"status": "unknown"}, 409)
        return grant.reply(status)

    def _start(self, grant, store, key, fingerprint, run_id, data):
        # No await between rechecking capacity, reserving the job and accounting for its worker.
        adapter = self.adapter
        outcome, record = store.reserve(
            grant.scope, key, fingerprint, run_id, {"status": "running"},
            owner_pid=self._pid, owner_started=self._started)
        if outcome == "conflict":
            return grant.reply({"status": "refused", "error": "Job ID already used"}, 409)
        if outcome != "created":
            return self._read(grant, record)
        worker = self.workers[run_id] = Worker(run_id, grant.cluster)
        if adapter is not None:
            adapter._shutdown_interruptible_agents[id(worker)] = worker
            adapter._inflight_agent_runs += 1
        ctx = contextvars.copy_context()

        def release(future):
            worker.disarm()
            if adapter is not None:
                adapter._inflight_agent_runs -= 1
                adapter._shutdown_interruptible_agents.pop(id(worker), None)
            self._pending.discard(future)
            self.workers.pop(run_id, None)
            if future is None or future.cancelled() or future.exception():
                store.update_status(run_id, {"status": "failed", "error": "Worker unavailable"})
            # A slow tool can outlive the listener. Its terminal receipt must land before close.
            if self._closing and not self._pending:
                self.close()

        try:
            future = _submit_api_worker(asyncio.get_running_loop(),
                                        lambda: ctx.run(worker.run, data, store),
                                        drain_gate=adapter._drain_gate if adapter is not None else None)
        except RuntimeError:
            release(None)
            return grant.reply({"status": "failed", "error": "Worker unavailable"}, 503)
        self._pending.add(future)
        future.add_done_callback(release)
        return grant.reply(record["status"], 202)

    async def _control(self, grant, run_id, op, data, fingerprint):
        worker = self.workers.get(run_id)
        if not worker or worker.cluster != grant.cluster or not isinstance(data, dict):
            return grant.reply({"status": "refused"}, 409)
        if op == "heartbeat" and worker.heartbeat(data):
            return grant.reply({"status": "running"})
        if op == "finish" and not data and worker.finish():
            return grant.reply({"status": "closing"}, 202)
        if op == "call" and (future := worker.submit(data, fingerprint)) is not None:
            # A timed-out HTTP request must not cancel or repeat the underlying effect.
            try:
                result = await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(future)), timeout=1)
            except TimeoutError:
                grant.revalidate()
                return grant.reply({"status": "pending"}, 202)
            grant.revalidate()
            return grant.reply(result)
        return grant.reply({"status": "refused"}, 409)

    async def handle(self, request):
        from aiohttp import web  # health: allow PLC0415 -- optional api_server dependency, not needed by the gateway

        if (request.content_length is None and request.can_read_body) or (request.content_length or 0) > MAX_BODY_BYTES:
            raise web.HTTPBadRequest()
        path = request.rel_url.raw_path.rsplit("/v1/cluster/", 1)[-1]
        try:
            reply = await self.dispatch(request.method, path, request.headers, await request.read())
        except Rejected as exc:
            return web.Response(status=exc.status)
        return web.Response(body=reply.body, status=reply.status, headers=reply.headers, content_type="application/json")

    async def dispatch(self, method: str, path: str, headers, body: bytes) -> Reply:
        if self._closing:
            raise Rejected(503)
        key, op = _target(method, path)
        if len(body) > MAX_BODY_BYTES or (method == "GET" and body):
            raise Rejected(400)
        grant = _authenticate(method, path, headers, body, saved=self.adapter is None)
        store = self._store()
        if not store.durable:
            return grant.reply({"status": "refused", "error": "Durable storage unavailable"}, 503)
        run_id = "cluster_" + hashlib.sha256(f"{grant.scope}:{key}".encode()).hexdigest()[:32]
        if method == "GET":
            record = store.status_for_run(grant.scope, run_id)
            return self._read(grant, {**record, "run_id": run_id} if record else None)
        if key is not None and op == "stop":
            outcome, record = store.find_or_close(grant.scope, key)
            return grant.reply({"status": "cancelled"}) if outcome == "closed" else self._read(grant, record, True)
        fingerprint = hashlib.sha256(body).hexdigest()
        try:
            data = json.loads(body)
        except (ValueError, RecursionError):
            raise Rejected(400) from None
        if op:
            return await self._control(grant, run_id, op, data, fingerprint)
        compatible = isinstance(data, dict) and await _compatible(grant.cluster, data)
        # Git ran off-loop. Do not admit against a grant revoked or narrowed in the meantime.
        if self._closing:
            raise Rejected(503)
        grant.revalidate()
        # A simultaneous submission (or stop) may now own this ID.
        if key:
            outcome, record = store.lookup(grant.scope, key, fingerprint)
            if outcome == "conflict":
                return grant.reply({"status": "refused", "error": "Job ID already used"}, 409)
            if outcome == "reused":
                return self._read(grant, record)
        if not compatible:
            return grant.reply({"status": "refused", "error": "Incompatible project, revision or tools"}, 409)
        busy, slots = self._capacity(grant)
        if not key:
            return grant.reply({"busy": busy, "slots": slots})
        if busy >= slots:
            return grant.reply({"status": "refused", "error": "No free slot"}, 429)
        return self._start(grant, store, key, fingerprint, run_id, data)