"""Keep inference at home; bind one child to a single signed tool channel."""
from __future__ import annotations

import contextvars
from dataclasses import dataclass
import hmac
import json
from pathlib import Path
import threading
import time

import httpx

from agent.subagents.cluster.policy import Peer, membership
from agent.interrupt_compat import request_hard_interrupt
from agent.subagents.redaction import redact_child_value


@dataclass(frozen=True)
class Link:
    source: str
    peer: Peer

    def request(self, client: httpx.Client, path: str, data: dict | None = None) -> dict:
        method = "GET" if data is None else "POST"
        body = b"" if data is None else json.dumps(data, sort_keys=True).encode()
        stamp = str(int(time.time()))
        signature = self.peer.sign(self.source, self.peer.name, method, path, stamp, body)
        headers = {
            "Content-Type": "application/json", "X-Hermes-Origin": self.source,
            "X-Hermes-Time": stamp, "X-Hermes-Signature": signature,
        }
        if self.peer.saved:
            from agent.subagents.cluster.transport import send
            response = send(client, self.peer.connection_id, self.peer.fingerprint, method,
                            f"worker/{path}", body, headers)
        else:
            response = client.request(method, f"{self.peer.url}/v1/cluster/{path}", content=body, headers=headers)
        expected = self.peer.sign(self.peer.name, self.source, "reply", path, signature, response.content)
        received = response.headers.get("X-Hermes-Signature", "")
        if not received.isascii() or not hmac.compare_digest(expected, received):
            raise ValueError("Unauthenticated cluster response")
        record = response.json()
        if not isinstance(record, dict):
            raise ValueError("Invalid cluster response")
        return record


@dataclass(frozen=True)
class Placement:
    link: Link
    requirements: dict
    root: Path

    def authorized(self) -> bool:
        # A worker can wait behind the batch gate after placement. Never send a tool call on a stale grant.
        cluster = membership()
        return (cluster is not None and cluster.name == self.link.source
                and cluster.peers.get(self.link.peer.name) == self.link.peer
                and cluster.projects.get(self.requirements["project"]) == self.root
                and list(cluster.toolsets) == self.requirements["toolsets"])


class LinkError(Exception):
    """A link that is no longer trusted or has refused the operation."""


class Execution:
    """The child owns the transcript, usage accounting, and model. Only tools cross the link."""

    @classmethod
    def bind(cls, placement: Placement, child, job_id: str):
        child._delegate_resume = None
        child.machine = placement.link.peer.name
        child.job_id = job_id
        child._delegate_route = {"backend": "cluster", "machine": child.machine, "job_id": job_id,
                                 "revision": placement.requirements["revision"]}
        child._linked_execution = cls(placement, child)

    def __init__(self, placement: Placement, child):
        self.placement = placement
        self.child = child
        self.path = f"jobs/{child.job_id}"
        self._done = threading.Event()
        self._lost = threading.Event()
        self._serial = threading.Lock()
        self._seq = 0
        self._receipt: dict | None = None
        self._client: httpx.Client | None = None

    def _request(self, suffix="", data=None) -> dict:
        if self._client is None or not self.placement.authorized():
            raise LinkError("Device link changed")
        try:
            return self.placement.link.request(self._client, self.path + suffix, data)
        except ValueError as exc:
            raise LinkError("Invalid linked device response") from exc

    def _wait(self, *, opening: bool) -> dict:
        # An admission or close reply may have been lost. Only query that same job ID.
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            try:
                record = self._request()
                if record.get("status") != "running" or (opening and record.get("cwd")):
                    return record
            except httpx.HTTPError:
                pass
            time.sleep(0.15)
        return {"status": "unknown"}

    def _close(self, stop: bool):
        try:
            self._request("/stop" if stop else "/finish", {})
        except httpx.HTTPError:
            pass  # Resolve the outcome by ID, never by resubmitting the work.
        self._receipt = self._wait(opening=False)

    def _disconnect(self):
        self._lost.set()
        request_hard_interrupt(self.child, "Linked checkout unavailable")

    def _watch(self):
        tick = 0
        next_tick = time.monotonic() + 5
        try:
            while not self._done.wait(0.2):
                if self.child._interrupt_requested or self._lost.is_set():
                    self._close(True)
                    return
                if time.monotonic() >= next_tick:
                    tick += 1
                    reply = self._request("/heartbeat", {"tick": tick})
                    if reply.get("status") != "running":
                        self._disconnect()
                        return
                    next_tick = time.monotonic() + 5
        except (httpx.HTTPError, LinkError):
            self._disconnect()

    def call(self, name: str, args: dict) -> str:
        if redact_child_value(args) != args:
            return json.dumps({"error": "Refused sensitive arguments on the linked device"})
        # Batched calls share a checkout. Keep only one outstanding sequence number so
        # polling a long call or losing its reply cannot execute the same write twice.
        with self._serial:
            if self._lost.is_set() or self._done.is_set() or self.child._interrupt_requested:
                return json.dumps({"error": "Linked checkout closed"})
            self._seq += 1
            data = {"seq": self._seq, "name": name, "args": args}
            try:
                return self._send(data)
            except (httpx.HTTPError, LinkError):
                self._disconnect()
                return json.dumps({"error": "Linked tool outcome unknown. Do not retry elsewhere."})

    def _send(self, data: dict) -> str:
        failures = 0
        while not self._lost.is_set() and not self.child._interrupt_requested:
            try:
                record = self._request("/call", data)
            except httpx.HTTPError:
                if failures:
                    raise
                failures += 1
                continue
            if record.get("status") == "pending":
                continue
            if record.get("status") == "ok" and isinstance(record.get("output"), str):
                return record["output"]
            raise LinkError("Tool call refused")
        return json.dumps({"error": "Linked tool cancelled"})

    def _run(self, cwd, message, kwargs):
        watcher = threading.Thread(target=contextvars.copy_context().run, args=(self._watch,), daemon=True)
        watcher.start()
        note = (f"\n\nAll file and terminal tools run on {self.child.machine} in {cwd}. "
                "Use relative paths and foreground commands only. Changes stay on this device; do not publish.")
        result = None
        try:
            result = self.child.run_conversation(user_message=message + note, **kwargs)
        finally:
            self._done.set()
            watcher.join()
            if self._receipt is None:
                self._close(not result or result.get("interrupted") or result.get("failed")
                            or self._lost.is_set() or self.child._interrupt_requested)
        return result

    def run_conversation(self, *, user_message, **kwargs):
        if self.child._interrupt_requested:
            return {"interrupted": True, "final_response": "Cancelled before submission."}
        if not self.placement.authorized():
            return {"failed": True, "error": "Device link changed before submission. No remote work started."}
        with httpx.Client(timeout=5, trust_env=False) as self._client:
            try:
                record, result = self._session(user_message, kwargs)
            except LinkError:
                record, result = {"status": "unknown"}, {}
            finally:
                self._client = None
        route = self.child._delegate_route
        status = route["status"] = record.get("status", "unknown")
        if "workspace" in record:
            route["workspace"] = record["workspace"]
        if self._lost.is_set() or status == "unknown" or (result and status not in {"completed", "cancelled"}):
            return {"failed": True, "api_calls": result.get("api_calls", 0),
                    "error": f"Outcome unknown. Before retrying: hermes peer cluster {self.child.machine} {self.child.job_id}"}
        if status == "cancelled" and not result.get("failed"):
            return {**result, "interrupted": True, "final_response": "Remote job cancelled."}
        if not result:
            return {"failed": True, "error": f"{self.child.machine}: {record.get('error', 'remote checkout refused')}"}
        return result

    def _session(self, message, kwargs) -> tuple[dict, dict]:
        try:
            opened = self._request(data=self.placement.requirements)
        except httpx.HTTPError:
            opened = {"status": "running"}
        if opened.get("status") == "running":
            opened = self._wait(opening=True)
        if opened.get("status") != "running":
            return opened, {}
        # The final answer and usage accounting come only from the home model.
        result = self._run(opened["cwd"], message, kwargs)
        return self._receipt or {"status": "unknown"}, result
