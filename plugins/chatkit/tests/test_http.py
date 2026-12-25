"""Exercise the ChatKit HTTP client against the native WebSocket protocol."""

import base64
import json
import socket
from contextlib import contextmanager
from threading import Thread
from time import monotonic, sleep
from uuid import uuid4

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocketDisconnect

from native import NativeGateway, upstream_url
from server import create_app


@contextmanager
def listen(app):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", timeout_graceful_shutdown=3))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        deadline = monotonic() + 10
        try:
            while not server.started:
                assert thread.is_alive() and monotonic() < deadline
                sleep(0.01)
            yield f"http://127.0.0.1:{sock.getsockname()[1]}"
        finally:
            server.should_exit = True
            thread.join(10)
            assert not thread.is_alive()


class GatewayFixture:
    def __init__(self):
        self.sessions = {}
        self.tickets = set()
        self.connections = set()
        self.calls = []
        self.finish_on = None
        self.omit_completion_text = False
        self.images = {}
        self.app = Starlette(routes=[
            Route("/gateway/api/webapp/socket-ticket", self.ticket, methods=["POST"]),
            Route("/gateway/api/chat/image-upload", self.image_upload, methods=["POST"]),
            WebSocketRoute("/gateway/api/ws", self.socket),
        ])

    async def ticket(self, request):
        if request.headers.get("authorization") != "Bearer valid-operator":
            return JSONResponse({}, status_code=401)
        assert request.query_params["socket"] == "gateway"
        ticket = uuid4().hex
        self.tickets.add(ticket)
        return JSONResponse({"ticket": ticket})

    async def image_upload(self, request):
        if request.headers.get("authorization") != "Bearer valid-operator":
            return JSONResponse({}, status_code=401)
        body = await request.json()
        header, data = body["data_url"].split(",", 1)
        path = f"/hermes/cache/images/dashboard_{len(self.images)}_{body['filename']}"
        self.images[path] = (header, base64.b64decode(data))
        return JSONResponse({"ok": True, "path": path, "name": path.rsplit("/", 1)[-1]})

    async def socket(self, ws):
        protocol, ticket = ws.scope["subprotocols"]
        assert protocol == "hermes-gateway-v1"
        self.tickets.remove(ticket.removeprefix("hermes-gateway-ticket."))
        await ws.accept(subprotocol=protocol)
        self.connections.add(ws)
        try:
            while True:
                request = await ws.receive_json()
                method, params = request["method"], request["params"]
                self.calls.append((method, params))
                reply = await self.rpc(ws, method, params)
                await ws.send_json({"jsonrpc": "2.0", "id": request["id"],
                                    **({"error": reply} if "code" in reply else {"result": reply})})
        except WebSocketDisconnect:
            pass
        finally:
            self.connections.remove(ws)

    def snapshot(self, session_id, session):
        pending = [r for r in session["receipts"].values() if r["status"] != "terminal"]
        return {"session_id": session_id, "info": session["info"], "revision": 1, "execution_generation": 2,
                "replay_epoch": "current", "last_sequence": len(session["events"]),
                "pending": pending, "prompts": session.get("prompts", [])}

    async def emit(self, ws, session_id, session, receipt, kind, payload):
        event = {"session_id": session_id, "admission_id": receipt["admission_id"], "type": kind,
                 "replay_epoch": "current", "seq": len(session["events"]) + 1, "payload": payload}
        session["events"].append(event)
        if ws:
            await ws.send_json({"jsonrpc": "2.0", "method": "event", "params": event})

    async def complete(self, ws, sid, session, receipt, outcome="completed"):
        row = len(session["rows"]) + 1
        text = "Synthetic gateway fixture reply"
        persisted = {"user_row_id": row, "final_assistant_row_id": row + 1}
        notes = "".join(f"[The user sent an image~ Here's what I can see:\nA red dot.]\n"
                        f"[If you need a closer look, use vision_analyze with image_url: {a['path']} ~]\n\n"
                        for a in receipt.get("attachments") or [])
        session["rows"].extend([
            # Hermes keeps the submission on the user row, as the real transcript does.
            {"row_id": row, "role": "user", "text": notes + receipt["text"], "timestamp": 1,
             "display_metadata": {"submission_id": receipt["input_id"]}},
            {"row_id": row + 1, "role": "assistant", "text": text, "timestamp": 2},
        ])
        receipt.update(status="terminal", outcome=outcome)
        session["prompts"] = []
        receipt["result"] = {"final_response": text, "persisted_turn": persisted}
        await self.emit(ws, sid, session, receipt, "message.complete",
                        {"text": None if self.omit_completion_text else text,
                         "outcome": outcome, "persisted_turn": persisted})

    async def rpc(self, ws, method, params):
        sid = params.get("session_id")
        session = self.sessions.get(sid)
        if method == "client.capabilities":
            return {}
        if method == "session.create":
            sid = params["request_id"]
            session = self.sessions.setdefault(sid, {
                "info": {"client": params["client"], "started_at": 1},
                "rows": [], "receipts": {}, "events": [],
            })
            return self.snapshot(sid, session)
        if method == "session.list":
            rows = [{"session_id": key} for key, value in self.sessions.items()
                    if params["scope"] == "live" and not value["info"].get("archived")]
            return {"sessions": rows, "next_cursor": None}
        assert session is not None
        if method == self.finish_on:
            self.finish_on = None
            pending = next(r for r in session["receipts"].values() if r["status"] == "started")
            await self.complete(ws, sid, session, pending)
        if method == "session.info":
            return session["info"]
        if method == "session.resume":
            return self.snapshot(sid, session)
        if method == "session.transcript":
            return {"rows": session["rows"] if params["cursor"] is None else [], "next_cursor": None}
        if method == "session.mutate":
            if params["operation"] == "rewind":
                # Hermes takes the transcript back from the user row; it refuses while a turn runs.
                assert params["expected_generation"] == 2
                if any(r["status"] != "terminal" for r in session["receipts"].values()):
                    return {"code": 4009, "message": "session_busy"}
                target = params["payload"]["target_message_id"]
                session["rows"] = [row for row in session["rows"] if row["row_id"] < target]
                return {"rewound_count": 2}
            session["info"].update(params["payload"])
            return {}
        if method == "prompt.submit":
            key, text = params["input_id"], params["text"]
            if any(a["path"] not in self.images for a in params.get("attachments", [])):
                return {"code": -32602, "message": "invalid_params"}
            if key in session["receipts"]:
                receipt = session["receipts"][key]
                if receipt["text"] != text or receipt.get("attachments") != params.get("attachments"):
                    return {"code": 4009, "message": "submission_conflict"}
                return receipt
            busy = any(row["status"] != "terminal" for row in session["receipts"].values())
            receipt = {"admission_id": uuid4().hex, "status": "queued" if busy else "started",
                       "execution_generation": None if busy else 2, "text": text, "input_id": key,
                       "attachments": params.get("attachments")}
            session["receipts"][key] = receipt
            if busy:
                return receipt
            await self.emit(ws, sid, session, receipt, "message.delta", {"text": "Synthetic "})
            if text == "Approval":
                prompt = {"kind": "approval", "prompt_id": "request", "execution_generation": 2,
                          "description": "Allow the fixture tool?", "choices": ["once", "deny", "always"]}
                session["prompts"] = [prompt]
                await self.emit(ws, sid, session, receipt, "approval.request", prompt)
            elif text != "Hold":
                await self.complete(ws, sid, session, receipt)
            return receipt
        if method == "session.events.since":
            return {"events": [e for e in session["events"] if e["seq"] > params["last_sequence"]],
                    "replay_epoch": "current",
                    "last_sequence": len(session["events"]), "snapshot_required": False}
        if method == "prompt.receipt":
            receipt = next(r for r in session["receipts"].values() if r["admission_id"] == params["admission_id"])
            return receipt if params.get("include_result") else {k: v for k, v in receipt.items() if k != "result"}
        if method == "prompt.cancel":
            receipt = next(r for r in session["receipts"].values() if r["admission_id"] == params["admission_id"])
            if receipt["status"] == "queued":
                receipt.update(status="terminal", outcome="cancelled")
            else:
                await self.complete(ws, sid, session, receipt, "interrupted")
            return receipt
        if method == "approval.respond":
            assert params["prompt_id"] == "request" and params["execution_generation"] == 2
            assert params["choice"] == "once"
            session["prompts"] = []
            receipt = next(iter(session["receipts"].values()))
            await self.complete(ws, sid, session, receipt)
            return {}
        raise AssertionError(method)


@pytest.fixture
def upstream():
    gateway = GatewayFixture()
    with listen(gateway.app) as address:
        yield gateway, address + "/gateway"


def client(address):
    return httpx.Client(base_url=address, headers={"Authorization": "Bearer valid-operator"}, timeout=8)


def request(operation, params):
    return {"type": operation, "params": params}


def submission(text, thread_id=None, attachments=()):
    content = {"input": {"content": [{"type": "input_text", "text": text}],
                         "attachments": list(attachments), "inference_options": {}}}
    if thread_id:
        return request("threads.add_user_message", content | {"thread_id": thread_id})
    return request("threads.create", content)


def action(thread_id, name, payload=None, item_id=None):
    return request("threads.custom_action", {"thread_id": thread_id, "item_id": item_id,
                                            "action": {"type": "hermes." + name, "payload": payload}})


def frames(response):
    response.raise_for_status()
    for line in response.iter_lines():
        if line.startswith("data:"):
            yield json.loads(line[5:])


def created(events):
    return next(e["thread"]["id"] for e in events if e["type"] == "thread.created")


def test_native_history_survives_adapter_restart(upstream):
    gateway, address = upstream
    payload = submission("A question")
    headers = {"X-Submission-ID": "exact-send-key"}
    with listen(create_app(NativeGateway(address))) as adapter, client(adapter) as browser:
        events = list(frames(browser.post("/chatkit", json=payload, headers=headers)))
        sid = created(events)
        assert any(e.get("item", {}).get("id") == "msg_2" for e in events)
        user_id = next(e["item"]["id"] for e in events if e.get("item", {}).get("type") == "user_message")
    with listen(create_app(NativeGateway(address))) as adapter, client(adapter) as browser:
        assert created(frames(browser.post("/chatkit", json=payload, headers=headers))) == sid
        detail = browser.post("/chatkit", json=request("threads.get_by_id", {"thread_id": sid})).json()
        # The user message keeps the ID the stream gave it; the answer is its saved row.
        assert [item["id"] for item in detail["items"]["data"]] == [user_id, "msg_2"]
        response = browser.post("/chatkit", json=submission("Different text", sid), headers=headers)
        assert response.status_code == 409
        assert len(gateway.sessions[sid]["receipts"]) == 1
        renamed = browser.post("/chatkit", json=request("threads.update", {"thread_id": sid, "title": "New"}))
        assert renamed.json()["title"] == "New"
        browser.post("/chatkit", json=request("threads.delete", {"thread_id": sid})).raise_for_status()
        assert browser.post("/chatkit", json=request("threads.get_by_id", {"thread_id": sid})).status_code == 404
        assert len(gateway.sessions[sid]["rows"]) == 2


def test_retry_rewinds_and_answers_once(upstream):
    gateway, address = upstream
    with listen(create_app(NativeGateway(address))) as adapter, client(adapter) as browser:
        events = list(frames(browser.post("/chatkit", json=submission("A question"),
                                          headers={"X-Submission-ID": "send-key"})))
        sid = created(events)
        user_id = next(e["item"]["id"] for e in events if e.get("item", {}).get("type") == "user_message")
        retry = request("threads.retry_after_item", {"thread_id": sid, "item_id": user_id})
        assert browser.post("/chatkit", json=retry).status_code == 400  # a retry needs its own key
        for _ in range(2):  # the resend of the same retry follows it, it does not rewind again
            list(frames(browser.post("/chatkit", json=retry, headers={"X-Submission-ID": "retry-key"})))
        rows = gateway.sessions[sid]["rows"]
        assert [row["role"] for row in rows] == ["user", "assistant"]
        assert len(gateway.sessions[sid]["receipts"]) == 2
        detail = browser.post("/chatkit", json=request("threads.get_by_id", {"thread_id": sid})).json()
        assert detail["items"]["data"][0]["id"] == user_id
        gateway.sessions[sid]["receipts"]["busy"] = {"admission_id": "busy", "status": "started",
                                                     "input_id": "busy", "text": "Hold"}
        busy = browser.post("/chatkit", json=retry, headers={"X-Submission-ID": "another-key"})
        assert busy.status_code == 409


def test_disconnect_resume_and_stop(upstream):
    gateway, address = upstream
    with listen(create_app(NativeGateway(address))) as adapter, client(adapter) as browser:
        with browser.stream("POST", "/chatkit", json=submission("Hold"), headers={"X-Submission-ID": "hold"}) as response:
            events = frames(response)
            sid = created(events)
            turn = next(e["data"]["turn_id"] for e in events if e["type"] == "client_effect")
            assert next(e["item"]["content"][0]["text"] for e in events if e["type"] == "thread.item.added") == "Synthetic "
        with browser.stream("POST", "/chatkit", json=action(sid, "resume")) as response:
            replay = frames(response)
            partial = next(e["item"]["content"][0]["text"] for e in replay
                           if e["type"] == "thread.item.added" and e["item"]["type"] == "assistant_message")
            assert partial == "Synthetic "
            stale = list(frames(browser.post("/chatkit", json=action(sid, "stop", {"turn_id": "stale"}))))
            assert any(e.get("message") == "That turn has already settled." for e in stale)
            list(frames(browser.post("/chatkit", json=action(sid, "stop", {"turn_id": turn}))))
            remaining = list(replay)
            assert any(e.get("data", {}).get("status") == "interrupted" for e in remaining)
            assert not any(e["type"] == "thread.item.done" and e["item"]["type"] == "assistant_message"
                           for e in remaining)
    assert [method for method, _ in gateway.calls].count("prompt.cancel") == 1


def test_webapp_auth(upstream):
    gateway, address = upstream
    with listen(create_app(NativeGateway(address))) as adapter, client(adapter) as browser:
        payload = request("threads.list", {})
        assert browser.post("/chatkit", json=payload, headers={"Authorization": "Bearer invalid"}).status_code == 401
        # A refused credential never gets its body read: this body would otherwise get a 400.
        assert browser.post("/chatkit", content=b"not json", headers={"Authorization": "Bearer invalid"}
                            ).status_code == 401
        assert not gateway.calls
        assert browser.post("/chatkit", json=payload).status_code == 200
        assert gateway.calls[0][0] == "client.capabilities"
        assert {params["scope"] for method, params in gateway.calls if method == "session.list"} == {"live", "stored"}


def test_native_approval_is_generation_bound(upstream):
    _, address = upstream
    with listen(create_app(NativeGateway(address))) as adapter, client(adapter) as browser:
        events = list(frames(browser.post("/chatkit", json=submission("Approval"),
                                          headers={"X-Submission-ID": "approval"})))
        sid = created(events)
        widget = next(e["item"] for e in events if e.get("item", {}).get("id", "").startswith("approval_"))
        assert browser.post("/chatkit", json=action(sid, "approve", {"choice": "once"}, "stale")).status_code == 404
        approved = list(frames(browser.post("/chatkit", json=action(sid, "approve", {"choice": "once"}, widget["id"]))))
        assert any(e.get("data", {}).get("status") == "completed" for e in approved)


@pytest.mark.parametrize("action_type", ["stop", "resume"])
def test_settled_approval_card_is_removed(upstream, action_type):
    gateway, address = upstream
    with listen(create_app(NativeGateway(address))) as adapter, client(adapter) as browser:
        initial = list(frames(browser.post("/chatkit", json=submission("Approval"),
                                           headers={"X-Submission-ID": "approval"})))
        sid = created(initial)
        state = next(e["data"] for e in initial if e.get("data", {}).get("status") == "waiting_for_approval")
        assert any(e.get("item", {}).get("id") == state["approval_id"] for e in initial)
        if action_type == "resume":
            choice = action(sid, "approve", {"choice": "once"}, state["approval_id"])
            browser.post("/chatkit", json=choice).raise_for_status()
        payload = {"turn_id": state["turn_id"], "approval_id": state["approval_id"]}
        events = list(frames(browser.post("/chatkit", json=action(sid, action_type, payload))))
        assert any(e["type"] == "thread.item.removed" and e["item_id"] == state["approval_id"] for e in events)
        assert not any(e.get("item", {}).get("type") == "widget" for e in events)
        controls = [method for method, _ in gateway.calls if method in {"approval.respond", "prompt.cancel"}]
        assert controls == ["prompt.cancel" if action_type == "stop" else "approval.respond"]


def test_stop_card_stops_its_turn(upstream):
    gateway, address = upstream
    with listen(create_app(NativeGateway(address))) as adapter, client(adapter) as browser:
        with browser.stream("POST", "/chatkit", json=submission("Hold"), headers={"X-Submission-ID": "hold"}) as r:
            events = frames(r)
            sid = created(events)
            card = next(e["item"] for e in events if e.get("item", {}).get("id", "").startswith("stop_"))
        button = card["widget"]["children"][1]["children"][0]
        click = request("threads.custom_action", {"thread_id": sid, "item_id": card["id"],
                                                  "action": button["onClickAction"]})
        stopped = list(frames(browser.post("/chatkit", json=click)))
        assert any(e.get("type") == "thread.item.removed" and e["item_id"] == card["id"] for e in stopped)
        assert any(e.get("data", {}).get("status") == "interrupted" for e in stopped)
    assert [method for method, _ in gateway.calls].count("prompt.cancel") == 1


def test_reconnect_reconciles_user_message_with_history(upstream):
    gateway, address = upstream
    with listen(create_app(NativeGateway(address))) as adapter, client(adapter) as browser:
        with browser.stream("POST", "/chatkit", json=submission("Hold"), headers={"X-Submission-ID": "hold"}) as r:
            events = frames(r)
            sid = created(events)
            turn = next(e["data"]["turn_id"] for e in events if e["type"] == "client_effect")
        gateway.finish_on = "session.events.since"
        resumed = list(frames(browser.post("/chatkit", json=action(sid, "resume", {"turn_id": turn}))))
        history = browser.post("/chatkit", json=request("threads.get_by_id", {"thread_id": sid})).json()
        live = [e["item"]["id"] for e in resumed if e.get("item", {}).get("type") == "user_message"]
        users = [row["id"] for row in history["items"]["data"] if row["type"] == "user_message"]
        assert live == users and len(users) == 1 and users[0].startswith("user_")


def test_finish_between_history_and_reconnect(upstream):
    gateway, address = upstream
    with listen(create_app(NativeGateway(address))) as adapter, client(adapter) as browser:
        with browser.stream("POST", "/chatkit", json=submission("Hold"), headers={"X-Submission-ID": "hold"}) as r:
            events = frames(r)
            sid = created(events)
            turn = next(e["data"]["turn_id"] for e in events if e["type"] == "client_effect")
        history = request("threads.get_by_id", {"thread_id": sid})
        # While the turn runs, a reopened thread shows the answer so far and a card to follow or stop it.
        items = browser.post("/chatkit", json=history).json()["items"]["data"]
        assert [item["id"] for item in items] == [f"draft_{turn}", f"stop_{turn}"]
        assert items[0]["type"] == "assistant_message" and items[0]["content"][0]["text"]
        labels = [b["label"] for b in items[1]["widget"]["children"][1]["children"]]
        assert labels == ["Show live answer", "Stop"]
        gateway.finish_on = "session.resume"
        resumed = list(frames(browser.post("/chatkit", json=action(sid, "resume", {"turn_id": turn}))))
        final = [e["item"]["id"] for e in resumed if e.get("item", {}).get("type") == "assistant_message"]
        assert final == ["msg_2"]
        assert any(e.get("data", {}).get("status") == "completed" for e in resumed)


def test_completion_without_text_uses_saved_answer(upstream):
    gateway, address = upstream
    gateway.finish_on = "session.events.since"
    gateway.omit_completion_text = True
    with listen(create_app(NativeGateway(address))) as adapter, client(adapter) as browser:
        response = browser.post("/chatkit", json=submission("Hold"), headers={"X-Submission-ID": "hold"})
        events = list(frames(response))
        final = [e["item"] for e in events
                 if e["type"] == "thread.item.done" and e["item"]["type"] == "assistant_message"]
        assert [(item["id"], item["content"][0]["text"]) for item in final] == [
            ("msg_2", "Synthetic gateway fixture reply"),
        ]
        assert any(e["type"] == "thread.item.removed" for e in events)


def test_queue_and_stop_exact_turn(upstream):
    gateway, address = upstream
    with listen(create_app(NativeGateway(address))) as adapter, client(adapter) as browser:
        with browser.stream("POST", "/chatkit", json=submission("Hold"), headers={"X-Submission-ID": "first"}) as r:
            events = frames(r)
            sid = created(events)
            first = next(e["data"]["turn_id"] for e in events if e["type"] == "client_effect")
        with browser.stream("POST", "/chatkit", json=submission("Hold", sid),
                            headers={"X-Submission-ID": "second"}) as r:
            queued = next(e["data"] for e in frames(r) if e["type"] == "client_effect")
            assert queued["status"] == "queued"
        stopped = list(frames(browser.post("/chatkit", json=action(sid, "stop", {"turn_id": queued["turn_id"]}))))
        assert any(e.get("data", {}).get("status") == "cancelled" for e in stopped)
        receipts = list(gateway.sessions[sid]["receipts"].values())
        assert [(r["admission_id"], r["status"]) for r in receipts] == [
            (first, "started"), (queued["turn_id"], "terminal"),
        ]


@pytest.mark.parametrize("url", ["http://example.com", "https://user:password@example.com", "https://example.com/?q=secret"])
def test_rejects_unsafe_upstream_url(url):
    with pytest.raises(ValueError):
        upstream_url(url)


PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==")


def test_image_upload_and_send(upstream):
    gateway, address = upstream
    upload = {"file": ("dot.png", PNG, "image/png")}
    with listen(create_app(NativeGateway(address))) as adapter, client(adapter) as browser:
        assert browser.post("/chatkit/attachments", files=upload, headers={"Authorization": "Bearer invalid"}
                            ).status_code == 401
        # A bad credential is refused before the body is read: this body would otherwise get a 400.
        assert browser.post("/chatkit/attachments", content=b"not multipart",
                            headers={"Authorization": "Bearer invalid", "Content-Type": "text/plain"}
                            ).status_code == 401
        assert browser.post("/chatkit/attachments", files={"file": ("a.txt", b"hello", "image/png")}
                            ).status_code == 415
        assert not gateway.images
        attachment = browser.post("/chatkit/attachments", files=upload).json()
        assert attachment["type"] == "file" and attachment["name"] == "dot.png"
        assert attachment["mime_type"] == "image/png"
        [(path, (header, data))] = gateway.images.items()
        assert header == "data:image/png;base64" and data == PNG
    with listen(create_app(NativeGateway(address))) as adapter, client(adapter) as browser:
        forged = submission("What is this?", attachments=["img_forged"])
        assert browser.post("/chatkit", json=forged, headers={"X-Submission-ID": "forged"}).status_code == 400
        assert not any(method == "prompt.submit" for method, _ in gateway.calls)
        payload = submission("What is this?", attachments=[attachment["id"]])
        events = list(frames(browser.post("/chatkit", json=payload, headers={"X-Submission-ID": "image"})))
        sid = created(events)
        sent = next(e["item"] for e in events if e["type"] == "thread.item.done" and e["item"]["type"] == "user_message")
        assert [a["id"] for a in sent["attachments"]] == [attachment["id"]]
        [submit] = [params for method, params in gateway.calls if method == "prompt.submit"]
        assert submit["attachments"] == [{"path": path, "mime": "image/png"}]
        detail = browser.post("/chatkit", json=request("threads.get_by_id", {"thread_id": sid})).json()
        user = detail["items"]["data"][0]
        assert user["content"] == [{"type": "input_text", "text": "What is this?"}]
        assert [a["name"] for a in user["attachments"]] == [path.rsplit("/", 1)[-1]]
