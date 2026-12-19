"""Paired offline chat completions over HTTP with real Hermes persistence and tools.

Run with a provisioned developer Python. Each trial uses a new process, temporary
profile and synthetic data. Print raw timings in milliseconds as JSON lines.
"""

import argparse
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time


MODEL = "gpt-4.1"
CASES = {"first": (0, 0), "short": (0, 12), "history": (1000, 8), "clean": (1000, 8), "gateway": (0, 0)}
clock = time.monotonic_ns


def scenario(name):
    history, rounds = CASES[name]
    pieces = ["Ready"] + ([" now"] * 11 if name == "gateway" else [])
    prompt = "Read the numbered sample files in order and acknowledge." if rounds else "Acknowledge that you are ready."
    return dict(name=name, history=history, rounds=rounds, pieces=pieces, answer="".join(pieces),
                turns=6 if name == "gateway" else 2, prompt=prompt)


class ReplayServer(ThreadingHTTPServer):
    failed: bool
    auxiliary: int
    case: dict
    times: list[tuple[int, int]]
    prefix: tuple

    def handle_error(self, request, client_address):
        self.failed = True
        super().handle_error(request, client_address)


class Provider(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except ConnectionResetError:
            self.close_connection = True  # The SDK can close an idle stream immediately after [DONE].

    def reply(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(dict(object="list", data=[dict(id=MODEL, object="model")]))

    def do_POST(self):
        assert isinstance(self.server, ReplayServer)
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        received = clock()
        request = json.loads(raw)
        case = self.server.case
        if not request.get("stream"):
            self.server.auxiliary += 1
            self.reply(dict(id="chatcmpl-title", object="chat.completion", model=MODEL, created=1710000000,
                            choices=[dict(index=0, message=dict(role="assistant", content="Replay session title"),
                                          finish_reason="stop")], usage=dict(prompt_tokens=80, completion_tokens=3,
                                                                            total_tokens=83)))
            return
        messages = request["messages"]
        last = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
        if last < 0 or case["prompt"] not in str(messages[last]["content"]):
            # Hermes may also stream a background memory review on tool-heavy turns.
            self.server.auxiliary += 1
            self.start_stream()
            self.emit(dict(role="assistant", content="No changes needed."))
            self.emit({}, "stop")
            self.finish_stream()
            return
        assert request["model"] == MODEL
        tools = request.get("tools", [])
        results = [m for m in messages[last + 1:] if m["role"] == "tool"]
        n = len(results)
        assert n == len(self.server.times) % (case["rounds"] + 1)
        assert all(f"fixture-value-{i:03}" in str(m["content"]) for i, m in enumerate(results))
        prefix = (messages[:last + 1], tools)
        if n == 0:
            self.server.prefix = prefix
        assert prefix == self.server.prefix
        self.start_stream()
        if n < case["rounds"]:
            assert "read_file" in [t["function"]["name"] for t in tools]
            call = dict(index=0, id=f"call_{len(self.server.times)+1}_0", type="function",
                        function=dict(name="read_file", arguments=json.dumps(dict(path=f"sample{n}.txt"))))
            self.emit(dict(role="assistant", tool_calls=[call]))
            reason = "tool_calls"
        else:
            for i, piece in enumerate(case["pieces"]):
                if i:
                    time.sleep(0.010)
                self.emit(dict(content=piece) if i else dict(role="assistant", content=piece))
            reason = "stop"
        size = max(1, len(raw) // 5)
        self.emit({}, reason, dict(prompt_tokens=size, completion_tokens=12, total_tokens=size+12))
        self.finish_stream()
        self.server.times.append((received, clock()))

    def start_stream(self):
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def finish_stream(self):
        self.send_chunk("[DONE]")
        self.wfile.write(b"0\r\n\r\n")

    def send_chunk(self, text):
        chunk = ("data: " + text + "\n\n").encode()
        self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")

    def emit(self, delta, finish=None, usage=None):
        frame = dict(id="chatcmpl-local", model=MODEL, object="chat.completion.chunk", created=1710000000,
                     choices=[dict(index=0, delta=delta, finish_reason=finish)])
        if usage:
            frame["usage"] = usage
        self.send_chunk(json.dumps(frame))


def agent_turns(case, mark):
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    db = open_persistence(profile_scope(), eager=True)
    agent = AIAgent(base_url=case["url"], api_key="fixture", model=MODEL, provider="custom",
                    api_mode="chat_completions", quiet_mode=True, platform="cli", persistence=db,
                    stream_delta_callback=lambda text, *a, **kw: mark("delta", text) if text else None,
                    tool_start_callback=lambda *a, **kw: mark("tool"),
                    tool_complete_callback=lambda *a, **kw: mark("done"), max_iterations=80)
    history = [dict(role="assistant" if i % 2 else "user", content=f"Row {i} " + "normal text " * 16)
               for i in range(case["history"])]
    if case["name"] == "clean":
        for row in history:
            row["content"] = row["content"].strip()
    try:
        for _ in range(case["turns"]):
            mark("submit")
            response = agent.run_conversation(case["prompt"], conversation_history=history)
            mark("complete")
            assert response.get("completed", True) and response["final_response"].strip() == case["answer"]
            history = response["messages"]
    finally:
        agent.close()
        db.close()


async def gateway_turns(case, mark):
    import websockets
    from gateway.run import GatewayRunner
    from gateway.run_api import start_gateway_api, stop_gateway_api
    from gateway.session_authority import initialize_session_authority
    from hermes_cli import web_server

    runner = GatewayRunner()
    await runner._warm_turn_prerequisites()
    assert runner._sdk_warmup_task is not None
    await runner._sdk_warmup_task
    await initialize_session_authority(runner, profile_id=os.environ["HERMES_HOME"], instance_id="replay")
    api = await start_gateway_api(runner)
    try:
        url = api.api_origin.replace("http:", "ws:") + "/api/ws?token=" + web_server._SESSION_TOKEN
        async with websockets.connect(url, max_size=16 << 20) as ws:
            async def send(idx, method, **params):
                await ws.send(json.dumps(dict(jsonrpc="2.0", id=idx, method=method, params=params)))

            async def receive():
                frame = json.loads(await asyncio.wait_for(ws.recv(), 20))
                assert "error" not in frame
                return frame

            await send(1, "session.create", source="gui", request_id="create1", cwd=os.getcwd())
            while (frame := await receive()).get("id") != 1:
                continue
            sid = frame["result"]["session_id"]
            for i in range(case["turns"]):
                mark("submit")
                await send(i+2, "prompt.submit", session_id=sid, input_id=f"turn-{i}", text=case["prompt"])
                while True:
                    frame = await receive()
                    params = frame.get("params", frame)
                    name = params.get("type", frame.get("method"))
                    text = params.get("payload", {}).get("text")
                    if name == "message.delta" and text:
                        mark("delta", text)
                    if name == "message.complete":
                        mark("complete")
                        break
            await send(1000, "session.resume", session_id=sid)
            while (await receive()).get("id") != 1000:
                continue
    finally:
        await stop_gateway_api(api)


def worker(case):
    events = []
    denied = []

    def guard(name, args):
        if name in ("socket.connect", "socket.getaddrinfo"):
            addr = args[1] if name == "socket.connect" else args[0]
            host = addr[0] if isinstance(addr, tuple) else addr
            if host not in ("127.0.0.1", "::1", "localhost", None):
                denied.append(host)
                raise OSError("offline replay")

    def mark(event, value=None):
        events.append((clock(), event, value))

    sys.addaudithook(guard)
    if case["name"] == "gateway":
        asyncio.run(gateway_turns(case, mark))
    else:
        agent_turns(case, mark)
    assert not denied
    (Path.home() / "events.json").write_text(json.dumps(events))


def summarize(case, launch, times, events):
    def stamps(name):
        return [t for t, event, _ in events if event == name]

    width = case["rounds"] + 1
    assert len(times) == width * case["turns"]
    assert len(stamps("tool")) == len(stamps("done")) == case["turns"] * case["rounds"]
    assert len(stamps("submit")) == len(stamps("complete")) == case["turns"]
    metrics = dict(launch_visible=(stamps("delta")[0]-launch)/1e6, warm_visible=[], warm_complete=[],
                   warm_next_gap=[], warm_tail=[])
    for i, (start, end) in enumerate(zip(stamps("submit"), stamps("complete"))):
        chunks = [(t, text) for t, event, text in events if start < t < end and event == "delta"]
        assert "".join(text for _, text in chunks).strip() == case["answer"]
        if i:
            rows = times[i*width:(i+1)*width]
            metrics["warm_visible"].append((chunks[0][0]-start)/1e6)
            metrics["warm_complete"].append((end-start)/1e6)
            metrics["warm_tail"].append((end-rows[-1][1])/1e6)
            metrics["warm_next_gap"].extend((b[0]-a[1])/1e6 for a, b in pairwise(rows[1:]))
    return {k: statistics.median(v) if isinstance(v, list) else v for k,v in metrics.items() if v}


def trial(repo, case):
    with tempfile.TemporaryDirectory() as tmp, ReplayServer(("127.0.0.1", 0), Provider) as server:
        home = Path(tmp)
        cwd, profile = home / "project", home / "profile"
        cwd.mkdir()
        profile.mkdir()
        for i in range(case["rounds"]):
            (cwd / f"sample{i}.txt").write_text(f"fixture-value-{i:03}\n")
        url = f"http://127.0.0.1:{server.server_port}/v1"
        config = dict(default=MODEL, base_url=url, provider="custom", api_key="fixture", context_length=1000000)
        (profile / "config.yaml").write_text(json.dumps(dict(model=config)))
        server.case, server.times = case, []
        server.failed, server.auxiliary = False, 0
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        env = dict(PATH=os.environ["PATH"], HOME=tmp, HERMES_HOME=str(profile), HERMES_RUNTIME_DIR=str(home/"runtime"),
                   PYTHONPATH=str(repo), PYTHONNOUSERSITE="1", LANG="en_US.UTF-8", TERM="dumb", NO_COLOR="1",
                   OPENAI_API_KEY="fixture", OPENAI_BASE_URL=url, NO_PROXY="localhost,127.0.0.1",
                   HTTPS_PROXY="http://127.0.0.1:1", HTTP_PROXY="http://127.0.0.1:1")
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", json.dumps(dict(case, url=url))]
        launch = clock()
        try:
            subprocess.run(cmd, cwd=cwd, env=env, check=True, stdout=subprocess.DEVNULL, timeout=75)
        finally:
            server.shutdown()
        assert not server.failed, "loopback fixture failed"
        return summarize(case, launch, server.times, json.loads((home / "events.json").read_text())), server.auxiliary


def main():
    if not __debug__:
        raise RuntimeError("replay requires assertions")
    if sys.argv[1:2] == ["--worker"]:
        worker(json.loads(sys.argv[2]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--pairs", type=int, default=7)
    args = parser.parse_args()
    roots = [path.resolve() for path in args.roots]
    if not all((root / "run_agent.py").is_file() for root in roots):
        parser.error("supply Hermes checkout roots")
    for i in range(args.pairs):
        for root in (reversed(roots) if i % 2 else roots):
            metrics, auxiliary = trial(root, scenario(args.case))
            print(json.dumps(dict(case=args.case, repo=str(root), pair=i, auxiliary=auxiliary, ms=metrics)), flush=True)


if __name__ == "__main__":
    main()
