"""First-token overhead witness: loaded through PYTHONPATH in the gateway, worker and classic-CLI processes.

Never changes behaviour; it only stamps wall-clock times (``time.time()``, one clock for every process on the
host) into ``$FTO_WITNESS`` as JSON lines, and saves each provider request's exact wire body under
``$FTO_BODIES`` (headers saved with Authorization redacted). Inactive unless ``$FTO_WITNESS`` is set.

Stamps:
  provider side (any process): ``http.call`` with the httpcore trace (connect_tcp / start_tls present = a
    fresh connection, absent = a reused one), ``send_headers``, ``body_sent``, ``resp_headers``, the first
    response chunk and the first chunk that carries model output (``first_output``).
  gateway: ``turn`` = every ``Turn timing`` hop mapped to wall clock.
  classic CLI client: ``cli.submit`` (prompt.submit written to the socket), ``cli.recv_delta`` (first
    message.delta frame read off the socket), ``cli.on_delta`` (first delta handed to the CLI's callback).
"""
import json
import os
import sys
import threading
import time

_PATH = os.environ.get("FTO_WITNESS")
_BODIES = os.environ.get("FTO_BODIES")
_LLM_PATHS = ("/chat/completions", "/messages", "/responses")
_lock = threading.Lock()


def _emit(ev, **fields):
    try:
        line = json.dumps({"ev": ev, "t": time.time(), "pid": os.getpid(), **fields}, default=str)
        with _lock, open(str(_PATH), "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:  # health: allow BLE001,S110 -- a timing witness must never change or break the process it watches
        pass


class OutputDetector:
    """Buffered SSE decoder for one streamed response: ``feed(raw read) -> bool`` is True once a complete
    ``data:`` event carries model output (text, reasoning or a tool call), never for the role-only opener.
    Events are parsed as JSON, so whitespace and event boundaries split across reads don't matter."""

    def __init__(self):
        self.buf = b""
        self.seen = False

    def feed(self, chunk: bytes) -> bool:
        if self.seen:
            return True
        self.buf += chunk
        *lines, self.buf = self.buf.split(b"\n")
        for line in lines:
            line = line.strip()
            if line.startswith(b"data:") and _event_has_output(line[5:].strip()):
                self.seen = True
                self.buf = b""
                return True
        return False


def _event_has_output(data: bytes) -> bool:
    if not data or data == b"[DONE]":
        return False
    try:
        ev = json.loads(data)
    except ValueError:
        return False
    if not isinstance(ev, dict):
        return False
    for choice in ev.get("choices") or []:  # chat completions
        delta = (choice or {}).get("delta") or {}
        if delta.get("tool_calls") or any(delta.get(k) for k in ("content", "reasoning", "reasoning_content")):
            return True
    delta = ev.get("delta")  # Anthropic messages / Responses API shapes
    if isinstance(delta, dict) and any(delta.get(k) for k in ("text", "thinking", "partial_json")):
        return True
    return isinstance(delta, str) and bool(delta)


def _has_output(chunk: bytes) -> bool:
    """One-shot form of ``OutputDetector`` for a single complete buffer."""
    return OutputDetector().feed(chunk if chunk.endswith(b"\n") else chunk + b"\n")


def _patch_httpx(mod):
    cls = mod.HTTPTransport
    orig = cls.handle_request
    if getattr(orig, "_fto", False):
        return
    seq = [0]

    def handle_request(self, request):
        if not request.url.path.endswith(_LLM_PATHS):
            return orig(self, request)
        seq[0] += 1
        rid = f"{os.getpid()}-{int(time.time() * 1000)}-{seq[0]}"
        body = request.read()
        trace = []
        prev = request.extensions.get("trace")

        def cb(name, info, _prev=prev):
            trace.append((name, time.time()))
            if _prev is not None:
                _prev(name, info)
        request.extensions = {**request.extensions, "trace": cb}
        if _BODIES:
            try:
                os.makedirs(_BODIES, exist_ok=True)
                with open(os.path.join(_BODIES, rid + ".body"), "wb") as fh:
                    fh.write(body)
                hdrs = {k: ("<redacted>" if k.lower() in ("authorization", "x-api-key", "api-key") else v)
                        for k, v in request.headers.items()}
                with open(os.path.join(_BODIES, rid + ".json"), "w", encoding="utf-8") as fh:
                    json.dump({"method": request.method, "url": str(request.url), "headers": hdrs}, fh)
            except Exception:  # health: allow BLE001,S110 -- a timing witness must never change or break the process it watches
                pass
        t_call = time.time()
        rec = {"rid": rid, "url": str(request.url), "bytes": len(body), "t_call": t_call,
               "thread": threading.current_thread().name, "argv": " ".join(sys.argv[1:3])}
        try:
            resp = orig(self, request)
        except Exception as exc:
            _emit("http.error", **rec, error=type(exc).__name__, trace=trace)
            raise
        rec["t_resp"] = time.time()
        rec["status"] = resp.status_code
        stream = resp.stream

        class _Stream(mod.SyncByteStream if hasattr(mod, "SyncByteStream") else object):
            def __iter__(self_):
                first = out = None
                detector = OutputDetector()
                try:
                    for chunk in stream:
                        now = time.time()
                        if first is None:
                            first = now
                        if out is None and detector.feed(chunk):
                            out = now
                            _emit("http.call", **rec, trace=trace, first_chunk=first, first_output=out)
                        yield chunk
                finally:
                    if out is None:
                        _emit("http.call", **rec, trace=trace, first_chunk=first, first_output=None)

            def close(self_):
                stream.close()
        resp.stream = _Stream()
        return resp
    setattr(handle_request, "_fto", True)  # noqa: B010 -- a plain function attribute ty cannot see
    cls.handle_request = handle_request


def _patch_turn_trace(mod):
    cls = getattr(mod, "TurnTrace", None)
    if cls is None or getattr(cls.line, "_fto", False):
        return
    orig = cls.line

    def line(self, *a, **k):
        text = orig(self, *a, **k)
        try:
            off = time.time() - time.monotonic()
            _emit("turn", session=getattr(self, "session_id", ""),
                  marks={h: v + off for h, v in self.marks.items()}, notes=dict(getattr(self, "notes", {})),
                  line=text)
        except Exception:  # health: allow BLE001,S110 -- a timing witness must never change or break the process it watches
            pass
        return text
    setattr(line, "_fto", True)  # noqa: B010 -- a plain function attribute ty cannot see
    cls.line = line


def _patch_client(mod):
    cls = mod.GatewayClient
    orig_rpc, orig_deliver = cls.rpc, cls._deliver
    state = {"armed": False}

    async def rpc(self, method, *a, **k):
        if method == "prompt.submit":
            state["armed"] = True
            _emit("cli.submit", session=k.get("session_id"))
        return await orig_rpc(self, method, *a, **k)

    async def _deliver(self, frame, size):
        if state["armed"]:
            p = frame.get("params") if isinstance(frame, dict) else None
            if isinstance(p, dict) and p.get("type") == "message.delta":
                state["armed"] = False
                _emit("cli.recv_delta")
        return await orig_deliver(self, frame, size)
    cls.rpc, cls._deliver = rpc, _deliver


def _patch_agent(mod):
    cls = mod.GatewayAgent
    orig = cls._on_delta
    state = {"last": 0.0}

    def _on_delta(self, payload, *a, **k):
        now = time.time()
        if now - state["last"] > 2.0:  # first delta of a burst = first delta of the turn
            _emit("cli.on_delta")
        state["last"] = now
        return orig(self, payload, *a, **k)
    cls._on_delta = _on_delta
    for value in list(vars(mod).values()):
        if isinstance(value, dict) and value.get("message.delta") is orig:
            value["message.delta"] = _on_delta


_PATCHES = {"httpx": _patch_httpx, "agent.stream_diag": _patch_turn_trace,
            "hermes_cli.gateway_client": _patch_client, "hermes_cli.gateway_agent": _patch_agent}

if _PATH:
    import importlib.abc
    import importlib.machinery

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in _PATCHES:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return spec
            orig = spec.loader.exec_module

            def exec_module(module, _orig=orig, _name=name):
                _orig(module)
                try:
                    _PATCHES[_name](module)
                except Exception as exc:  # health: allow BLE001,S110 -- a failed patch is recorded as witness.patch_failed and the module loads unpatched
                    _emit("witness.patch_failed", module=_name, error=repr(exc))
            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
