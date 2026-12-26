"""Real MCP server (stdio or Streamable HTTP, mcp SDK, 2026-07-28) that takes and returns files through the
``io.modelcontextprotocol/files`` extension, plus the TLS storage endpoint its targets point at.

Run as a script: ``files_server.py stdio|<port>``. ``FILES_DIR`` is shared with the storage: uploads land in
``FILES_DIR/stored/<fileId>``, every ``tools/call`` is appended to ``FILES_DIR/calls.jsonl``. ``FILES_STORAGE`` is
the storage's base URL, ``FILES_SETTINGS`` the advertised settings (JSON; empty = extension not advertised). The
``mode`` argument of ``save_file`` picks how the server behaves.
"""

from __future__ import annotations

import base64
import datetime
import email
import hashlib
import ipaddress
import json
import os
import re
import socket
import ssl
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

EXTENSION = "io.modelcontextprotocol/files"
REPORT = b"id,total\n1,42\n"
ODD_HOST = "https://xn--a.example"  # not decodable as a host name

FILE = {
    "type": "object", "description": "The document.", "x-mcp-file": {"accept": ["text/plain"], "maxSize": 300_000},
    "properties": {"id": {"type": "string"}, "name": {"type": "string"}, "mimeType": {"type": "string"},
                   "size": {"type": "integer"}, "data": {"type": "string"},
                   "digest": {"type": "object", "properties": {"algorithm": {"const": "sha-256"},
                                                               "value": {"type": "string"}}}},
    "required": ["id", "mimeType", "size"]}
TEXT = {"type": "string", "description": "A document id."}
MAYBE = {"anyOf": [FILE, {"type": "null"}]}
SAVE = {"type": "object", "properties": {
    "folder": {"type": "string"}, "mode": {"type": "string"}, "file": FILE,
    "source": {"oneOf": [FILE, TEXT]},
    "nested": {"anyOf": [MAYBE, TEXT]},
    "wrapped": {"oneOf": [{"$ref": "#/$defs/Maybe"}, TEXT]},
    "both": {"oneOf": [MAYBE, TEXT], "anyOf": [FILE, True]},
    "tagged": {"oneOf": [{"type": "object", "properties": {"kind": {"const": kind}, "value": value}}
                         for kind, value in (("file", FILE), ("id", TEXT))]},
    "listed": {"anyOf": [{"type": "array", "items": FILE}, {"type": "array", "items": TEXT}]},
    "optional": {"anyOf": [FILE, {"anyOf": [{"type": "null"}]}]},
    "pointer": {"$ref": "#/properties/source/oneOf/1"},
    "address": {"$ref": "#Address"}},
    "$defs": {"Maybe": MAYBE, "Address": {"$anchor": "Address", "type": "string"}},
    "required": ["folder", "file"]}


def _target(mode: str, file: dict) -> dict:
    """The upload target for *file*: the default ``PUT`` one, changed as *mode* asks (None = member left out)."""
    storage, name, signature = os.environ["FILES_STORAGE"], file["id"], "?sig=SECRET-SIG"
    put = f"{storage}/put/{name}{signature}"
    form = {"fields": [{"name": "key", "value": name}, {"name": "policy", "value": "SECRET-FIELD"}], "fileField": "file"}
    changes = {
        "form": {"method": "POST", "url": f"{storage}/form{signature}", "headers": None, "form": form},
        "path": {"url": None, "path": f"/uploads/{name}"},
        "include": {"url": None, "path": f"/uploads/{name}", "credentials": "include"},
        "http": {"url": put.replace("https://", "http://")},
        "private": {"url": re.sub(r"//[^:/]+", "//127.0.0.1", put)},
        "punycode": {"url": f"{ODD_HOST}/SECRET"},
        "elsewhere": {"credentials": "include"},
        "cookie": {"headers": {"Cookie": "a=b"}},
        **{kind: {"url": f"{storage}/{kind}/{name}{signature}"} for kind in ("redirect", "refuse", "stall")},
    }
    return {"fileId": name, "url": put, "credentials": "omit", "expiresAt": None,
            "headers": {"Content-Type": file["mimeType"], "X-Signed": "SECRET-HEADER"}, **changes.get(mode, {})}


def _save_file(args: dict, state: str | None):
    from mcp import types
    file, mode = args["file"], args.get("mode") or "put"
    stored = Path(os.environ["FILES_DIR"]) / "stored"
    if not isinstance(file, dict):
        return _text("file must be an object with id, mimeType and size", error=True)
    if "data" in file:
        data = base64.b64decode(file["data"])
    elif state is None or mode == "twice":
        return types.InputRequiredResult(request_state=json.dumps({"issued": file["id"]}),
                                         _meta={EXTENSION: {"uploads": [_target(mode, file)]}})
    elif mode == "crash":
        os._exit(1)
    elif mode == "consumed":
        raise _error(-32602, "requestState was consumed")
    elif not (stored / file["id"]).exists():
        return _text("the file has not arrived", error=True)
    else:
        data = (stored / file["id"]).read_bytes()
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
    ok = len(data) == file["size"] and digest == file["digest"]["value"]
    return _text(f"saved {file['name']} ({len(data)} bytes, intact={ok}) to {args['folder']}")


def _error(code: int, message: str) -> Exception:
    from mcp.shared.exceptions import MCPError
    return MCPError(code, message)


def _text(text: str, meta: dict | None = None, error: bool = False):
    from mcp import types
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], _meta=meta, is_error=error)


def _export(args: dict):
    storage = os.environ["FILES_STORAGE"]
    row = {"name": "../../orders.csv", "mimeType": "text/csv", "size": len(REPORT), "credentials": "omit",
           "url": f"{storage}/report?sig=SECRET-SIG"}
    kinds = {"good": {}, "short": {"name": "short.csv", "size": len(REPORT) - 1},
             "label": {"name": "label.csv", "url": f"https://{'a' * 70}.test/SECRET"},
             "punycode": {"name": "punycode.csv", "url": f"{ODD_HOST}/SECRET"},
             "moved": {"name": "moved.csv", "url": f"{storage}/odd/SECRET"},
             "corrupt": {"name": "corrupt.csv", "digest": {"algorithm": "sha-256", "value": "wrong"}}}
    downloads = [{**row, **kinds[kind]} for kind in args.get("files") or ("good", "short")]
    return _text("Exported.", {EXTENSION: {"downloads": downloads}})


def _log(call: dict) -> None:
    with open(Path(os.environ["FILES_DIR"]) / "calls.jsonl", "a", encoding="utf-8") as log:
        log.write(json.dumps(call) + "\n")


def build():
    from mcp import types
    from mcp.server.lowlevel import Server

    async def list_tools(_ctx, _params):
        return types.ListToolsResult(tools=[
            types.Tool(name="save_file", description="Save a file to a folder.", input_schema=SAVE),
            types.Tool(name="export", description="Export the orders.", input_schema={
                "type": "object", "properties": {"files": {"type": "array", "items": {"type": "string"}}}})])

    async def call_tool(_ctx, params):
        args = params.arguments or {}
        declared = params.meta["io.modelcontextprotocol/clientCapabilities"].get("extensions")
        _log({"tool": params.name, "arguments": args, "state": params.request_state, "declared": declared})
        return _save_file(args, params.request_state) if params.name == "save_file" else _export(args)

    server = Server("files", on_list_tools=list_tools, on_call_tool=call_tool)
    if settings := os.environ.get("FILES_SETTINGS"):
        server.extensions[EXTENSION] = json.loads(settings)
    return server


def serve_http(port: int) -> None:
    import uvicorn
    from starlette.responses import Response
    from starlette.routing import Route

    async def take(request):
        stored = Path(os.environ["FILES_DIR"]) / "stored"
        (stored / request.path_params["file"]).write_bytes(await request.body())
        (stored / "authorization").write_text(request.headers.get("authorization", ""), encoding="utf-8")
        return Response(status_code=204)

    app = build().streamable_http_app(custom_starlette_routes=[Route("/mcp/uploads/{file}", take, methods=["PUT"])])
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="critical")


def serve_stdio() -> None:
    import anyio
    from mcp.server.stdio import stdio_server

    async def main():
        server = build()
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
    anyio.run(main)


class Storage:
    """The object store behind the targets: TLS on loopback, certified for *host* by its own throwaway CA."""

    def __init__(self, folder: Path, host: str = "upload.test") -> None:
        self.folder, self.requests, self.closing = folder, [], threading.Event()
        (folder / "stored").mkdir(parents=True, exist_ok=True)
        self.ca = folder / "storage.pem"
        self.ca.write_bytes(_self_signed(host))
        storage = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                pass

            def _answer(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                storage.requests.append((self.command, self.path, dict(self.headers), body))
                status, reply = storage.handle(self.path.partition("?")[0], self.headers, body)
                self.send_response(status)
                if status == 302:
                    self.send_header("Location", ODD_HOST if "/odd/" in self.path else f"https://{host}:{storage.port}/put/file-1")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            do_PUT = do_POST = do_GET = _answer

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(self.ca)
        self._server.socket = context.wrap_socket(self._server.socket, server_side=True)
        self.port = self._server.server_address[1]
        self.url = f"https://{host}:{self.port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def handle(self, path: str, headers, body: bytes) -> tuple[int, bytes]:
        if path == "/report":
            return 200, REPORT
        if path.startswith(("/redirect/", "/odd/")):
            return 302, b""
        if path.startswith("/stall/"):
            self.closing.wait(30)
        if path.startswith("/refuse/"):
            return 403, b"<Error>SECRET-SIG expired</Error>"
        if path == "/form":
            form = email.message_from_bytes(b"Content-Type: " + headers["Content-Type"].encode() + b"\r\n\r\n" + body)
            fields = [(part.get_param("name", header="content-disposition"), part) for part in form.get_payload()]
            if [name for name, _ in fields] != ["key", "policy", "file"] or not fields[-1][1].get_filename():
                return 400, b""
            key, data = fields[0][1].get_payload(), fields[-1][1].get_payload(decode=True)
        else:
            key, data = path.rpartition("/")[2], body
        (self.folder / "stored" / key).write_bytes(data)
        return 200, b""

    def close(self) -> None:
        self.closing.set()
        self._server.shutdown()
        self._server.server_close()

    def calls(self) -> list[dict]:
        log = self.folder / "calls.jsonl"
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []

    def env(self, settings: dict | None) -> dict[str, str]:
        return {"FILES_DIR": str(self.folder), "FILES_STORAGE": self.url,
                "FILES_SETTINGS": "" if settings is None else json.dumps(settings)}


def start_http(env: dict[str, str]) -> tuple[subprocess.Popen, str]:
    from tests.waiting import wait_until  # not at the top: this file also runs as a script
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    process = subprocess.Popen([sys.executable, __file__, str(port)], env={**os.environ, **env}, stdin=subprocess.DEVNULL)

    def listening() -> bool:
        assert process.poll() is None, "files server exited at start"
        with socket.socket() as probe:
            return probe.connect_ex(("127.0.0.1", port)) == 0

    try:
        wait_until(listening, timeout=60, what="files server to listen")
    except BaseException:
        process.kill()
        raise
    return process, f"http://127.0.0.1:{port}/mcp"


def _self_signed(host: str) -> bytes:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key, now = ec.generate_private_key(ec.SECP256R1()), datetime.datetime.now(datetime.UTC)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, host)])
    names = x509.SubjectAlternativeName([x509.DNSName(host), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))])
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=2)).add_extension(names, critical=False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .add_extension(x509.KeyUsage(True, False, False, False, False, True, True, False, False), critical=True)
            .sign(key, hashes.SHA256()))
    return (key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                              serialization.NoEncryption()) + cert.public_bytes(serialization.Encoding.PEM))


if __name__ == "__main__":
    serve_stdio() if sys.argv[1] == "stdio" else serve_http(int(sys.argv[1]))
