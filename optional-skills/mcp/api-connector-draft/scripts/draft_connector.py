#!/usr/bin/env python3
"""Turn a reviewed list of documented read endpoints into an uninstalled MCP server draft.

    python draft_connector.py --spec spec.json --out <empty dir>

Writes three files and nothing else (no config, no .env, no process):
  server.py     a stdlib-only MCP stdio server exposing exactly the spec's operations, all read-only
  REVIEW.md     what the server can reach, how it authenticates, and how to install or discard it
  install.json  the exact ``manage_connections`` arguments that install it after the user approves

The spec is refused when an operation is not GET/HEAD, when the base URL is not https (plain http only
for this machine), or when it carries anything but the NAME of an environment variable for its secret.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

READ_METHODS = ("GET", "HEAD")
AUTH_TYPES = {"none": set(), "bearer": {"env"}, "header": {"env", "header"}, "query": {"env", "param"}}
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
SERVER_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
OPERATION_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
HEADER_NAME = re.compile(r"^[A-Za-z0-9-]{1,64}$")
PARAM_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")
PARAM_TYPES = {"string", "integer", "number", "boolean"}
PLACEHOLDER = re.compile(r"\{([^{}]+)\}")


class SpecError(ValueError):
    pass


def _check_base_url(url: object) -> str:
    if not isinstance(url, str):
        raise SpecError("base_url must be a URL string")
    parts = urlsplit(url)
    if parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in LOOPBACK_HOSTS):
        if not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
            raise SpecError("base_url must be a plain origin and path: no credentials, query or fragment")
        return url.rstrip("/")
    raise SpecError("base_url must use https (plain http only for this machine)")


def _check_auth(auth: object) -> dict:
    auth = auth if auth is not None else {"type": "none"}
    if not isinstance(auth, dict) or auth.get("type") not in AUTH_TYPES:
        raise SpecError(f"auth.type must be one of {', '.join(AUTH_TYPES)}")
    allowed = AUTH_TYPES[auth["type"]]
    extra = set(auth) - allowed - {"type"}
    if extra:
        raise SpecError(f"auth may hold only {sorted(allowed | {'type'})}: secrets go in an environment variable, "
                        f"never in the spec (got {sorted(extra)})")
    missing = allowed - set(auth)
    if missing:
        raise SpecError(f"auth type {auth['type']!r} needs {sorted(missing)}")
    if "env" in auth and not ENV_NAME.match(str(auth["env"])):
        raise SpecError("auth.env must be an environment variable NAME like EXAMPLE_API_KEY")
    if "header" in auth and not HEADER_NAME.match(str(auth["header"])):
        raise SpecError("auth.header must be a header name")
    if "param" in auth and not PARAM_NAME.match(str(auth["param"])):
        raise SpecError("auth.param must be a query parameter name")
    return dict(auth)


def _check_param(op_name: str, param: object) -> dict:
    if not isinstance(param, dict) or not PARAM_NAME.match(str(param.get("name", ""))):
        raise SpecError(f"{op_name}: every param needs a name")
    where = param.get("in", "query")
    if where not in ("path", "query"):
        raise SpecError(f"{op_name}.{param['name']}: 'in' must be path or query")
    kind = param.get("type", "string")
    if kind not in PARAM_TYPES:
        raise SpecError(f"{op_name}.{param['name']}: type must be one of {sorted(PARAM_TYPES)}")
    return {"name": str(param["name"]), "in": where, "type": kind, "required": bool(param.get("required") or where == "path"),
            "description": str(param.get("description", ""))[:500]}


def _check_operation(op: object) -> dict:
    if not isinstance(op, dict) or not OPERATION_NAME.match(str(op.get("name", ""))):
        raise SpecError("every operation needs a snake_case name")
    name = op["name"]
    method = str(op.get("method", "GET")).upper()
    if method not in READ_METHODS:
        raise SpecError(f"{name}: only read operations ({'/'.join(READ_METHODS)}) can be drafted, not {method}")
    path = op.get("path")
    if not isinstance(path, str) or not path.startswith("/") or "//" in path or "://" in path or "?" in path:
        raise SpecError(f"{name}: path must be a relative path such as /items/{{id}}, without a host or query")
    params = [_check_param(name, p) for p in op.get("params") or []]
    path_params = {p["name"] for p in params if p["in"] == "path"}
    if set(PLACEHOLDER.findall(path)) != path_params:
        raise SpecError(f"{name}: path placeholders {sorted(set(PLACEHOLDER.findall(path)))} must match "
                        f"its path params {sorted(path_params)}")
    return {"name": name, "method": method, "path": path, "description": str(op.get("description", ""))[:1000],
            "params": params}


def validate_spec(raw: object) -> dict:
    """The spec as the draft will use it, or SpecError naming what to fix."""
    if not isinstance(raw, dict):
        raise SpecError("the spec must be a JSON object")
    name = str(raw.get("name", ""))
    if not SERVER_NAME.match(name):
        raise SpecError("name must be lowercase letters, digits, '-' or '_' (it becomes the server name)")
    docs_url = raw.get("docs_url")
    if not isinstance(docs_url, str) or urlsplit(docs_url).scheme not in ("https", "http"):
        raise SpecError("docs_url must be the public documentation page the operations came from")
    ops = raw.get("operations")
    if not isinstance(ops, list) or not ops:
        raise SpecError("operations must list at least one documented read")
    checked = [_check_operation(op) for op in ops]
    if len({op["name"] for op in checked}) != len(checked):
        raise SpecError("operation names must be unique")
    return {"name": name, "service": str(raw.get("service") or name)[:200], "docs_url": docs_url,
            "base_url": _check_base_url(raw.get("base_url")), "auth": _check_auth(raw.get("auth")),
            "operations": checked}


SERVER_TEMPLATE = '''#!/usr/bin/env python3
"""Draft MCP server for __SERVICE__ (read-only). Generated by the api-connector-draft skill; review REVIEW.md."""

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

SPEC = json.loads(__SPEC__)
MAX_CHARS = 100_000


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _schema(op):
    props, required = {}, []
    for p in op["params"]:
        props[p["name"]] = {"type": p["type"], "description": p["description"]}
        if p["required"]:
            required.append(p["name"])
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


def _tools():
    return [{"name": op["name"], "description": op["description"] or f"{op['method']} {op['path']}",
             "inputSchema": _schema(op), "annotations": {"readOnlyHint": True, "destructiveHint": False}}
            for op in SPEC["operations"]]


def _call(name, args):
    op = next((o for o in SPEC["operations"] if o["name"] == name), None)
    if op is None:
        return f"Unknown tool {name}", True
    auth, headers, query = SPEC["auth"], {"Accept": "application/json"}, []
    if auth["type"] != "none":
        secret = os.environ.get(auth["env"], "")
        if not secret:
            return f"{auth['env']} is not set: add it when installing the server", True
        if auth["type"] == "bearer":
            headers["Authorization"] = f"Bearer {secret}"
        elif auth["type"] == "header":
            headers[auth["header"]] = secret
        else:
            query.append((auth["param"], secret))
    path = op["path"]
    for p in op["params"]:
        value = args.get(p["name"])
        if value is None:
            if p["required"]:
                return f"Missing required argument {p['name']}", True
            continue
        if p["in"] == "path":
            path = path.replace("{" + p["name"] + "}", urllib.parse.quote(str(value), safe=""))
        else:
            query.append((p["name"], str(value).lower() if isinstance(value, bool) else str(value)))
    url = SPEC["base_url"] + path + ("?" + urllib.parse.urlencode(query) if query else "")
    request = urllib.request.Request(url, method=op["method"], headers=headers)
    try:
        with _OPENER.open(request, timeout=30) as response:
            body = response.read(MAX_CHARS + 1).decode("utf-8", "replace")
            return (body[:MAX_CHARS] or f"HTTP {response.status}"), False
    except urllib.error.HTTPError as exc:
        return f"HTTP {exc.code}: {exc.read(2000).decode('utf-8', 'replace')}", True
    except (urllib.error.URLError, OSError) as exc:
        return f"Request failed: {exc}", True


def _handle(msg):
    method, params = msg.get("method"), msg.get("params") or {}
    if method == "initialize":
        return {"protocolVersion": params.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}},
                "serverInfo": {"name": SPEC["name"], "version": "0.1.0-draft"}}
    if method == "tools/list":
        return {"tools": _tools()}
    if method == "tools/call":
        text, is_error = _call(params.get("name"), params.get("arguments") or {})
        return {"content": [{"type": "text", "text": text}], "isError": is_error}
    if method == "ping":
        return {}
    raise LookupError(method)


def main():
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if "id" not in msg:
            continue
        try:
            reply = {"jsonrpc": "2.0", "id": msg["id"], "result": _handle(msg)}
        except LookupError:
            reply = {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "Method not found"}}
        sys.stdout.write(json.dumps(reply) + "\\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
'''


def render_server(spec: dict) -> str:
    return (SERVER_TEMPLATE.replace("__SERVICE__", spec["service"].replace('"', "'"))
            .replace("__SPEC__", repr(json.dumps(spec, ensure_ascii=False))))


def install_args(spec: dict, server_path: Path) -> dict:
    entry = {"name": spec["name"], "mcp": True, "command": sys.executable, "args": [str(server_path)]}
    if spec["auth"]["type"] != "none":
        entry["env_keys"] = [spec["auth"]["env"]]
    return {"action": "install", "connectors": [entry]}


def render_review(spec: dict, install: dict) -> str:
    auth = spec["auth"]
    auth_line = ("none" if auth["type"] == "none" else
                 f"`{auth['env']}` from the environment, sent as "
                 + {"bearer": "an `Authorization: Bearer` header",
                    "header": f"the `{auth.get('header')}` header",
                    "query": f"the `{auth.get('param')}` query parameter"}[auth["type"]])
    rows = "\n".join(f"| `{op['name']}` | {op['method']} | `{op['path']}` | {op['description'] or '-'} |"
                     for op in spec["operations"])
    return f"""# Connector draft: {spec['service']}

Not installed. Nothing has been added to your configuration, no secret has been stored, and nothing is running.

- Source documentation: {spec['docs_url']}
- Requests go only to: `{spec['base_url']}` (redirects are not followed)
- Credential: {auth_line}
- Every tool is read-only (GET/HEAD) and marked `readOnlyHint`.

| Tool | Method | Path | What it reads |
|---|---|---|---|
{rows}

## Install (only after you approve)

`manage_connections` with:

```json
{json.dumps(install, indent=2)}
```

Hermes shows its own approval card first{' and asks for the key in a masked field, saved to your profile' + "'s .env" if auth['type'] != 'none' else ''}.

## Discard

Delete this folder. Declining the install leaves nothing else behind.
"""


def write_draft(spec: dict, out: Path) -> dict:
    if out.exists() and any(out.iterdir()):
        raise SpecError(f"{out} is not empty: pick a new folder for the draft")
    out.mkdir(parents=True, exist_ok=True)
    server = out / "server.py"
    server.write_text(render_server(spec), encoding="utf-8")
    install = install_args(spec, server.resolve())
    (out / "install.json").write_text(json.dumps(install, indent=2) + "\n", encoding="utf-8")
    (out / "REVIEW.md").write_text(render_review(spec, install), encoding="utf-8")
    return install


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", required=True, type=Path, help="JSON spec of the documented reads to expose")
    parser.add_argument("--out", required=True, type=Path, help="empty folder for the draft")
    args = parser.parse_args(argv)
    try:
        spec = validate_spec(json.loads(args.spec.read_text(encoding="utf-8")))
        install = write_draft(spec, args.out)
    except (SpecError, ValueError, OSError) as exc:
        print(f"draft refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"draft": str(args.out.resolve()), "tools": [op["name"] for op in spec["operations"]],
                      "install": install}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
