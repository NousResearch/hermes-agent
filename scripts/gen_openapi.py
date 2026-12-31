#!/usr/bin/env python3
"""
OpenAPI Specification Generator for Hermes REST API

Scans the API server route table (and direct aiohttp route registrations) and
generates an OpenAPI 3.0 spec.
"""

import ast
import copy
import re
import sys
from pathlib import Path


API_SERVER_BASE_DIR = Path(__file__).resolve().parent.parent / "gateway" / "platforms"
API_SERVER_PATH = API_SERVER_BASE_DIR / "api_server.py"
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "docs" / "api" / "openapi.yaml"

OPENAPI_TEMPLATE = {
    "openapi": "3.0.3",
    "info": {
        "title": "Hermes Agent REST API",
        "description": "OpenAI-compatible API for the Hermes agent. Supports chat completions, responses, runs, models, and health checks.",
        "version": "0.13.0",
        "contact": {"name": "Hermes Agent", "url": "https://github.com/NousResearch/hermes-agent"},
    },
    "servers": [{"url": "http://localhost:8642", "description": "Local development"}],
    "paths": {},
    "components": {
        "schemas": {
            "Error": {
                "type": "object",
                "properties": {
                    "error": {
                        "type": "object",
                        "properties": {
                            "message": {"type": "string"},
                            "type": {"type": "string"},
                            "param": {"type": "string", "nullable": True},
                            "code": {"type": "string", "nullable": True},
                        },
                    }
                },
            },
            "Model": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "object": {"type": "string"},
                    "created": {"type": "integer"},
                    "owned_by": {"type": "string"},
                },
            },
            "ChatContentPart": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["text", "image_url"]},
                    "text": {"type": "string"},
                    "image_url": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string"},
                            "detail": {"type": "string"},
                        },
                        "required": ["url"],
                    },
                },
                "required": ["type"],
            },
            "ChatMessage": {
                "type": "object",
                "properties": {
                    "role": {"type": "string", "enum": ["system", "user", "assistant", "tool"]},
                    "content": {
                        "oneOf": [
                            {"type": "string"},
                            {"type": "array", "items": {"$ref": "#/components/schemas/ChatContentPart"}},
                        ],
                    },
                },
                "required": ["role", "content"],
            },
            "RunAccepted": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "status": {"type": "string", "description": "Initial run status, e.g. started"},
                    "replayed": {"type": "boolean"},
                    "delivery": {"type": "string", "nullable": True, "description": "Optional if_busy delivery decision"},
                },
                "required": ["run_id", "status", "replayed"],
            },
        }
    },
}

ROUTE_DOCS = {
    "_handle_health": {
        "summary": "Health check",
        "description": "Basic health check endpoint. Returns OK if the server is running.",
        "responses": {"200": {"description": "Server is healthy"}},
    },
    "_handle_health_detailed": {
        "summary": "Detailed health check",
        "description": "Returns detailed health information including gateway state and active agents.",
        "responses": {"200": {"description": "Detailed health information"}},
    },
    "_handle_models": {
        "summary": "List models",
        "description": "Returns a list of available models compatible with the OpenAI API.",
        "responses": {
            "200": {
                "description": "List of models",
                "content": {"application/json": {"schema": {"type": "object", "properties": {"data": {"type": "array", "items": {"$ref": "#/components/schemas/Model"}}}}}},
            }
        },
    },
    "_handle_chat_completions": {
        "summary": "Create chat completion",
        "description": "Creates a chat completion compatible with OpenAI's /v1/chat/completions endpoint.",
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "model": {"type": "string", "description": "Model to use"},
                            "messages": {
                                "type": "array",
                                "description": "Conversation messages",
                                "items": {"$ref": "#/components/schemas/ChatMessage"},
                            },
                            "stream": {"type": "boolean", "default": False},
                            "temperature": {"type": "number"},
                            "max_tokens": {"type": "integer"},
                        },
                        "required": ["model", "messages"],
                    }
                }
            },
        },
        "responses": {"200": {"description": "Chat completion response"}},
    },
    "_handle_responses": {
        "summary": "Create response",
        "description": "Creates a response compatible with OpenAI's /v1/responses endpoint.",
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "model": {"type": "string"},
                            "input": {"description": "Input to the response"},
                            "instructions": {"type": "string"},
                            "stream": {"type": "boolean", "default": False},
                        },
                    }
                }
            },
        },
        "responses": {"200": {"description": "Response object"}},
    },
    "_handle_runs": {
        "summary": "Create run",
        "description": (
            "Starts one agent run and returns HTTP 202 with run_id, status and replayed "
            "(plus optional delivery for if_busy requests). Poll GET /v1/runs/{run_id} or "
            "stream GET /v1/runs/{run_id}/events."
        ),
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "input": {"type": "string", "description": "User input for the run"},
                            "session_id": {"type": "string"},
                            "instructions": {"type": "string"},
                            "conversation_history": {
                                "type": "array",
                                "items": {"$ref": "#/components/schemas/ChatMessage"},
                            },
                            "previous_response_id": {"type": "string"},
                        },
                    }
                }
            },
        },
        "responses": {
            "202": {
                "description": "Run admitted (idempotent replays also return HTTP 202 with Idempotency-Replayed)",
                "content": {"application/json": {"schema": {"$ref": "#/components/schemas/RunAccepted"}}},
            },
        },
    },
    "_handle_list_jobs": {
        "summary": "List jobs",
        "description": "Lists all batch jobs.",
        "responses": {"200": {"description": "List of jobs"}},
    },
    "_handle_list_sessions": {
        "summary": "List sessions",
        "description": "Lists sessions known to the API server.",
        "responses": {"200": {"description": "List of sessions"}},
    },
}

_DIRECT_ROUTE_ADDERS = {
    "add_get": "GET",
    "add_post": "POST",
    "add_put": "PUT",
    "add_delete": "DELETE",
    "add_patch": "PATCH",
}


def _handler_name(node) -> str:
    """Extract a handler name from ``self._handle_x``, ``_handle_x``, or a
    factory call such as ``_run_close_route(self)``."""
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Call):
        return _handler_name(node.func)
    return ""


def _route_from_tuple(node) -> dict | None:
    """Convert an ``(method, path, handler)`` AST tuple into a route dict."""
    if not isinstance(node, (ast.Tuple, ast.List)) or len(node.elts) != 3:
        return None
    method_node, path_node, handler_node = node.elts
    if not (isinstance(method_node, ast.Constant) and isinstance(method_node.value, str)):
        return None
    if not (isinstance(path_node, ast.Constant) and isinstance(path_node.value, str)):
        return None
    handler = _handler_name(handler_node)
    if not handler:
        return None
    return {"method": method_node.value.upper(), "path": path_node.value, "handler": handler}


def _routes_from_sequence(node) -> list:
    if not isinstance(node, (ast.List, ast.Tuple)):
        return []
    routes = []
    for element in node.elts:
        route = _route_from_tuple(element)
        if route:
            routes.append(route)
    return routes


def _dedupe(routes: list) -> list:
    seen = set()
    unique = []
    for route in routes:
        key = (route["method"], route["path"], route["handler"])
        if key not in seen:
            seen.add(key)
            unique.append(route)
    return unique


def _extract_direct_routes(tree) -> list:
    """Extract ``router.add_get('/path', self._handler)`` style registrations."""
    routes = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr in _DIRECT_ROUTE_ADDERS):
            continue
        method = _DIRECT_ROUTE_ADDERS[func.attr]
        path = ""
        handler = ""
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                if not path:
                    path = arg.value
            elif not handler and isinstance(arg, (ast.Attribute, ast.Name, ast.Call)):
                handler = _handler_name(arg)
        for kw in node.keywords:
            if kw.arg == "handler":
                handler = _handler_name(kw.value) or handler
            elif kw.arg == "path" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                path = kw.value.value
        if path and handler:
            routes.append({"method": method, "path": path, "handler": handler})
    return routes


def _module_aliases(tree) -> dict:
    """Map local aliases of ``api_server_*`` helper modules to module names."""
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if alias.name.startswith("api_server_"):
                    aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("gateway.platforms.api_server_"):
                    module_name = alias.name.rsplit(".", 1)[-1]
                    aliases[alias.asname or module_name] = module_name
    return aliases


def _routes_from_http_routes_module(module_path: Path, seen: set) -> list:
    """Extract the list returned by ``_http_routes(self)`` in a helper module."""
    key = (str(module_path), "_http_routes")
    if key in seen or not module_path.exists():
        return []
    seen.add(key)
    try:
        tree = ast.parse(module_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return []
    routes = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_http_routes":
            for stmt in ast.walk(node):
                if isinstance(stmt, ast.Return) and stmt.value is not None:
                    routes.extend(_routes_from_sequence(stmt.value))
    return routes


def _extract_route_table_routes(tree, base_dir: Path, seen: set) -> list:
    """Extract current-main style ``routes: list[tuple] = [...]`` tables.

    Handles assignments, ``routes.append((...))`` (including conditional
    additions) and ``routes.extend(_module._http_routes(self))``.
    """
    aliases = _module_aliases(tree)
    routes = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.FunctionDef) and node.name == "_http_route_table"):
            continue
        for stmt in ast.walk(node):
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                if any(isinstance(t, ast.Name) and t.id == "routes" for t in targets) and stmt.value is not None:
                    routes.extend(_routes_from_sequence(stmt.value))
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "routes":
                if isinstance(stmt.value, (ast.List, ast.Tuple)):
                    routes.extend(_routes_from_sequence(stmt.value))
            elif isinstance(stmt, ast.Call) and isinstance(stmt.func, ast.Attribute):
                if not (isinstance(stmt.func.value, ast.Name) and stmt.func.value.id == "routes"):
                    continue
                if stmt.func.attr == "append" and stmt.args:
                    route = _route_from_tuple(stmt.args[0])
                    if route:
                        routes.append(route)
                elif stmt.func.attr == "extend" and stmt.args:
                    arg = stmt.args[0]
                    if isinstance(arg, (ast.List, ast.Tuple)):
                        routes.extend(_routes_from_sequence(arg))
                    elif isinstance(arg, ast.Call):
                        func = arg.func
                        alias = None
                        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                            alias = func.value.id
                        if alias and alias in aliases:
                            module_path = base_dir / f"{aliases[alias]}.py"
                            routes.extend(_routes_from_http_routes_module(module_path, seen))
    return routes


def _extract_routes_from_source(source: str, *, base_dir: Path | None = None) -> list:
    """Extract routes from API-server Python source text."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    directory = base_dir or API_SERVER_BASE_DIR
    seen: set = set()
    routes = _extract_direct_routes(tree)
    routes.extend(_extract_route_table_routes(tree, directory, seen))
    return _dedupe(routes)


def _extract_routes(api_server_path: Path | None = None) -> list:
    """Extract route registrations from api_server.py and its route-table helpers."""
    path = Path(api_server_path) if api_server_path is not None else API_SERVER_PATH
    if not path.exists():
        print(f"Warning: {path} not found. Using default routes.", file=sys.stderr)
        return []

    try:
        source = path.read_text(encoding="utf-8")
    except OSError as e:
        print(f"Error reading {path}: {e}", file=sys.stderr)
        return []

    return _extract_routes_from_source(source, base_dir=path.parent)


def _build_path_item(route: dict) -> dict:
    """Build an OpenAPI path item from a route."""
    handler_name = route["handler"]
    doc = ROUTE_DOCS.get(handler_name, {})

    operation = {
        "summary": doc.get("summary", handler_name.replace("_handle_", "").replace("_", " ").title()),
        "description": doc.get("description", ""),
        "tags": [handler_name.split("_")[2] if handler_name.count("_") >= 2 else "general"],
        "responses": doc.get("responses", {"200": {"description": "Success"}}),
    }
    if doc.get("requestBody"):
        operation["requestBody"] = doc["requestBody"]
    path_params = re.findall(r"\{([^}]+)\}", route["path"])
    if path_params:
        operation["parameters"] = [
            {"name": name, "in": "path", "required": True, "schema": {"type": "string"}}
            for name in path_params
        ]

    return {route["method"].lower(): operation}


_FALLBACK_ROUTES = [
    ("GET", "/health", "_handle_health"),
    ("GET", "/health/detailed", "_handle_health_detailed"),
    ("GET", "/v1/health", "_handle_health"),
    ("GET", "/v1/models", "_handle_models"),
    ("POST", "/v1/chat/completions", "_handle_chat_completions"),
    ("POST", "/v1/responses", "_handle_responses"),
    ("GET", "/v1/responses/{response_id}", "_handle_get_response"),
    ("DELETE", "/v1/responses/{response_id}", "_handle_delete_response"),
    ("POST", "/v1/runs", "_handle_runs"),
    ("GET", "/v1/runs/{run_id}", "_handle_get_run"),
    ("GET", "/v1/runs/{run_id}/events", "_handle_run_events"),
    ("POST", "/v1/runs/{run_id}/stop", "_handle_stop_run"),
    ("GET", "/api/sessions", "_handle_list_sessions"),
    ("GET", "/api/jobs", "_handle_list_jobs"),
]


def generate(api_server_path: Path | None = None) -> dict:
    """Generate the complete OpenAPI spec."""
    spec = copy.deepcopy(OPENAPI_TEMPLATE)
    routes = _extract_routes(api_server_path)

    if not routes:
        routes = [
            {"method": method, "path": path, "handler": handler}
            for method, path, handler in _FALLBACK_ROUTES
        ]

    for route in routes:
        path = route["path"]
        spec["paths"].setdefault(path, {}).update(_build_path_item(route))

    return spec


def main():
    spec = generate()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    try:
        import hermes_yaml as yaml
    except ImportError:  # pragma: no cover - standalone use outside the repo
        import yaml
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        yaml.dump(spec, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    route_count = len(spec["paths"])
    print(f"Generated OpenAPI spec at {OUTPUT_PATH} ({route_count} routes documented)")


if __name__ == "__main__":
    main()
