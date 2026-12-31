"""Tests for scripts/gen_openapi.py against the current API server route table and contracts."""

import re

from scripts import gen_openapi

_HTTP_METHODS = {"get", "post", "put", "delete", "patch", "head", "options"}


def _walk_dicts(node):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk_dicts(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk_dicts(value)


def _resolve_ref(spec, ref):
    assert ref.startswith("#/"), ref
    node = spec
    for part in ref[2:].split("/"):
        assert part in node, f"dangling $ref: {ref}"
        node = node[part]
    return node


def _assert_valid_openapi_document(spec):
    assert spec["openapi"].startswith("3.0")
    assert spec["info"]["title"] and spec["info"]["version"]
    assert spec["paths"]
    assert spec["components"]["schemas"]
    for node in _walk_dicts(spec):
        if node.get("type") == "array":
            assert "items" in node and isinstance(node["items"], dict), node
    for node in _walk_dicts(spec):
        ref = node.get("$ref")
        if ref is not None:
            _resolve_ref(spec, ref)
    methods = _HTTP_METHODS
    for path, item in spec["paths"].items():
        operations = {m.upper(): op for m, op in item.items() if m in methods}
        assert operations, f"path {path} has no operations"
        path_params = re.findall(r"\{([^}]+)\}", path)
        for method, operation in operations.items():
            assert operation.get("responses"), f"{method} {path} has no responses"
            declared = {p.get("name") for p in operation.get("parameters", []) if p.get("in") == "path"}
            assert set(path_params) <= declared, (method, path, path_params, declared)


class TestExtractRoutesFromSource:
    """Verify route extraction from aiohttp route registrations."""

    def test_extracts_positional_handler(self):
        source = """
self._app.router.add_get("/health", self._handle_health)
self._app.router.add_post("/v1/chat/completions", self._handle_chat_completions)
"""
        routes = gen_openapi._extract_routes_from_source(source)
        assert [(r["method"], r["path"]) for r in routes] == [
            ("GET", "/health"), ("POST", "/v1/chat/completions"),
        ]

    def test_extracts_delete_method(self):
        source = """
self._app.router.add_delete("/v1/responses/{response_id}", self._handle_delete_response)
"""
        routes = gen_openapi._extract_routes_from_source(source)
        assert [(r["method"], r["path"]) for r in routes] == [
            ("DELETE", "/v1/responses/{response_id}"),
        ]

    def test_no_routes_returns_empty(self):
        assert gen_openapi._extract_routes_from_source("x = 1\n") == []

    def test_all_methods(self):
        source = """
app.router.add_get("/a", self._h1)
app.router.add_post("/b", self._h2)
app.router.add_put("/c", self._h3)
app.router.add_delete("/d", self._h4)
app.router.add_patch("/e", self._h5)
"""
        routes = gen_openapi._extract_routes_from_source(source)
        assert [r["method"] for r in routes] == ["GET", "POST", "PUT", "DELETE", "PATCH"]

    def test_extracts_route_table_list_and_append(self):
        """Current main builds ``routes`` as a list of (method, path, handler) tuples."""
        source = '''
class Adapter:
    def _http_route_table(self):
        routes: list[tuple] = [
            ("GET", "/health", self._handle_health),
            ("POST", "/v1/runs", self._handle_runs),
        ]
        if ENABLED:
            routes.append(("POST", "/api/cron/fire", self._handle_cron_fire))
        return routes
'''
        routes = gen_openapi._extract_routes_from_source(source)
        assert [(r["method"], r["path"]) for r in routes] == [
            ("GET", "/health"), ("POST", "/v1/runs"), ("POST", "/api/cron/fire"),
        ]


class TestCurrentApiSurface:
    """Compare generated operations with the live route table and actual request/response contracts."""

    def test_generated_operations_match_live_route_table(self):
        from gateway.platforms.api_server import APIServerAdapter

        adapter = APIServerAdapter.__new__(APIServerAdapter)
        live = {(method.upper(), path) for method, path, _handler in adapter._http_route_table()}
        spec = gen_openapi.generate()
        generated = {
            (method.upper(), path)
            for path, item in spec["paths"].items()
            for method in item
            if method in _HTTP_METHODS
        }
        assert live - generated == set(), f"missing operations: {sorted(live - generated)}"
        # Cron fire is conditionally registered; if absent from the live table it is still valid docs.
        assert generated - live <= {("POST", "/api/cron/fire")}, (
            f"unexpected generated operations: {sorted(generated - live)}"
        )
        assert "/v1/jobs" not in spec["paths"]
        assert "/v2/health" not in spec["paths"]

    def test_generated_document_is_valid_openapi(self):
        spec = gen_openapi.generate()
        _assert_valid_openapi_document(spec)

    def test_request_and_response_contracts(self):
        spec = gen_openapi.generate()
        paths = spec["paths"]

        chat = paths["/v1/chat/completions"]["post"]
        chat_body = chat["requestBody"]["content"]["application/json"]["schema"]
        assert {"model", "messages"} <= set(chat_body["required"])
        assert chat_body["properties"]["messages"]["type"] == "array"
        message_ref = chat_body["properties"]["messages"]["items"]["$ref"]
        message = _resolve_ref(spec, message_ref)
        assert {"role", "content"} <= set(message["required"])
        content_variants = message["properties"]["content"]["oneOf"]
        assert any(v.get("type") == "string" for v in content_variants)
        content_array = next(v for v in content_variants if v.get("type") == "array")
        assert content_array["items"]["$ref"] == "#/components/schemas/ChatContentPart"

        models = paths["/v1/models"]["get"]["responses"]["200"]
        models_schema = models["content"]["application/json"]["schema"]
        assert models_schema["properties"]["data"]["items"]["$ref"] == "#/components/schemas/Model"

        runs = paths["/v1/runs"]["post"]
        assert "202" in runs["responses"] and "200" not in runs["responses"]
        accepted_ref = runs["responses"]["202"]["content"]["application/json"]["schema"]["$ref"]
        accepted = _resolve_ref(spec, accepted_ref)
        assert {"run_id", "status", "replayed"} <= set(accepted["required"])
        assert {"run_id", "status", "replayed"} <= set(accepted["properties"])
        assert "202" in runs["description"]

        responses = paths["/v1/responses"]["post"]
        assert "200" in responses["responses"]
        responses_body = responses["requestBody"]["content"]["application/json"]["schema"]
        assert {"model", "input"} <= set(responses_body["properties"])
