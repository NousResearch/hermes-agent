"""Tests for scripts/gen_openapi.py route extraction against the current API server."""

from scripts import gen_openapi


class TestExtractRoutesFromSource:
    """Verify route extraction from aiohttp route registrations."""

    def test_extracts_positional_handler(self):
        """add_get('/health', self._handle_health) should extract the handler."""
        source = """
self._app.router.add_get("/health", self._handle_health)
self._app.router.add_post("/v1/chat/completions", self._handle_chat_completions)
"""
        routes = gen_openapi._extract_routes_from_source(source)
        assert len(routes) == 2
        assert routes[0] == {"method": "GET", "path": "/health", "handler": "_handle_health"}
        assert routes[1] == {
            "method": "POST", "path": "/v1/chat/completions", "handler": "_handle_chat_completions"
        }

    def test_extracts_delete_method(self):
        source = """
self._app.router.add_delete("/v1/responses/{response_id}", self._handle_delete_response)
"""
        routes = gen_openapi._extract_routes_from_source(source)
        assert routes == [{
            "method": "DELETE",
            "path": "/v1/responses/{response_id}",
            "handler": "_handle_delete_response",
        }]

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
        assert [(r["method"], r["path"], r["handler"]) for r in routes] == [
            ("GET", "/health", "_handle_health"),
            ("POST", "/v1/runs", "_handle_runs"),
            ("POST", "/api/cron/fire", "_handle_cron_fire"),
        ]


class TestCurrentApiSurface:
    """The generator must document the live route table, not a stale fallback list."""

    def test_extracts_current_route_table(self):
        routes = gen_openapi._extract_routes()
        by_key = {(r["method"], r["path"]): r["handler"] for r in routes}
        assert by_key[("GET", "/health")] == "_handle_health"
        assert by_key[("GET", "/health/detailed")] == "_handle_health_detailed"
        assert by_key[("GET", "/v1/models")] == "_handle_models"
        assert by_key[("POST", "/v1/chat/completions")] == "_handle_chat_completions"
        assert by_key[("POST", "/v1/responses")] == "_handle_responses"
        assert by_key[("DELETE", "/v1/responses/{response_id}")] == "_handle_delete_response"
        assert by_key[("POST", "/v1/runs")] == "_handle_runs"
        assert by_key[("GET", "/v1/runs/{run_id}")] == "_handle_get_run"
        assert by_key[("GET", "/v1/runs/{run_id}/events")] == "_handle_run_events"
        assert by_key[("POST", "/v1/runs/{run_id}/stop")] == "_handle_stop_run"
        assert by_key[("GET", "/api/sessions")] == "_handle_list_sessions"
        assert by_key[("POST", "/api/sessions")] == "_handle_create_session"
        assert by_key[("GET", "/api/jobs")] == "_handle_list_jobs"
        # Helper route modules are included too.
        assert by_key[("POST", "/v1/room-members/invitations")] == "_handle_room_member_invitation"
        assert by_key[("POST", "/v1/runs/{run_id}/cancel")] == "_cancel_route"
        # Cron fire route is conditionally appended in _http_route_table.
        assert by_key[("POST", "/api/cron/fire")] == "_handle_cron_fire"

    def test_generated_spec_uses_current_routes_and_not_stale_fallback(self):
        spec = gen_openapi.generate()
        paths = spec["paths"]
        assert "get" in paths["/health"]
        assert "get" in paths["/v1/models"]
        assert "post" in paths["/v1/chat/completions"]
        assert "post" in paths["/v1/responses"]
        assert "get" in paths["/v1/runs/{run_id}"]
        assert "get" in paths["/v1/runs/{run_id}/events"]
        assert "post" in paths["/v1/runs/{run_id}/stop"]
        assert {"get", "post"} <= set(paths["/api/sessions"])
        assert {"get", "post"} <= set(paths["/api/jobs"])
        assert "post" in paths["/api/cron/fire"]
        # Stale fallback routes that the live server does not register must be absent.
        assert "/v1/jobs" not in paths
        assert "/v2/health" not in paths
