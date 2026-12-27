"""The compact listing projection takes its column list from SCHEMA_SQL: neither the ambient home's column cache nor
another profile's reaches a store's listing."""

import hashlib
import json

from hermes_constants import get_hermes_home
from persistence.conversation.sessions import NewSession
from persistence.sqlite._schema_ddl import SCHEMA_SQL
from persistence.sqlite.conversation._store import portability
from tests.persistence_sqlite.conftest import store_for


def _plant_cache(folder, probe_column):
    cache = folder / "cache" / "schema_columns.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"schema_hash": hashlib.sha256(SCHEMA_SQL.encode("utf-8")).hexdigest(),
                                 "tables": {"sessions": {"id": "TEXT", probe_column: "TEXT"}}}), encoding="utf-8")
    return cache


def test_compact_rows_take_no_column_from_any_folders_cache(backend, scope_a, scope_b, monkeypatch):
    ambient = _plant_cache(get_hermes_home(), "ambient_probe")
    ambient_bytes = ambient.read_bytes()
    _plant_cache(store_for(scope_a).parent, "profile_a_probe")
    monkeypatch.setattr(portability, "_session_compact_col_names", None)

    for scope in (scope_a, scope_b):
        store = backend.open(scope)
        store.sessions.create(NewSession(f"{scope.name}-1", "cli"))
        entry = store.sessions.summary(f"{scope.name}-1", compact_rows=True)
        assert entry is not None and entry.session.session_id == f"{scope.name}-1"

    names = portability._session_compact_col_names
    assert names is not None and not {"ambient_probe", "profile_a_probe"} & set(names) and "started_at" in names
    assert ambient.read_bytes() == ambient_bytes
