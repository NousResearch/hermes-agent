"""The sqlite-v2 backend of the contract suites, registered as ``sqlite-v2`` once the ``persistence.sqlite_v2`` package
is importable in this tree and none of its modules (``migrate`` aside) still carries ``__stub__ = True``: a partly
built provider stays out of the suites, and the last implemented module brings every suite in at once."""

from __future__ import annotations

import importlib.util
import os
import tempfile
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ContextManager, Iterator, Sequence
from unittest.mock import patch

from persistence import ProfileScope

if TYPE_CHECKING:
    from tests.contracts._sqlite_v2_seams import ContractSQLiteV2Backend

NAME = "sqlite-v2"


def _sqlite_v2_backend_ready() -> bool:
    """Whether the sqlite-v2 package is importable here and every one of its modules is implemented."""
    try:
        if importlib.util.find_spec("persistence.sqlite_v2") is None:
            return False
        import persistence.sqlite_v2 as v2
    except ImportError:
        return False
    return not v2.stub_modules()


def _batch_failure_seam() -> ContextManager[Any]:
    """The batch append's row insert replaced by the seam that raises an injected failure; nothing to replace while the
    messages module is a stub."""
    from persistence.sqlite_v2 import stub_modules

    if "persistence.sqlite_v2.conversation.messages" in stub_modules():
        return nullcontext()
    from persistence.sqlite_v2.conversation import _messages_append
    from tests.contracts._sqlite_v2_seams import insert_parts

    return patch.object(_messages_append, "insert_parts", insert_parts)


@contextmanager
def _open_sqlite_v2_backend(scopes: Sequence[ProfileScope]) -> Iterator[ContractSQLiteV2Backend]:
    """The sqlite-v2 backend over the test scopes, each a profile home under a folder of its own inside the test's
    HERMES_HOME, so every factory call starts from empty stores; that folder is HERMES_HOME while the backend is open;
    a profile a suite names beyond the two is served on first open under the same folder, every handle carries the
    seeding seams of ``tests/contracts/_sqlite_v2_seams.py``, and a batch append meets the failure a suite injects."""
    from hermes_constants import get_hermes_home
    from persistence.sqlite_v2 import _registry
    from tests.contracts._sqlite_v2_seams import ContractSQLiteV2Backend

    root = Path(tempfile.mkdtemp(prefix="sqlite-v2-backend-", dir=get_hermes_home()))
    stores = {}
    for scope in scopes:
        home = root / "profiles" / scope.name
        home.mkdir(parents=True, exist_ok=True)
        stores[scope.hermes_home_key] = home / "state.db"
    # The backend's folder is the Hermes root while it is open, as the sqlite registration does, and that root
    # configures sqlite-v2, so a provider-keyed answer (``store_schema_version``) is v2's.
    (root / "config.yaml").write_text("persistence:\n  provider: sqlite-v2\n", encoding="utf-8")
    previous = os.environ.get("HERMES_HOME")
    os.environ["HERMES_HOME"] = str(root)
    backend = ContractSQLiteV2Backend(stores, root=root)
    try:
        with _batch_failure_seam():
            yield backend
    finally:
        backend.close()
        _registry.close_all()
        if previous is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = previous


def register(register_backend: Callable[..., None], scopes: Sequence[ProfileScope]) -> None:
    """Register ``sqlite-v2`` over ``scopes`` once the provider is fully implemented."""
    if _sqlite_v2_backend_ready():
        register_backend(NAME, partial(_open_sqlite_v2_backend, tuple(scopes)))
