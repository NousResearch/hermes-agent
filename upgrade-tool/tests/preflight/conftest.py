from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_rendezvous(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every OS-user rendezvous lookup inside this test's throwaway directory."""
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
