"""A compacted session names an oversized result only through its ``cache/pruned`` original, which holds just
the preview and the path of the full file. That file lives exactly as long as some session reaches it."""
from pathlib import Path

import pytest

from persistence_assembly import open_persistence, profile_scope
from session_retention import collect_retired_media
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.results import cleanup_spillover_cache, extract_persisted_path, maybe_persist_tool_result, write_pruned_original


@pytest.fixture
def branched(tmp_path, monkeypatch):
    """Source ``a`` holds the spill pointer and its original; branch ``b`` copied only the compacted rows."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    body = "\n".join(f"row {i}" for i in range(30_000))
    block = maybe_persist_tool_result(body, "terminal", "call_1", threshold=1000)
    spill = Path(extract_persisted_path(block))
    assert spill.parent == tmp_path / "cache" / "spillover" and spill.name.startswith("call_1_")
    _original, stub = write_pruned_original(block, "a", "terminal", "call_1")
    db = open_persistence(profile_scope(home=tmp_path))
    for sid in ("a", "b"):
        seed_session(db, sid, "cli")
        seed_messages(db, sid, {"role": "user", "content": f"Summary.\n- {stub}"})
    seed_messages(db, "a", {"role": "tool", "content": block, "tool_call_id": "call_1"})

    def delete(sid):
        db.sessions.delete(sid, media_root=str(tmp_path / "media"))
        collect_retired_media(db, tmp_path)
    yield delete, spill, tmp_path / "cache" / "pruned", body
    db.close()


def test_full_result_survives_the_source_and_leaves_with_the_last_branch(branched):
    delete, spill, pruned, body = branched
    delete("a")
    assert cleanup_spillover_cache(max_age_hours=-1) == 0
    assert spill.exists() and spill.read_text() == body
    delete("b")
    assert not spill.exists() and not list(pruned.iterdir())


def test_unreadable_original_keeps_the_full_result(branched):
    delete, spill, pruned, body = branched
    original = next(pruned.iterdir())
    original.unlink()
    original.mkdir()  # reading it raises a real OSError
    delete("a")
    assert spill.exists() and spill.read_text() == body
