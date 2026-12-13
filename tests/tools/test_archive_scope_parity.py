"""Batch-scoped archive lookups (backend, home, display home resolved once per batch) must produce
byte-identical rows, stub paths and archive files to the per-row lookups they replace."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

import tools.results as R


def _per_row_stub(host_path: str) -> str:
    """The pre-batching reference: every lookup resolved fresh for this one row."""
    from pathlib import Path, PurePath

    from hermes_constants import display_hermes_home, get_hermes_home

    if R._archive_backend() != "local":
        from terminal_backends.credential_files import to_agent_visible_cache_path

        return to_agent_visible_cache_path(host_path)
    rel = Path(host_path).relative_to(get_hermes_home())
    return f"{PurePath(display_hermes_home()).as_posix()}/{rel.as_posix()}"


def _transcript(rng: random.Random, home) -> list[dict]:
    msgs, readable = [], []
    for i in range(rng.randint(1, 25)):
        name = rng.choice(["terminal", "read_file", "web_extract"])
        cid = f"c{rng.randint(0, 6)}"  # repeated ids exercise the name-suffix path
        path = None
        if name == "read_file" and readable and rng.random() < 0.5:
            path = str(rng.choice(readable))
        args = json.dumps({"path": path or f"src/m{i}.py"})
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}]})
        body = rng.choice([json.dumps({"k": i, "v": "x" * rng.randint(0, 50)}), "out " * rng.randint(1, 80),
                           [{"type": "text", "text": f"part {i}"}]])
        msgs.append({"role": "tool", "tool_call_id": cid, "content": body})
        if rng.random() < 0.3:
            f = home / R.PRUNED_SUBDIR / f"pre_{i}.txt"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("archived")
            readable.append(f)
    return msgs


def _stubbed(msgs: list[dict], rng: random.Random) -> list[dict]:
    return [{**m, "content": "[pruned]"} if m["role"] == "tool" and rng.random() < 0.8 else m for m in msgs]


@pytest.mark.parametrize("seed", range(40))
def test_archive_batch_matches_per_row_reference(seed, tmp_path, monkeypatch):
    rng = random.Random(seed)
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(R.time, "gmtime", lambda *a: R.time.struct_time((2027, 1, 2, 3, 4, 5, 5, 2, 0)))
    msgs = _transcript(rng, home)
    pruned = _stubbed(msgs, random.Random(seed + 1))

    rows, written, reverted = R.archive_pruned_originals(msgs, pruned, "sess")

    assert reverted == 0
    for path in written:
        assert path.startswith(str(home / R.PRUNED_SUBDIR))
    stubs = [r["content"] for r in rows if r.get("role") == "tool" and isinstance(r["content"], str)]
    for host in written:
        assert any(_per_row_stub(host) in s for s in stubs)
    # The archive list renders through the same scope: identical to per-row stub rendering.
    refs = {f"{R.PRUNED_SUBDIR}/{Path(p).name}" for p in written}
    listing = R.archive_list_for_summary(refs, [])
    expected = "".join(f"\n- {_per_row_stub(str(home / ref))}" for ref in sorted(refs))
    assert listing == ("\n\n" + R.ARCHIVE_LIST_HEADING + expected if refs else "")


def test_scope_stub_equals_unscoped_on_sandboxed_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(R, "_archive_backend", lambda: "docker")
    host = str(tmp_path / R.PRUNED_SUBDIR / "a.txt")
    assert R._archive_stub_path(host, R._archive_scope()) == R._archive_stub_path(host) == _per_row_stub(host)
    assert R._readback_archive_path("read_file", json.dumps({"path": host}), R._archive_scope()) is None


def test_no_backend_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(R, "_archive_backend", lambda: None)
    assert R.write_pruned_original("body", "s", "terminal", "c1") is None
    assert not (tmp_path / R.PRUNED_SUBDIR).exists()
