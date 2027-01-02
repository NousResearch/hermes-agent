"""Mid-turn in-place compaction: vision_analyze says "already attached" only for attachments still in context."""
import asyncio
import json
from contextlib import contextmanager

import pytest

from agent.image_routing import build_native_content_parts
from run_agent import AIAgent
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tools import vision_tools_history_budget as budget
from tools.vision_tools import _vision_analyze_native

Image = pytest.importorskip("PIL.Image")


def _claims_visible(path) -> bool:
    result = asyncio.run(_vision_analyze_native(str(path), "q"))
    if isinstance(result, dict):
        return False
    assert json.loads(result)["already_in_context"] is True
    return True


@contextmanager
def _compacted_turn(tmp_path, rewrite):
    """A turn with two attachments whose history the real ``_compress_context`` has just rewritten in place."""
    paths = []
    for name, colour in (("a", (200, 40, 40)), ("b", (40, 40, 200))):
        paths.append(tmp_path / f"{name}.png")
        Image.new("RGB", (16, 16), colour).save(paths[-1])
    parts, skipped = build_native_content_parts("compare", [str(p) for p in paths])
    assert not skipped
    db = storage_handle(tmp_path / "db")
    seed_session(db, "s1", "cli", model="test/model")
    agent = AIAgent(api_key="k", base_url="http://127.0.0.1:9/v1", model="test/model", quiet_mode=True,
                    persistence=db, session_id="s1", skip_context_files=True, skip_memory=True)
    agent.compression_in_place = True
    compressor = agent.context_compressor
    compressor.compress = lambda messages, **kw: [
        {"role": "user", "content": rewrite(parts)}, {"role": "assistant", "content": "summary"}]
    history = [{"role": "user", "content": parts}]
    for i in range(6):
        history += [{"role": "assistant", "content": f"a{i}"}, {"role": "user", "content": f"u{i}"}]
    with budget.native_turn_images(parts):
        assert _claims_visible(paths[0]) and _claims_visible(paths[1])
        compacted, _ = agent._compress_context(history, "sys", approx_tokens=100_000)
        assert len(compacted) < len(history) and agent.session_id == "s1"
        yield paths


_GONE = {"type": "text", "text": "[Attached image — stripped after compression]"}


@pytest.mark.parametrize("rewrite, visible", [
    (lambda p: list(p), (True, True)),
    (lambda p: [p[0], _GONE, _GONE], (False, False)),
    (lambda p: [p[0], p[1], _GONE], (True, False)),
    (lambda p: [p[0], _GONE, p[2]], (False, True)),
], ids=["both_kept", "both_gone", "first_kept", "second_kept"])
def test_attachment_claim_follows_the_compacted_history(tmp_path, rewrite, visible):
    with _compacted_turn(tmp_path, rewrite) as paths:
        assert tuple(_claims_visible(p) for p in paths) == visible
