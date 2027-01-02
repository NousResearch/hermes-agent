"""A managed worker saves and restores a prepared-compaction summary on its session row (#172204).

``PreparedCompaction`` saves a completed summary on the session row before publication. The next agent
restores it and deletes it on commit. Inside a managed worker both writes go through the owner's
``session.sidecars`` op, which refuses any ``model_config`` key the worker vocabulary does not name. A refused
write stays pending in the worker journal, so the worker's next flush/finish/close raised ``invalid_params``
and the turn ended as ``managed_worker_failed`` after its tools had already run.
"""

from contextlib import closing
from types import SimpleNamespace

from agent.compaction.modes import prepared as pc
from agent.compaction.context_compressor import ContextCompressor
from persistence.sqlite.conversation._store.sessions import get_session_model_config_value
from tests.persistence_sqlite.workers._runtime_worker import worker as worker  # noqa: PLC0414 -- pytest fixture import
from tests.persistence_sqlite.workers._runtime_worker import worker_store


def _compressor(store):
    compressor = ContextCompressor(model="fixture", config_context_length=100000, quiet_mode=True)
    compressor.bind_session_state(store, "owned")
    compressor.prepared_compaction = pc.PreparedCompaction()  # what agent_init attaches with prepare_ahead on
    return compressor


def test_a_worker_saves_its_prepared_summary_and_the_next_worker_consumes_it(worker):
    persistence, store = worker
    holder = persistence.holder()
    closing_agent = SimpleNamespace(context_compressor=_compressor(store))
    identities = tuple(("user" if i % 2 == 0 else "assistant", None, f"d{i}") for i in range(4))
    entry = pc.PreparedSummary("owned", 1, 4, identities, "PREPARED summary", "body")
    assert pc._write(closing_agent.context_compressor, entry)

    pc.release_for_agent(closing_agent)

    saved = get_session_model_config_value(holder, "owned", pc.SAVED_SUMMARY_KEY)
    assert saved is not None and saved["summary"] == "PREPARED summary"
    assert store.failure is None
    assert store.flush_token_counts()
    store.close()

    # Both the save and the eventual deletion go through the same sidecar op.
    with closing(worker_store(holder, store.scope, store.path.parent)) as resumed:
        compressor = _compressor(resumed)
        compressor.prepared_compaction.restore(compressor)
        assert compressor.prepared_compaction._entry == entry
        assert get_session_model_config_value(holder, "owned", pc.SAVED_SUMMARY_KEY) == saved
        compressor.prepared_compaction.consumed()
        assert get_session_model_config_value(holder, "owned", pc.SAVED_SUMMARY_KEY) is None
        assert resumed.failure is None

        # A saved row whose identities do not cover its window (a worker may now write this key) is
        # refused on restore and still deleted: zip() would vouch only for the identities it carries.
        for start, end, ids in ((0, 2, []), (2, 2, [list(i) for i in identities[:2]]), (-1, 1, [list(identities[0])])):
            resumed.patch_session_model_config("owned", {pc.SAVED_SUMMARY_KEY: {
                **saved, "compress_start": start, "compress_end": end, "identities": ids}})
            fresh = _compressor(resumed)
            fresh.prepared_compaction.restore(fresh)
            assert fresh.prepared_compaction._entry is None, (start, end)
            assert get_session_model_config_value(holder, "owned", pc.SAVED_SUMMARY_KEY) is None
        assert resumed.flush_token_counts()
        assert resumed.finish()["status"] == "terminal"
