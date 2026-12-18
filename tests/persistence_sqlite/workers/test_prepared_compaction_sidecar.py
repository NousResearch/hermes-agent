"""A managed worker's completed prepared-compaction summary is a session-row sidecar (#172204).

``PreparedCompaction`` saves a finished summary on the session row so the next agent of that chat
splices it instead of paying for a second summary call. The writer runs inside managed workers
(kanban, gateway-managed sessions), where the owner refuses any ``model_config`` key the worker
vocabulary does not name. An unlisted key leaves the receipt pending, and the worker's next
flush/finish/close raises - a long run dies with ``managed_worker_failed`` and no model error.
"""

from agent import prepared_compaction as pc
from persistence.sqlite.conversation._store.sessions import get_session_model_config_value
from tests.persistence_sqlite.workers._runtime_worker import worker as worker  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import


def test_a_completed_prepared_summary_is_saved_and_cleared_by_a_managed_worker(worker):
    persistence, store = worker
    holder = persistence.holder()
    summary = {"version": 1, "summary": "PREPARED summary of 4 turns."}

    store.patch_session_model_config("owned", {pc.SAVED_SUMMARY_KEY: summary})
    assert store.failure is None
    assert get_session_model_config_value(holder, "owned", pc.SAVED_SUMMARY_KEY) == summary

    # `forget` and `restore` both clear the key on the session row.
    store.patch_session_model_config("owned", {pc.SAVED_SUMMARY_KEY: None})
    assert store.failure is None
    assert get_session_model_config_value(holder, "owned", pc.SAVED_SUMMARY_KEY) is None

    assert store.flush_token_counts()
    assert store.finish()["status"] == "terminal"
    store.close()
    assert store.failure is None
