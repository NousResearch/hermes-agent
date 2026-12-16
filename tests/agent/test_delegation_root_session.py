"""A delegation tree reports the session that started it, at every depth (budget/usage attribution)."""
import contextvars
from concurrent.futures import ThreadPoolExecutor


def test_every_depth_of_a_delegation_tree_reports_its_top_level_session():
    from agent.delegation_context import delegated_child_context
    from gateway.session_context import scoped_current_session_id
    from hermes_cli.plugin_session import initiating_session_id

    with scoped_current_session_id("parent"):
        assert initiating_session_id() == "parent"
        with delegated_child_context("child"):
            assert initiating_session_id() == "parent"
            with delegated_child_context("grandchild"):
                assert initiating_session_id() == "parent"
            # A worker thread started with the child's context (background units, batches) agrees.
            ctx = contextvars.copy_context()
            with ThreadPoolExecutor(1) as pool:
                assert pool.submit(ctx.run, initiating_session_id).result() == "parent"
        assert initiating_session_id() == "parent"
        # A second top-level session in the same process is never charged to the first tree.
        with scoped_current_session_id("other"), delegated_child_context("other-child"):
            assert initiating_session_id() == "other"


def test_a_context_with_no_bound_session_never_borrows_the_process_session_id(monkeypatch):
    """Outside a turn (a gateway hook before dispatch) the process-wide id is another chat's."""
    import contextvars

    from agent.delegation_context import delegated_child_context
    from hermes_cli.plugin_session import initiating_session_id

    monkeypatch.setenv("HERMES_SESSION_ID", "stale-other-chat")

    def unbound():
        outside = initiating_session_id()
        with delegated_child_context("orphan-child"):
            return outside, initiating_session_id()

    assert contextvars.Context().run(unbound) == ("", "orphan-child")
