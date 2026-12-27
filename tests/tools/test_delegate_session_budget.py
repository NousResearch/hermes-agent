"""Session-total delegation budget regressions for #52484."""

import json
import unittest
from unittest.mock import MagicMock, patch

from tests.tools.test_delegate import _make_mock_parent
from agent.subagents.spawn import delegate_task


def test_session_budget_reads_user_configuration(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text(
        "delegation:\n  max_children_per_session: 1\n", encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
    parent = _make_mock_parent()
    parent.session_id = "configured-budget"
    from agent.subagents.spawn import cleanup_session_budget

    try:
        with patch("agent.subagents.spawn._run_single_child") as run_child:
            run_child.return_value = TestSessionChildrenCap._completed_result()
            first = json.loads(delegate_task(goal="First configured task", parent_agent=parent))
            second = json.loads(delegate_task(goal="Second configured task", parent_agent=parent))
        assert "results" in first
        assert "Session children cap reached (1/1" in second["error"]
        assert run_child.call_count == 1
    finally:
        cleanup_session_budget(parent.session_id, store_home=home)


def test_identical_session_ids_keep_independent_budgets_across_profiles(tmp_path, monkeypatch):
    from agent.subagents.config import (
        _session_children_counts,
        _session_children_lock,
        cleanup_session_budget,
    )
    from hermes_constants import hermes_home_key
    from persistence_assembly import open_persistence, profile_scope
    from session_retention import after_sessions_removed
    from tests.fixtures.storage_seed import seed_session

    home_a = tmp_path / "profile-a"
    home_b = tmp_path / "profile-b"
    home_a.mkdir()
    home_b.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home_b))
    session_id = "shared-session-id"
    budget_a = (hermes_home_key(home_a), session_id)
    budget_b = (hermes_home_key(home_b), session_id)
    parent_a, parent_b = _make_mock_parent(), _make_mock_parent()
    parent_a.session_id = parent_b.session_id = session_id
    try:
        with (
            open_persistence(profile_scope(home=home_a)) as store_a,
            open_persistence(profile_scope(home=home_b)) as store_b,
            patch("agent.subagents.config._load_config", return_value={"max_children_per_session": 1}),
            patch("agent.subagents.spawn._run_single_child", return_value=TestSessionChildrenCap._completed_result()),
        ):
            parent_a.persistence, parent_b.persistence = store_a, store_b
            seed_session(store_a, session_id, "cli")
            seed_session(store_b, session_id, "cli")

            for parent in (parent_a, parent_b):
                assert "results" in json.loads(delegate_task(goal="Use this profile's slot", parent_agent=parent))
                rejected = json.loads(delegate_task(goal="Over this profile's cap", parent_agent=parent))
                assert "Session children cap reached (1/1" in rejected["error"]

            with _session_children_lock:
                assert _session_children_counts[budget_a] == _session_children_counts[budget_b] == 1
            removed = store_a.sessions.delete(session_id, media_root=str(home_a))
            assert removed == (session_id,)
            after_sessions_removed(store_a, home_a, removed, reason="delete")
            with _session_children_lock:
                assert budget_a not in _session_children_counts
                assert _session_children_counts[budget_b] == 1
            rejected = json.loads(delegate_task(goal="Still over the cap in profile B", parent_agent=parent_b))
            assert "Session children cap reached (1/1" in rejected["error"]
    finally:
        cleanup_session_budget(session_id, store_home=home_a)
        cleanup_session_budget(session_id, store_home=home_b)


class TestDelegateRequirements(unittest.TestCase):
    def test_schema_description_advertises_session_budget(self):
        from tools.delegate_task_tool import _build_dynamic_schema_overrides

        description = _build_dynamic_schema_overrides()["description"]

        self.assertIn("SESSION BUDGET", description)


class TestSessionChildrenCap(unittest.TestCase):
    def setUp(self):
        from agent.subagents.spawn import _session_children_counts

        _session_children_counts.clear()

    def tearDown(self):
        from agent.subagents.spawn import _session_children_counts

        _session_children_counts.clear()

    @staticmethod
    def _completed_result():
        return {
            "task_index": 0,
            "status": "completed",
            "summary": "Done",
            "api_calls": 1,
            "duration_seconds": 1.0,
        }

    @patch("agent.subagents.spawn._run_single_child")
    def test_repeated_calls_stop_at_session_cap(self, mock_run):
        mock_run.return_value = self._completed_result()
        parent = _make_mock_parent()
        parent.session_id = "session-cap-test"

        with patch(
            "agent.subagents.config._load_config",
            return_value={"max_children_per_session": 3},
        ):
            for i in range(3):
                result = json.loads(
                    delegate_task(goal=f"Task {i}", parent_agent=parent)
                )
                self.assertIn("results", result)

            rejected = json.loads(
                delegate_task(goal="Task over cap", parent_agent=parent)
            )

        self.assertIn("error", rejected)
        self.assertIn("session", rejected["error"].lower())
        self.assertIn("3", rejected["error"])
        self.assertEqual(mock_run.call_count, 3)

    @patch("agent.oneshot_footprint.is_single_query_session", return_value=True)
    @patch("agent.subagents.spawn._run_single_child")
    def test_session_refusal_does_not_charge_oneshot_or_create_transcripts(self, mock_run, _oneshot):
        from agent.subagents.live_log import live_transcript_root

        mock_run.return_value = self._completed_result()
        parent = _make_mock_parent()
        parent.session_id = "session-oneshot-refusal"
        parent._oneshot_children_spawned = 0
        config = {"max_children_per_session": 1, "oneshot_max_children": 3}
        with patch("agent.subagents.config._load_config", return_value=config):
            first = json.loads(delegate_task(goal="First task", parent_agent=parent))
            root = live_transcript_root()
            before = set(root.iterdir())
            rejected = json.loads(delegate_task(goal="Rejected task", parent_agent=parent))

        self.assertIn("results", first)
        self.assertIn("Session children cap reached", rejected["error"])
        self.assertEqual(parent._oneshot_children_spawned, 1)
        self.assertEqual(set(root.iterdir()), before)
        self.assertEqual(mock_run.call_count, 1)

    @patch("agent.oneshot_footprint.is_single_query_session", return_value=True)
    @patch("agent.subagents.spawn._run_single_child")
    def test_oneshot_refusal_releases_session_reservation(self, mock_run, _oneshot):
        mock_run.return_value = self._completed_result()
        parent = _make_mock_parent()
        parent.session_id = "session-oneshot-release"
        parent._oneshot_children_spawned = 1
        config = {"max_children_per_session": 1, "oneshot_max_children": 1}
        with patch("agent.subagents.config._load_config", return_value=config):
            rejected = json.loads(delegate_task(goal="Rejected task", parent_agent=parent))
            config["oneshot_max_children"] = 2
            accepted = json.loads(delegate_task(goal="Accepted task", parent_agent=parent))

        self.assertIn("one-shot run is exhausted", rejected["error"])
        self.assertIn("results", accepted)
        self.assertEqual(mock_run.call_count, 1)

    @patch("agent.subagents.spawn._run_single_child")
    def test_disabled_cap_does_not_release_an_earlier_reservation(self, mock_run):
        mock_run.return_value = self._completed_result()
        parent = _make_mock_parent()
        parent.session_id = "session-disabled-cap"
        config = {"max_children_per_session": 1}
        with patch("agent.subagents.config._load_config", return_value=config):
            self.assertIn("results", json.loads(delegate_task(goal="First task", parent_agent=parent)))
            config["max_children_per_session"] = 0
            with patch("agent.subagents.spawn._build_children", side_effect=RuntimeError("build failed")):
                with self.assertRaises(RuntimeError):
                    delegate_task(goal="Failed task", parent_agent=parent)
            config["max_children_per_session"] = 1
            rejected = json.loads(delegate_task(goal="Over cap", parent_agent=parent))

        self.assertIn("Session children cap reached (1/1", rejected["error"])

    @patch("agent.subagents.spawn._run_single_child")
    def test_completed_children_do_not_release_slots(self, mock_run):
        mock_run.return_value = self._completed_result()
        parent = _make_mock_parent()
        parent.session_id = "session-total-test"

        with patch(
            "agent.subagents.config._load_config",
            return_value={"max_children_per_session": 2},
        ):
            for i in range(2):
                self.assertIn(
                    "results",
                    json.loads(delegate_task(goal=f"Task {i}", parent_agent=parent)),
                )
            first_rejection = json.loads(
                delegate_task(goal="Over cap", parent_agent=parent)
            )
            second_rejection = json.loads(
                delegate_task(goal="After finish", parent_agent=parent)
            )

        self.assertIn("error", first_rejection)
        self.assertIn("error", second_rejection)

    @patch("agent.subagents.spawn._run_single_child")
    def test_batch_consumes_one_slot_per_child(self, mock_run):
        mock_run.return_value = self._completed_result()
        parent = _make_mock_parent()
        parent.session_id = "session-batch-test"

        with patch(
            "agent.subagents.config._load_config",
            return_value={"max_children_per_session": 3},
        ):
            batch = json.loads(
                delegate_task(
                    tasks=[{"goal": "First batch task A"}, {"goal": "Second batch task B"}],
                    parent_agent=parent,
                )
            )
            final_slot = json.loads(
                delegate_task(goal="Single after batch", parent_agent=parent)
            )
            rejected = json.loads(
                delegate_task(goal="Over cap", parent_agent=parent)
            )

        self.assertIn("results", batch)
        self.assertIn("results", final_slot)
        self.assertIn("error", rejected)

    @patch("agent.subagents.spawn._run_single_child")
    def test_refused_routes_do_not_consume_session_slots(self, mock_run):
        mock_run.return_value = self._completed_result()
        parent = _make_mock_parent()
        parent.session_id = "session-refused-route-test"

        with patch(
            "agent.subagents.config._load_config",
            return_value={"max_children_per_session": 2},
        ):
            batch = json.loads(delegate_task(
                tasks=[
                    {"goal": "Run the supported child task"},
                    {"goal": "Refuse the unsupported route", "unsupported_parameter": True},
                ],
                parent_agent=parent,
            ))
            final_slot = json.loads(delegate_task(goal="Use the remaining slot", parent_agent=parent))
            rejected = json.loads(delegate_task(goal="Exceed the session cap", parent_agent=parent))

        self.assertEqual(len(batch["results"]), 2)
        refused = next(result for result in batch["results"] if result["status"] == "error")
        self.assertTrue(refused["route"]["refused"])
        self.assertIn("unsupported_parameter", refused["error"])
        self.assertIn("results", final_slot)
        self.assertIn("Session children cap reached (2/2", rejected["error"])
        self.assertEqual(mock_run.call_count, 2)

    @patch("agent.subagents.spawn._build_child_agent")
    @patch("agent.subagents.spawn._run_single_child")
    def test_build_failure_releases_complete_batch(self, mock_run, mock_build):
        mock_run.return_value = self._completed_result()
        mock_build.side_effect = [MagicMock(), RuntimeError("child build failed")]
        parent = _make_mock_parent()
        parent.session_id = "session-build-fail-test"

        with patch(
            "agent.subagents.config._load_config",
            return_value={"max_children_per_session": 2},
        ):
            with self.assertRaises(RuntimeError):
                delegate_task(
                    tasks=[{"goal": "First build failure task"}, {"goal": "Second build failure task"}],
                    parent_agent=parent,
                )
            mock_run.assert_not_called()

            mock_build.side_effect = None
            mock_build.return_value = MagicMock()
            retry = json.loads(
                delegate_task(
                    tasks=[{"goal": "Retry first child task"}, {"goal": "Retry second child task"}],
                    parent_agent=parent,
                )
            )

        self.assertEqual(len(retry["results"]), 2)

    @patch("agent.subagents.spawn._run_single_child")
    def test_failed_dispatch_receipt_releases_reservation(self, mock_run):
        mock_run.return_value = self._completed_result()
        parent = _make_mock_parent()
        parent.session_id = "session-receipt-fail-test"

        with patch(
            "agent.subagents.config._load_config",
            return_value={"max_children_per_session": 1},
        ):
            with patch(
                "agent.subagents.dispatch_receipts.Admission.note_delegation",
                side_effect=OSError("disk full"),
            ):
                with self.assertRaises(OSError):
                    delegate_task(goal="Unrecorded task", parent_agent=parent, request_id="receipt-fail")
            mock_run.assert_not_called()
            retry = json.loads(delegate_task(goal="Retried task", parent_agent=parent))

        self.assertIn("results", retry)

    @patch("agent.subagents.spawn._run_single_child")
    def test_cleanup_removes_session_entry(self, mock_run):
        from hermes_constants import get_hermes_home, hermes_home_key
        from agent.subagents.spawn import (
            _session_children_counts,
            _session_children_lock,
            cleanup_session_budget,
        )

        mock_run.return_value = self._completed_result()
        parent = _make_mock_parent()
        parent.session_id = "session-cleanup-test"
        home = get_hermes_home()
        budget_key = (hermes_home_key(home), parent.session_id)

        with patch(
            "agent.subagents.config._load_config",
            return_value={"max_children_per_session": 5},
        ):
            result = json.loads(delegate_task(goal="Task", parent_agent=parent))

        self.assertIn("results", result)
        with _session_children_lock:
            self.assertIn(budget_key, _session_children_counts)
        cleanup_session_budget(parent.session_id, store_home=home)
        with _session_children_lock:
            self.assertNotIn(budget_key, _session_children_counts)
        cleanup_session_budget("never-existed", store_home=home)
        cleanup_session_budget("", store_home=home)
