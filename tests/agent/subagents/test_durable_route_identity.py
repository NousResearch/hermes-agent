"""Durable routing provenance belongs to core, never to the task payload."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from agent.delegation_provider import DelegationRouteError
from agent.subagents import continuation, resumable, routes


class TestDurableRouteIdentity(TestCase):
    def setUp(self):
        self.seen = []
        self.parent = SimpleNamespace(session_id="parent")
        self.record = dict(goal="check", session_id="child", subagent_id="worker",
                           delegation_id="previous", route_request={})

        def capture(task, config, *, context):
            self.seen.append((task, context))
            raise DelegationRouteError("provider declined")

        provider = SimpleNamespace(name="fixture", route_task=capture, task_parameters=lambda config: {})
        self.enterContext(patch.object(routes, "_active_provider", return_value=provider))
        self.enterContext(patch.object(continuation.delegate_tool_config, "_load_config", return_value={}))
        missing = continuation._NOT_FOUND.format(sid="worker")
        self.enterContext(patch.object(continuation, "_claim_resume", return_value=(None, missing)))
        self.release = self.enterContext(patch.object(resumable, "release"))

    def test_only_claimed_rebuild_has_identity(self):
        with patch.object(resumable, "claim", return_value=(self.record, None)):
            spec, _, error = continuation._claim("worker", self.parent)
        self.assertIsNone(spec)
        self.assertIn("provider declined", error)
        self.release.assert_called_once_with(self.parent, "worker", self.record)
        routes.resolve_task_routes([{"goal": "check"}], {}, self.parent)
        (task, resumed), (fresh_task, fresh) = self.seen
        self.assertEqual(task, fresh_task)
        self.assertEqual(getattr(resumed, "resume_subagent_id", None), "worker")
        self.assertEqual(resumed.resume_delegation_id, "previous")
        self.assertEqual(resumed.resume_parent_session_id, "parent")
        self.assertIsNone(fresh.resume_subagent_id)
        self.assertIsNone(fresh.resume_delegation_id)
        self.assertIsNone(fresh.resume_parent_session_id)

    def test_refused_claim_never_routes(self):
        with patch.object(resumable, "claim", return_value=(None, "not owner")):
            self.assertEqual(continuation._claim("worker", self.parent), (None, None, "not owner"))
        self.assertFalse(self.seen)

    def test_task_cannot_supply_resume_identity(self):
        task = {"goal": "check", "resume_subagent_id": "worker"}
        resolved, _ = routes.resolve_task_routes([task], {}, self.parent)
        self.assertTrue(resolved[0].error)
        self.assertFalse(self.seen)

    def test_auto_resume_uses_the_same_claim_boundary(self):
        with patch("agent.subagents.auto_resume.take_claim", return_value=self.record), \
                patch.object(resumable, "_db_path_for", return_value=None):
            spec, _, error = continuation._claim("worker", self.parent, auto=True)
        self.assertIsNone(spec)
        self.assertIn("provider declined", error)
        self.assertEqual(self.seen[0][1].resume_subagent_id, "worker")
        self.release.assert_not_called()

    def test_legacy_provider_still_receives_two_arguments(self):
        def legacy(task, config):
            self.seen.append(task)
            raise DelegationRouteError("legacy declined")

        provider = SimpleNamespace(name="legacy", route_task=legacy, task_parameters=lambda config: {})
        with patch.object(routes, "_active_provider", return_value=provider):
            _, error = continuation._durable_spec("worker", self.record, self.parent)
        self.assertIn("legacy declined", error)
        self.assertEqual(self.seen, [{"goal": "check", "context": None, "index": 0}])
