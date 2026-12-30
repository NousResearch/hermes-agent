"""T1-24: structured-output schema on delegate_task.

Per-task ``output_schema`` (JSON Schema object): the child receives the
schema as an explicit output contract, the parent validates the child's
final answer with jsonschema, and on failure sends exactly ONE bounded
retry turn carrying the validation errors. Result entries gain
``schema_valid`` / ``schema_errors`` / ``schema_retries`` ONLY when a
schema was requested — schema-less calls keep a byte-identical result
shape (wire-shape pinning).

Pattern from: github/copilot-cli ctx.agent(prompt, {schema}) — PATTERN
ONLY, zero code/prompt text copied (proprietary).
"""

import json
import threading
from unittest.mock import MagicMock, patch

import pytest

from agent.subagents.spawn import (
    _run_single_child,
    delegate_task,
)
from agent.subagents.output_schema import (
    append_output_contract,
    build_retry_message,
    coerce_output_schema,
    validate_output,
)

ADDRESS_SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "zip": {"type": "string"},
    },
    "required": ["city"],
}


# ---------------------------------------------------------------------------
# Helper-module unit tests
# ---------------------------------------------------------------------------


class TestValidateOutput:
    def test_valid_json_matching_schema(self):
        ok, errors = validate_output('{"city": "Berlin"}', ADDRESS_SCHEMA)
        assert ok is True
        assert errors == []

    def test_json_violating_schema_reports_errors(self):
        ok, errors = validate_output('{"zip": "10115"}', ADDRESS_SCHEMA)
        assert ok is False
        assert errors
        assert any("city" in e for e in errors)

    def test_non_json_text_reports_parse_error(self):
        ok, errors = validate_output("I could not produce JSON, sorry.", ADDRESS_SCHEMA)
        assert ok is False
        assert errors

    def test_code_fenced_json_is_accepted(self):
        text = '```json\n{"city": "Oslo"}\n```'
        ok, errors = validate_output(text, ADDRESS_SCHEMA)
        assert ok is True
        assert errors == []

    def test_json_embedded_in_prose_is_extracted(self):
        text = 'Here is the result:\n{"city": "Lima"}\nHope that helps!'
        ok, _ = validate_output(text, ADDRESS_SCHEMA)
        assert ok is True

    def test_empty_text_is_invalid(self):
        ok, errors = validate_output("", ADDRESS_SCHEMA)
        assert ok is False
        assert errors

    def test_fenced_json_with_trailing_prose_is_accepted(self):
        """A fenced answer followed by prose that itself contains a brace: the old extractor cut to
        the LAST closer in the text, so the span ran past the payload into the prose and the answer
        came back "Response is not valid JSON: Extra data: line 2 column 1" — burning the one
        bounded retry on a correct answer."""
        text = '```json\n{"city": "Oslo"}\n```\n\nNote: the `{city}` block above is the answer.\n'
        ok, errors = validate_output(text, ADDRESS_SCHEMA)
        assert ok is True, errors
        assert errors == []

    def test_bare_json_with_trailing_prose_brace_is_accepted(self):
        """Same class, unfenced, in the shape the child loop actually appends: the
        file-mutation-verifier footer carries "Run `git status` to confirm {…}"."""
        text = (
            '{"city": "Lima"}\n\n'
            "\u26a0\ufe0f File-mutation verifier: 1 file(s) were NOT modified this turn despite any "
            "wording above. Run `git status` or `read_file` to confirm {see above}.\n"
        )
        ok, errors = validate_output(text, ADDRESS_SCHEMA)
        assert ok is True, errors

    def test_leading_prose_brace_before_json_is_accepted(self):
        """Prose BEFORE the payload, with its own brace, must not derail the span either."""
        ok, errors = validate_output('Findings (cross-ref {x}):\n{"city": "Kyiv"}\n', ADDRESS_SCHEMA)
        assert ok is True, errors

    @pytest.mark.parametrize("text", [
        'See [1]: {"city": "Oslo"}', 'See [1]: {"city": "Oslo", "tags": []}', 'See [1] and [2]: {"city": "Oslo"}',
        "[INFO] x\n" * 300 + '{"city": "Oslo"}',
    ], ids=["citation", "citation_and_array", "two_citations", "log_tags"])
    def test_brackets_before_the_answer_are_not_the_answer(self, text):
        ok, errors = validate_output(text, ADDRESS_SCHEMA)
        assert ok is True, errors

    def test_array_answer_after_a_format_note_is_accepted(self):
        ok, errors = validate_output('Format was {"k": ...} as asked:\n["a", "b"]', {"type": "array"})
        assert ok is True, errors

    @pytest.mark.parametrize("text", [
        '{result: {"city": "Lima"}, "error": "incomplete"}', '[{"city": "Lima"}, {"city": "Os',
        '{"city": "Lima"}\n{"city": "Oslo"}',
    ], ids=["broken_wrapper", "cut_off_array", "two_answers"])
    def test_part_of_an_answer_is_not_accepted_as_the_answer(self, text):
        assert validate_output(text, ADDRESS_SCHEMA)[0] is False


class TestPromptPlumbing:
    def test_contract_block_carries_schema(self):
        out = append_output_contract("base context", ADDRESS_SCHEMA)
        assert "base context" in out
        assert "OUTPUT CONTRACT" in out
        assert '"city"' in out


    def test_retry_message_carries_verbatim_errors(self):
        msg = build_retry_message(["'city' is a required property"])
        assert "'city' is a required property" in msg
        assert "JSON" in msg


# ---------------------------------------------------------------------------
# _run_single_child validation + bounded retry
# ---------------------------------------------------------------------------


class _StubChild:
    """Minimal child agent double (mirrors test_delegate_kanban_isolation)."""

    tool_progress_callback = None
    _delegate_saved_tool_names: list = []
    _credential_pool = None
    _subagent_id = None  # skip registry
    _delegate_depth = 1
    _parent_subagent_id = None
    _delegate_output_schema: dict | None = None
    model = "test-model"
    session_prompt_tokens = 0
    session_completion_tokens = 0
    session_estimated_cost_usd = 0.0
    session_reasoning_tokens = 0

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list = []

    def get_activity_summary(self):
        return {"api_call_count": 1, "max_iterations": 5, "current_tool": None}

    def run_conversation(self, user_message, task_id=None, **_kwargs):
        self.calls.append(user_message)
        text = self.responses.pop(0)
        return {
            "final_response": text,
            "completed": True,
            "api_calls": 1,
            "messages": [],
        }

    def close(self):
        return None


class _StubParent:
    _current_task_id = None
    _delegate_depth = 0

    def _touch_activity(self, _desc):
        return None


def _run(child):
    return _run_single_child(0, "produce the address", child, _StubParent())


def test_child_trace_counts_occurrences_not_replayed_rows_or_provider_ids():
    from agent.subagents.child_run import _build_tool_trace

    call = {"id": "x", "function": {"name": "lookup"}}
    first = {"role": "assistant", "tool_calls": [call], "_tool_call_uids": {"x": "a"}}
    folded = {"role": "assistant", "tool_calls": [call, call], "_tool_call_uids": {"x": ["a", "b"]}}
    result = {"role": "tool", "tool_call_id": "x"}
    trace = _build_tool_trace([first, folded, {**result, "_tool_call_uid": "b", "content": "BB"},
                               {**result, "_tool_call_uid": "a", "content": "A"}])
    assert [entry.get("result_bytes") for entry in trace] == [1, 2]
    orphan = {**result, "_tool_call_uid": "gone", "content": "unrelated"}
    assert "result_bytes" not in _build_tool_trace([first, orphan])[0]
    legacy = {"role": "assistant", "tool_calls": [call]}
    assert len(_build_tool_trace([legacy, legacy])) == 2
    # An id repeated in a single response may share one uid. Keep both slots on replay.
    repeated = {**first, "tool_calls": [call, call]}
    failed = {**result, "_tool_call_uid": "a", "content": '{"error":"failed"}'}
    ok = {**result, "_tool_call_uid": "a", "content": "ok"}
    trace = _build_tool_trace([repeated, failed, ok, repeated, failed, ok])
    assert [entry.get("status") for entry in trace] == ["error", "ok"]


class TestRunSingleChildSchemaValidation:
    def test_valid_first_try_no_retry(self):
        child = _StubChild(['{"city": "Berlin"}'])
        child._delegate_output_schema = ADDRESS_SCHEMA
        entry = _run(child)
        assert entry["status"] == "completed"
        assert entry["schema_valid"] is True
        assert "schema_errors" not in entry
        assert len(child.calls) == 1

    def test_invalid_then_retry_then_valid(self):
        child = _StubChild(["not json at all", '{"city": "Oslo"}'])
        child._delegate_output_schema = ADDRESS_SCHEMA
        entry = _run(child)
        assert entry["schema_valid"] is True
        assert entry["schema_retries"] == 1
        # retry turn carried the validation errors
        assert len(child.calls) == 2
        assert "rejected" in child.calls[1] or "JSON" in child.calls[1]
        # final summary is the retried (valid) answer
        assert json.loads(entry["summary"])["city"] == "Oslo"

    def test_invalid_twice_surfaces_errors_and_stops(self):
        child = _StubChild(["nope", "still nope"])
        child._delegate_output_schema = ADDRESS_SCHEMA
        entry = _run(child)
        assert entry["schema_valid"] is False
        assert entry["schema_errors"]
        assert entry["schema_retries"] == 1
        # exactly ONE retry — bounded
        assert len(child.calls) == 2

    def test_retry_exception_degrades_to_invalid(self):
        child = _StubChild(["nope"])
        child._delegate_output_schema = ADDRESS_SCHEMA

        original = child.run_conversation

        def flaky(user_message, task_id=None, **kw):
            if child.calls:
                raise RuntimeError("child died on retry")
            return original(user_message, task_id=task_id, **kw)

        child.run_conversation = flaky
        entry = _run(child)
        assert entry["schema_valid"] is False
        assert entry["schema_errors"]

    def test_no_schema_keeps_legacy_result_shape(self):
        """Schema-less calls must not gain new keys (wire-shape pinning)."""
        child = _StubChild(['{"city": "Berlin"}'])
        entry = _run(child)
        assert "schema_valid" not in entry
        assert "schema_errors" not in entry
        assert "schema_retries" not in entry
        assert len(child.calls) == 1

    def test_failed_child_skips_validation(self):
        """A child with no output never gets a schema retry turn."""
        child = _StubChild([""])
        child._delegate_output_schema = ADDRESS_SCHEMA
        entry = _run(child)
        assert entry["status"] == "failed"
        assert len(child.calls) == 1
        assert entry.get("schema_valid") is False

    def test_only_a_failed_run_loses_a_passing_verdict(self):
        """A refusal notice quotes the JSON written so far, and redacting a secret in it validates the text
        again: neither makes it an answer. An answer recovered on the last allowed call is one."""
        def entry_for(quoted, **outcome):
            child = _StubChild([quoted])
            child._delegate_output_schema = ADDRESS_SCHEMA
            run = child.run_conversation
            child.run_conversation = lambda *a, **kw: {**run(*a, **kw), "completed": False, **outcome}
            entry = _run(child)
            assert len(child.calls) == 1
            return entry

        secret = "sk-ant-" + "syntheticdelegationcredential" * 3
        for city in ("Berlin", secret):
            entry = entry_for("The safety filter refused this request.\n\nProvider said: " + json.dumps({"city": city}),
                              failed=True, error="content_policy_blocked: model declined")
            assert entry["status"] == "failed" and secret not in entry["summary"]
            assert entry["schema_valid"] is False and entry["schema_errors"] and "schema_note" not in entry

        entry = entry_for('{"city": "Berlin"}')
        assert entry["status"] == "completed" and entry["schema_valid"] is True and "schema_errors" not in entry

    def test_schema_failure_returns_raw_text_with_schema_valid_false(self):
        """A final answer that still violates the contract after the bounded retry is NOT discarded: the
        child did the work (audits of 400-4100 s were written off over a stray fence or one missing
        field). The parent gets the raw text as ``summary`` with status "completed", ``schema_valid``
        false, ``schema_errors`` populated and a ``schema_note`` saying the text is unvalidated."""
        prose = 'Findings:\n```json\n{"town": "Oslo"}\n```\nlet me know.'
        child = _StubChild([prose, prose])
        child._delegate_output_schema = ADDRESS_SCHEMA
        entry = _run(child)
        assert entry["status"] == "completed"
        assert entry["summary"] == prose
        assert entry["schema_valid"] is False
        assert entry["schema_errors"] and entry["schema_retries"] == 1
        assert "UNVALIDATED" in entry["schema_note"]
        assert "error" not in entry
        assert len(child.calls) == 2  # exactly one bounded retry

    def test_prose_wrapped_array_answer_validates(self):
        """A fenced JSON array with prose around it is the answer, not a violation: the extractor
        used to slice it to its first..last object and reject every array-shaped result."""
        text = 'Verdicts below.\n```json\n[{"n": 1}, {"n": 2}]\n```\n'
        child = _StubChild([text])
        child._delegate_output_schema = {"type": "array", "items": {"type": "object"}}
        entry = _run(child)
        assert entry["schema_valid"] is True and len(child.calls) == 1


    def test_retry_keeps_tool_evidence_before_a_steer_with_missing_or_stale_index(self):
        from agent.subagents.child_run import _build_tool_trace, _validate_child_output_schema

        call = {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "lookup"}}]}
        tool = {"role": "tool", "tool_call_id": "a", "content": "Berlin"}
        steer = {"role": "user", "display_kind": "steer", "content": "include postcode"}

        class Child(_StubChild):
            _delegate_output_schema = ADDRESS_SCHEMA

            def run_conversation(self, user_message, task_id=None, **kwargs):
                rows = [*kwargs["conversation_history"], *self.responses, call, tool, steer]
                result = {"messages": rows, "final_response": '{"city":"Berlin"}'}
                if self.responses:
                    result["current_turn_user_idx"] = len(rows) - 1  # stale index now points at /steer
                return result

        # A legacy producer may omit the opener or return no user-originated row at all.
        for prefix, correction in [([], []), ([{"role": "user", "content": "original"}], []),
                                   ([], [{"role": "user", "content": "correct the answer"}])]:
            history = [*prefix, {"role": "assistant", "content": "not json"}]
            result = {"final_response": "not json", "messages": history}
            _validate_child_output_schema(Child(correction), result, 0, "child-0", None)
            assert result["messages"] == [*history, *correction, call, tool, steer]
            trace = _build_tool_trace(result["messages"])
            assert len(trace) == 1 and trace[0]["status"] == "ok"

    def test_retry_reanchors_after_compaction_invalidates_the_index(self):
        from agent.subagents.child_run import _validate_child_output_schema

        history = [{"role": "assistant", "content": "not json"}]
        reply = {"role": "assistant", "content": '{"city":"Berlin"}'}

        class Child(_StubChild):
            _delegate_output_schema = ADDRESS_SCHEMA

            def run_conversation(self, user_message, task_id=None, **kwargs):
                self.opener = {"role": "user", "content": user_message}
                return {"current_turn_user_idx": 8, "final_response": reply["content"],
                        "messages": [{"role": "assistant", "content": "summary"}, self.opener, reply]}

        child = Child([])
        result = {"final_response": "not json", "messages": history}
        _validate_child_output_schema(child, result, 0, "child-0", None)
        assert result["messages"] == [*history, child.opener, reply]

    def test_answer_followed_by_verifier_footer_is_not_a_failure(self):
        """End-to-end invariant for the audit trail: a child whose final text is valid JSON plus the
        loop's file-mutation-verifier footer (which contains a brace) must be recorded as a SCHEMA
        PASS on the first try — no failed status, no burned retry. Status-based watchers counted
        these as verifier failures while the sign-off was consumed."""
        text = (
            '{"city": "Berlin"}\n\n'
            "\u26a0\ufe0f File-mutation verifier: 1 file(s) were NOT modified this turn. "
            "Run `git status` to confirm {see above}.\n"
        )
        child = _StubChild([text])
        child._delegate_output_schema = ADDRESS_SCHEMA
        entry = _run(child)
        assert entry["status"] == "completed"
        assert entry["schema_valid"] is True
        assert "schema_errors" not in entry
        assert "schema_note" not in entry
        assert len(child.calls) == 1  # the answer was understood; no correction turn spent

    def test_schema_valid_entry_still_completed(self):
        """Guard: schema_valid=True keeps status="completed" untouched."""
        child = _StubChild(['{"city": "Berlin"}'])
        child._delegate_output_schema = ADDRESS_SCHEMA
        entry = _run(child)
        assert entry["status"] == "completed"
        assert "error" not in entry

    def test_retry_turn_runs_in_delegated_child_context(self, monkeypatch):
        """The retry is a second run_conversation on the child, issued from the parent's
        thread where HERMES_KANBAN_TASK is set. Unwrapped it carries the worker's identity,
        so the kanban stop guard nudges the child toward a board tool it does not have
        (#109735 / #87671)."""
        from agent.delegation_context import is_delegated_child_context
        from agent.subagents.child_run import _validate_child_output_schema

        monkeypatch.setenv("HERMES_KANBAN_TASK", "t_parent")
        seen: list = []

        class _Child(_StubChild):
            session_id = "sess-child"

            def run_conversation(self, user_message, task_id=None, **_kwargs):
                seen.append(is_delegated_child_context())
                return super().run_conversation(user_message, task_id, **_kwargs)

        child = _Child(['{"city": "Berlin"}'])
        child._delegate_output_schema = ADDRESS_SCHEMA
        _validate_child_output_schema(child, {"final_response": "not json", "api_calls": 1}, 0, "child-0", None)
        assert seen == [True]
        assert is_delegated_child_context() is False

    def test_schema_retry_second_turn_reports_the_restored_primary_live_route(self, monkeypatch):
        """A retry is another child turn; its turn-start primary restore must reach the live row."""
        from agent.agent_runtime_helpers import restore_primary_runtime
        from agent.subagents.child_run import _validate_child_output_schema

        events = []

        def stub_restore_fields(agent, rt, primary_provider, primary_model, *_args, **_kwargs):
            agent.model, agent.provider = primary_model, primary_provider
            agent.route_change_callback(model=primary_model, provider=primary_provider)

        class _Child(_StubChild):
            _delegate_output_schema = ADDRESS_SCHEMA
            _fallback_activated = True
            _primary_runtime = {
                "provider": "primary-provider", "model": "primary-model",
                "base_url": "https://primary.example/v1",
            }
            _provider_fallback_route = ("fallback-model", "fallback-provider")
            model = "fallback-model"
            provider = "fallback-provider"
            _rate_limited_until = 0
            _restore_wait_logged = False

            def route_change_callback(self, *, model=None, provider=None):
                events.append((model, provider))

            def run_conversation(self, user_message, task_id=None, **kwargs):
                assert restore_primary_runtime(self) is True
                return super().run_conversation(user_message, task_id, **kwargs)

        monkeypatch.setattr("agent.agent_runtime_helpers._primary_reset_gate_blocks",
                            lambda *_a, **_kw: (False, None, False))
        monkeypatch.setattr("agent.agent_runtime_helpers._primary_quota_reopened_early",
                            lambda *_a, **_kw: False)
        monkeypatch.setattr("agent.route_binding.reinstall_primary_runtime", stub_restore_fields)
        monkeypatch.setattr("agent.fallback_cooldown._is_entitlement_rejected", lambda *_a, **_kw: False)
        monkeypatch.setattr("hermes_cli.chat_catalog.is_known_non_chat_model", lambda *_a, **_kw: False)

        child = _Child(['{"city": "Oslo"}'])
        result = {"final_response": "not json", "messages": [], "api_calls": 1}
        outcome = _validate_child_output_schema(child, result, 0, "child-0", None)

        assert outcome.retries == 1 and outcome.valid is True
        assert (child.model, child.provider) == ("primary-model", "primary-provider")
        assert events == [("primary-model", "primary-provider")]


# ---------------------------------------------------------------------------
# delegate_task dispatch-time schema handling
# ---------------------------------------------------------------------------


def _make_mock_parent():
    parent = MagicMock()
    parent._delegate_depth = 0
    parent._active_children = []
    parent._active_children_lock = threading.Lock()
    return parent


class TestDelegateTaskDispatch:
    def test_non_dict_output_schema_rejected(self):
        with (
            patch("agent.subagents.config._load_config", return_value={}),
            patch(
                "agent.subagents.routes._resolve_delegation_credentials",
                return_value={
                    "provider": None,
                    "model": None,
                    "base_url": None,
                    "api_key": None,
                    "api_mode": None,
                },
            ),
        ):
            out = delegate_task(
                tasks=[
                    {"goal": "Summarize the release notes for module A", "output_schema": "not-a-dict"},
                    {"goal": "Summarize the release notes for module B"},
                ],
                parent_agent=_make_mock_parent(),
            )
        payload = json.loads(out)
        assert payload.get("error")
        assert "output_schema" in payload["error"]

    def test_invalid_json_schema_rejected_at_dispatch(self):
        with (
            patch("agent.subagents.config._load_config", return_value={}),
            patch(
                "agent.subagents.routes._resolve_delegation_credentials",
                return_value={
                    "provider": None,
                    "model": None,
                    "base_url": None,
                    "api_key": None,
                    "api_mode": None,
                },
            ),
        ):
            out = delegate_task(
                tasks=[
                    {"goal": "Summarize the release notes for module A", "output_schema": {"type": 42}},
                    {"goal": "Summarize the release notes for module B"},
                ],
                parent_agent=_make_mock_parent(),
            )
        payload = json.loads(out)
        assert payload.get("error")
        assert "output_schema" in payload["error"]

    def test_child_receives_contract_and_schema_attr(self):
        """The built child carries the schema attr and its context gains
        the output-contract block."""
        captured = {}

        def fake_build(**kwargs):
            captured.update(kwargs)
            child = _StubChild(['{"city": "Rio"}'])
            return child

        with (
            patch("agent.subagents.config._load_config", return_value={}),
            patch(
                "agent.subagents.routes._resolve_delegation_credentials",
                return_value={
                    "provider": None,
                    "model": None,
                    "base_url": None,
                    "api_key": None,
                    "api_mode": None,
                },
            ),
            patch(
                "agent.subagents.spawn._build_child_preserving_parent_tools",
                side_effect=fake_build,
            ),
        ):
            out = delegate_task(
                goal="produce the address",
                context="base context",
                output_schema=ADDRESS_SCHEMA,
                parent_agent=_make_mock_parent(),
            )
        payload = json.loads(out)
        assert "OUTPUT CONTRACT" in (captured.get("context") or "")
        results = payload.get("results") or []
        assert results and results[0].get("schema_valid") is True


# ---------------------------------------------------------------------------
# References stay inside the (model-written) schema
# ---------------------------------------------------------------------------


# (schema, matching value, value it must refuse): references that need no request although they do not start with "#"
OFFLINE_REFERENCES = [
    pytest.param({"$ref": "https://json-schema.org/draft/2020-12/schema"},
                 {"type": "string"}, {"type": 7}, id="bundled-meta-schema"),
    pytest.param({"type": "object", "properties": {"city": {"$ref": "city.json"}},
                  "$defs": {"city": {"$id": "city.json", "type": "string"}}},
                 {"city": "Oslo"}, {"city": 7}, id="embedded-id"),
    pytest.param({"$id": "https://example.com/root.json", "type": "object",
                  "properties": {"city": {"$ref": "https://example.com/city.json"}},
                  "$defs": {"city": {"$id": "city.json", "type": "string"}}},
                 {"city": "Oslo"}, {"city": 7}, id="absolute-embedded-id"),
    pytest.param({"type": "object", "properties": {"place": {"$ref": "#/$defs/place"}},
                  "$defs": {"place": {"$id": "https://example.com/places/", "properties": {"city": {"$ref": "city.json"}},
                                      "$defs": {"city": {"$id": "city.json", "type": "string"}}}}},
                 {"place": {"city": "Oslo"}}, {"place": {"city": 7}}, id="nested-id-scope"),
    pytest.param({"type": "object", "properties": {"child": {"$ref": ""}}},
                 {"child": {"child": {}}}, {"child": {"child": 7}}, id="empty-recursive"),
]


class TestSchemaReferencesStayLocal:
    @pytest.mark.parametrize("keyword", ["$ref", "$dynamicRef"])
    def test_non_local_reference_rejected_at_dispatch(self, keyword):
        schema, error = coerce_output_schema(
            {"type": "object", "properties": {"city": {keyword: "https://example.com/city.json"}}}
        )
        assert schema is None
        assert "#/$defs/" in error

    def test_delegate_task_refuses_a_remote_reference_before_building_a_child(self, schema_server):
        url, requests = schema_server
        with (
            patch("agent.subagents.config._load_config", return_value={}),
            patch("agent.subagents.spawn._build_child_preserving_parent_tools",
                  side_effect=lambda **_kw: _StubChild(['{"city": "Rio"}'])) as build,
        ):
            out = delegate_task(
                goal="produce the address",
                output_schema={"type": "object", "properties": {"city": {"$ref": f"{url}/city.json"}}},
                parent_agent=_make_mock_parent(),
            )
        assert "self-contained" in json.loads(out)["error"]
        build.assert_not_called()
        assert requests == []

    @pytest.mark.parametrize("ref", ["#/$defs/cty", "#/type"], ids=["dangling", "non-schema-target"])
    def test_a_broken_reference_keeps_the_finished_answer_and_asks_for_no_correction(self, ref):
        child = _StubChild(['{"city": "Rio"}', "I cannot fix the schema reference"])
        child._delegate_output_schema = {"type": "object", "properties": {"city": {"$ref": ref}}}
        entry = _run(child)
        assert entry["status"] == "completed"
        assert '{"city": "Rio"}' in entry["summary"]
        assert entry["schema_valid"] is False
        assert entry["schema_errors"][0].startswith("output_schema ")
        assert len(child.calls) == 1

    @pytest.mark.parametrize(("schema", "good", "bad"), OFFLINE_REFERENCES)
    def test_a_reference_that_resolves_offline_is_accepted_and_checked(self, schema, good, bad):
        accepted, error = coerce_output_schema(schema)
        assert error is None
        assert validate_output(json.dumps(good), accepted) == (True, [])
        assert validate_output(json.dumps(bad), accepted)[0] is False

    @pytest.mark.parametrize("schema", [
        {"$id": "https://example.com/root.json", "properties": {"city": {"$ref": "city.json"}}},
        # city.json is only known below other/, so the same name elsewhere is a different document
        {"properties": {"city": {"$ref": "city.json"}},
         "$defs": {"other": {"$id": "https://example.com/other/",
                             "$defs": {"city": {"$id": "city.json", "type": "string"}}}}},
        # jsonschema files city.json under schemas/schemas/ here, so validation could not find it either
        {"$id": "schemas/root.json", "properties": {"city": {"$ref": "city.json"}},
         "$defs": {"city": {"$id": "city.json", "type": "string"}}},
    ], ids=["relative-to-remote-id", "id-from-another-scope", "relative-root-id"])
    def test_a_relative_reference_to_an_unknown_document_is_refused(self, schema):
        accepted, error = coerce_output_schema(schema)
        assert accepted is None
        assert "self-contained" in error

    def test_an_embedded_reference_is_accepted_without_jsonschema(self):
        schema = {"properties": {"city": {"$ref": "city.json"}},
                  "$defs": {"city": {"$id": "city.json", "type": "string"}}}
        absent = dict.fromkeys(["jsonschema", "jsonschema.validators", "jsonschema_specifications", "referencing",
                                "referencing.jsonschema"])
        with patch.dict("sys.modules", absent):
            assert coerce_output_schema(schema) == (schema, None)
            assert validate_output('{"city": "Oslo"}', schema) == (True, [])

    def test_local_reference_still_validates(self):
        schema, error = coerce_output_schema({
            "type": "object",
            "properties": {"city": {"$ref": "#/$defs/city"}},
            "$defs": {"city": {"type": "string"}},
            "required": ["city"],
        })
        assert error is None
        assert validate_output('{"city": "Oslo"}', schema) == (True, [])
        assert validate_output('{"city": 7}', schema)[0] is False

    @pytest.mark.parametrize(("ref", "expected"), [
        ("{url}/city.json", "unresolvable reference: http://127.0.0.1:"),
        ("#/$defs/cty", "unresolvable reference: /$defs/cty"),
        ("#/$defs/" + "c" * 5000, "unresolvable reference: /$defs/ccc"),
        ("#/type", "could not be applied"),
    ], ids=["remote", "dangling-local", "dangling-long", "non-schema-target"])
    def test_broken_reference_fails_validation_without_fetch(self, schema_server, ref, expected):
        url, requests = schema_server
        schema = {
            "type": "object",
            "properties": {"city": {"$ref": ref.format(url=url)}},
            "$defs": {"city": {"type": "string"}},
        }

        ok, errors = validate_output('{"city": "Berlin"}', schema)

        assert ok is False
        assert expected in errors[0]
        assert len(errors[0]) < 400
        assert "properties" not in errors[0]  # the schema is not pasted back into the retry turn
        assert requests == []
