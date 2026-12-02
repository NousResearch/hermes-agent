"""A dynamic schema override that returns None means "no overrides", not "the override failed".

``arg_validation._served_parameters`` read ``.get`` straight off the override's return value, so a
None return raised and the ``except`` arm skipped argument checks for that tool *entirely*. The one
built-in that returns None today is ``skill_manage`` (its override returns None whenever the profile
leaves ``skills.index_desc_limit`` at the default), so the tool with the union-shaped ``operations``
argument shipped with no pre-flight check at all: a wrong top-level key reached the handler's legacy
flat shape and died as "Skill name is required." instead of naming the argument the model got wrong.
"""

import json

from tools.calls import handle_function_call
from tools.registry import registry


def test_override_returning_none_still_refuses_a_wrong_call_shape():
    refused = json.loads(handle_function_call("skill_manage", {"actions": []}, task_id="t"))

    assert "operations" in refused["error"] and "NOT invoked" in refused["error"]
    # The legacy flat fallback the call used to reach instead, with its unrelated complaint.
    assert "Skill name is required" not in refused["error"]


def test_override_returning_none_is_not_treated_as_a_failed_override():
    """A synthetic built-in whose override returns None keeps every argument check."""
    entry = registry.get_entry("process_manage")
    assert entry is not None
    registry.register(
        name="probe_none_override", toolset="probe", handler=entry.handler,
        schema={"name": "probe_none_override", "description": "probe",
                "parameters": {"type": "object", "properties": {"needed": {"type": "string"}},
                               "required": ["needed"]}},
        dynamic_schema_overrides=lambda: None)
    try:
        refused = json.loads(handle_function_call("probe_none_override", {"other": "x"}, task_id="t"))
        assert "needed" in refused["error"] and "NOT invoked" in refused["error"]
    finally:
        registry.deregister("probe_none_override")
