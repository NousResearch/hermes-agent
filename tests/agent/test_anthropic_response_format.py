"""Tests for _translate_anthropic_response_format."""

from __future__ import annotations

from agent.auxiliary_client import _translate_anthropic_response_format


def test_json_object_omits_output_config_format():
    kwargs: dict = {}
    _translate_anthropic_response_format(kwargs, {"type": "json_object"})
    assert "output_config" not in kwargs


def test_json_object_preserves_existing_output_config_without_format():
    kwargs: dict = {"output_config": {"effort": "high"}}
    _translate_anthropic_response_format(kwargs, {"type": "json_object"})
    assert kwargs["output_config"] == {"effort": "high"}
    assert "format" not in kwargs["output_config"]


def test_json_schema_sets_output_config_format():
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "additionalProperties": False}
    kwargs: dict = {}
    _translate_anthropic_response_format(kwargs, {"type": "json_schema", "json_schema": {"schema": schema}})
    assert kwargs["output_config"] == {"format": {"type": "json_schema", "schema": schema}}
