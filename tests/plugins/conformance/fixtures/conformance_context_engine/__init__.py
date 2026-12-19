"""Frozen context engine plugin for the plugin-kind conformance suite.

Written the way the context engine guide tells an external author to write one: a
``ContextEngine`` subclass handed to ``ctx.register_context_engine`` from ``register(ctx)``,
importing only names on the published plugin API. Selected by ``context.engine`` (category
discovery) or loaded by ``plugins.enabled`` (general discovery). Keep it frozen; a change here is a
change to what existing context engines are promised.

Every callback appends one JSON line (with the process id) to
``<HERMES_HOME>/conformance-events.jsonl`` so the tests read outcomes, not plugin internals.
"""

import json
import os

from agent.context_engine import ContextEngine
from hermes_constants import get_hermes_home

ENGINE_NAME = "conformance_engine"


def _record(event, **fields):
    with open(get_hermes_home() / "conformance-events.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": event, "pid": os.getpid(), **fields}, default=repr) + "\n")


class ConformanceEngine(ContextEngine):
    @property
    def name(self):
        return ENGINE_NAME

    def update_from_response(self, usage):
        self.last_prompt_tokens = usage.get("prompt_tokens", 0)
        _record("update_from_response", usage=usage)

    def should_compress(self, prompt_tokens=None):
        _record("should_compress", prompt_tokens=prompt_tokens)
        return (prompt_tokens or 0) > 1000

    def compress(self, messages, current_tokens=None, **kwargs):
        _record("compress", count=len(messages), current_tokens=current_tokens)
        return messages[-1:]


def _ctx_status(raw_args):
    return "conformance-engine:" + raw_args


def register(ctx):
    _record("register")
    ctx.register_context_engine(ConformanceEngine())
    ctx.register_command("conformance-engine-status", _ctx_status, description="Conformance engine status")
