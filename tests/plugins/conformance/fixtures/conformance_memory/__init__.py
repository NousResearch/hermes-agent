"""Frozen memory provider plugin for the plugin-kind conformance suite.

Written the way the memory provider guide tells an external author to write one: a
``MemoryProvider`` subclass handed to ``ctx.register_memory_provider`` from ``register(ctx)``,
importing only names on the published plugin API. Activated by ``memory.provider``, never by
``plugins.enabled``. Keep it frozen; a change here is a change to what existing memory providers
are promised.

Every callback appends one JSON line (with the process id) to
``<HERMES_HOME>/conformance-events.jsonl`` so the tests read outcomes, not plugin internals.
"""

import json
import os

from agent.memory_provider import MemoryProvider
from hermes_constants import get_hermes_home

PROVIDER_NAME = "conformance_memory"

RECALL_SCHEMA = {
    "name": "conformance_memory_recall",
    "description": "Return what the conformance provider remembers.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
}

PROBE_SCHEMA = {
    "name": "conformance_memory_probe",
    "description": "A registry tool the provider's register(ctx) adds.",
    "parameters": {"type": "object", "properties": {}},
}


def _record(event, **fields):
    with open(get_hermes_home() / "conformance-events.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": event, "pid": os.getpid(), **fields}, default=repr) + "\n")


class ConformanceMemory(MemoryProvider):
    @property
    def name(self):
        return PROVIDER_NAME

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        self._session_id = session_id
        _record("initialize", session_id=session_id, keys=sorted(kwargs))

    def system_prompt_block(self):
        return "conformance memory is active"

    def prefetch(self, query, *, session_id=""):
        _record("prefetch", query=query, session_id=session_id)
        return "recalled:" + query

    def sync_turn(self, user_content, assistant_content, *, session_id=""):
        _record("sync_turn", user=user_content, assistant=assistant_content, session_id=session_id)

    def get_tool_schemas(self):
        return [RECALL_SCHEMA]

    def handle_tool_call(self, tool_name, args, **kwargs):
        _record("handle_tool_call", tool_name=tool_name, args=args)
        return json.dumps({"recall": args.get("query")})

    def shutdown(self):
        _record("shutdown")


def _probe(args, **kwargs):
    return json.dumps({"probe": True, "pid": os.getpid()})


def register(ctx):
    _record("register")
    ctx.register_memory_provider(ConformanceMemory())
    ctx.register_tool(name="conformance_memory_probe", toolset="conformance_memory", schema=PROBE_SCHEMA,
                      handler=_probe, description="A registry tool the provider's register(ctx) adds.")
