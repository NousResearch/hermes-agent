"""Frozen gateway platform plugin for the plugin-kind conformance suite.

Written the way the platform adapter guide tells an external author to write one: a
``BasePlatformAdapter`` subclass handed to ``ctx.register_platform``, importing only names on the
published plugin API. Keep it frozen; a change here is a change to what existing platform plugins
are promised.

Every callback appends one JSON line (with the process id) to
``<HERMES_HOME>/conformance-events.jsonl`` so the tests read outcomes, not plugin internals.
"""

import json
import os

from gateway.config import Platform
from gateway.platforms.base import BasePlatformAdapter, SendResult
from hermes_constants import get_hermes_home

PLATFORM_NAME = "conformance"


def _record(event, **fields):
    with open(get_hermes_home() / "conformance-events.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": event, "pid": os.getpid(), **fields}, default=repr) + "\n")


class ConformanceAdapter(BasePlatformAdapter):
    def __init__(self, config):
        super().__init__(config=config, platform=Platform(PLATFORM_NAME))
        self._sent = 0
        _record("adapter_created", extra=dict(config.extra))

    async def connect(self, *, is_reconnect=False):
        self._mark_connected()
        _record("connect", is_reconnect=is_reconnect)
        return True

    async def disconnect(self):
        self._mark_disconnected()
        _record("disconnect")

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self._sent += 1
        _record("send", chat_id=chat_id, content=content, reply_to=reply_to)
        return SendResult(success=True, message_id=f"conformance-{self._sent}")

    async def get_chat_info(self, chat_id):
        return {"name": chat_id, "type": "dm"}


def _check():
    return True


def _validate(config):
    return config.extra.get("valid", True) is not False


def _on_unload():
    _record("on_unload")


def register(ctx):
    _record("register")
    ctx.register_platform(
        name=PLATFORM_NAME, label="Conformance", adapter_factory=ConformanceAdapter, check_fn=_check,
        validate_config=_validate, required_env=["CONFORMANCE_PLATFORM_TOKEN"],
        install_hint="nothing to install", emoji="🧪", platform_hint="You are on the conformance platform.",
    )
    ctx.on_unload(_on_unload)
