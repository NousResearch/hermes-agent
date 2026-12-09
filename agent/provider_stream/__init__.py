"""Provider-streamed error handling split out of ``agent/chat_completion_helpers.py``.

- ``errors``: ``ProviderStreamError`` plus the parsing that turns text a provider streamed as
  content (SSE ``event: error`` frames, bare JSON error bodies) into one.

Import the topic module directly; this package re-exports nothing.
"""

__all__: list[str] = []
