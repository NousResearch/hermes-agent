"""The untrusted-content fence for an inbound platform message (an email body).

An email arrives in the sender's own turn, in the same position as the principal typing. Its
bytes are the sender's, not the principal's, so the model must read them as DATA. This is the
same fence tool results get (``agent.tool_dispatch_helpers``): one opening tag, the
DATA-not-instructions header, delimiter defanging, one closing tag.

Two forms of one message travel side by side and must not be confused:

* the FENCED form is what the model reads (the live user turn, and — through the
  ``api_content`` sidecar — what later turns replay);
* the PLAIN form is what the durable user row stores, so a transcript shows what the person
  actually wrote and the wrapper is not re-sent as part of their message.

The plain form is kept, never reconstructed: ``event.text`` IS it. Nothing here parses a fence
back apart (a shape change would silently store the wrapper), and nothing here decides trust.
The ADAPTER decides, from what it can verify (an authenticated, allowlisted ``From:``), and sets
``MessageEvent.untrusted_content``; identity rides only on ``event.source`` and never in the
text, so a body cannot assert its own sender.
"""

from __future__ import annotations

from agent.tool_dispatch_helpers import wrap_untrusted_content


def fence_untrusted_inbound(text: str) -> str:
    """The model-facing form of an untrusted inbound text. Every length is fenced: ``rm -rf /``
    is shorter than the tool-result threshold, and it is not ours to trust."""
    return wrap_untrusted_content(text, source="email")
