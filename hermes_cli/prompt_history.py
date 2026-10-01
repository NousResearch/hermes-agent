"""Credential-safe on-disk prompt history for the interactive CLI.

The prompt_toolkit input area persists every submitted prompt to ``$HERMES_HOME/.hermes_history``
so Up/Down and auto-suggest can recall it later. That file outlives the session, is world-readable
by default, and prompt_toolkit redacts nothing — so a prompt like ``set OPENAI key sk-…`` or
``curl https://user:pass@host`` would sit in cleartext on disk until the file was trimmed by hand.

Two rules close that:

* a prompt that Hermes's own secret redaction would mask (vendor-prefixed tokens, bearer headers,
  private keys, credentials in a URL, …) is kept out of both the on-disk file AND in-process recall —
  the user still gets their answer, they just cannot arrow-key back to the secret;
* the history file is created ``0600`` and an existing group/world-readable one is tightened the
  first time this process writes to it (POSIX only; Windows ACLs already scope ``%USERPROFILE%``).

The classifier and the file-mode helper are the ones Desktop's owner uses on this same file
(``gateway/session_prompt_history.py``), so every Python writer agrees on what is left out. No redaction
preference decides: ``security.redact_secrets: false`` does not reopen the on-disk leak.
"""

from __future__ import annotations

from pathlib import Path

from prompt_toolkit.history import FileHistory

from gateway.session_prompt_history import _carries_credential, _ensure_owner_only


class CredentialSafeFileHistory(FileHistory):
    """``FileHistory`` that refuses credential-bearing prompts and keeps its file owner-only."""

    def append_string(self, string: str) -> None:
        if _carries_credential(string):
            return
        super().append_string(string)

    def store_string(self, string: str) -> None:
        _ensure_owner_only(Path(str(self.filename)))
        super().store_string(string)
