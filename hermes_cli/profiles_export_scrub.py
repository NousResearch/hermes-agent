"""What a profile export scrubs from its staged copy, and the saved-gateways stores profiles never carry.

Split out of :mod:`hermes_cli.profiles` (its facade over the clone/export paths).
"""
from __future__ import annotations

import codecs
import json
import os
import re
import shutil
import stat
from io import StringIO
from pathlib import Path

# The machine's saved-gateways list and its OAuth sign-ins (``hermes_cli.gateway_connections``), with
# their ``.lock`` dir and ``.corrupt-<ms>`` sidecars: machine-wide root state every profile reads at the
# root, holding plaintext session tokens. A copy in a clone is dead weight, and an export must not ship it.
GATEWAY_CONNECTION_STORES = ("gateway-connections.json", "gateway-connection-tokens.json")
GATEWAY_CONNECTION_STORE_RE = re.compile(r"gateway-connections?(?:-tokens)?\.json(?:\..+)?")


# Text/config suffixes secret-scrubbed on export whatever their size; any other file is scrubbed
# when it is small text (_is_small_text_file), so binary DBs, images etc. are left alone.
_EXPORT_REDACT_SUFFIXES = frozenset({
    ".md", ".txt", ".yaml", ".yml", ".json", ".jsonl", ".toml", ".ini", ".cfg", ".conf", ".py", ".sh",
    ".bash", ".zsh", ".js", ".ts", ".tsx", ".jsx", ".css", ".html", ".xml", ".csv",
})
# ``Path(".cursorrules").suffix`` is "" — name-match; ``*.env.example`` uses endswith; a hand-named
# config copy (``config.yaml.bak-my-note``) holds config.yaml's secrets under a suffix of its own.
_EXPORT_REDACT_NAMES = frozenset({".cursorrules"})
_UNLISTED_TEXT_MAX_BYTES = 1024 * 1024
_BUNDLED_MANIFEST_RE = re.compile(r"(?:[^:\n]+:(?:[0-9a-f]{32})?\n)*")  # tools.skills_sync's ``name:md5`` lines


def copy_unless_vanished(src, dst):
    """``copytree`` copy function for a live profile: a file deleted after its directory was listed is
    skipped, as one gone before it was listed is. SQLite drops ``cron/executions.db-wal`` whenever its last
    connection closes, which failed the whole export (#170264)."""
    try:
        return shutil.copy2(src, dst)
    except FileNotFoundError:
        if os.path.lexists(src):
            raise
        return dst


def _is_config_yaml(path: Path) -> bool:
    return path.name == "config.yaml" or path.name.lower().startswith("config.yaml.")


def _should_redact_export_file(path: Path) -> bool:
    name = path.name
    return (
        name in _EXPORT_REDACT_NAMES
        or name.lower().endswith(".env.example")
        or _is_config_yaml(path)
        or path.suffix.lower() in _EXPORT_REDACT_SUFFIXES
        or _is_small_text_file(path)
    )


def _is_small_text_file(path: Path) -> bool:
    """A file outside the suffix list still holds text when it is a hand-named dotenv copy
    (``.env.old``), a key file or an extensionless script. A NUL byte in the first block marks the
    databases, images and archives that stay untouched; the size bound keeps rotated logs (already
    redacted when written) from being re-read whole on every export. A link stays a link: scrubbing
    would replace it with a copy of its target, which may lie outside the profile."""
    try:
        if path.is_symlink() or path.stat().st_size > _UNLISTED_TEXT_MAX_BYTES:
            return False
        with path.open("rb") as handle:
            return b"\0" not in handle.read(8192)
    except OSError:
        return False


def _masked_envelopes(node):
    """*node* with the value of every ``{"encoding", "value"}`` secret envelope masked."""
    if isinstance(node, list):
        return [_masked_envelopes(item) for item in node]
    if not isinstance(node, dict):
        return node
    if set(node) == {"encoding", "value"} and isinstance(node["value"], str) and node["value"]:
        return {"encoding": node["encoding"], "value": "***"}
    return {key: _masked_envelopes(value) for key, value in node.items()}


def _mask_secret_envelopes(text: str) -> str:
    """Hermes stores secrets as ``{"encoding": "plain", "value": ...}`` envelopes, whose key names
    no secret: the text redactor cannot see them, so JSON documents are masked structurally."""
    try:
        doc = json.loads(text)
    except ValueError:
        return text
    masked = _masked_envelopes(doc)
    return text if masked == doc else json.dumps(masked, indent=2)


def _mask_config_credentials(text: str) -> str:
    """config.yaml keeps credentials under plain keys (``api_key``, ``password_hash``, ``secret``) that
    only the redactor's key-name pass sees, and that pass skips any text holding a URL, where
    ``token=`` may be a query param meant to pass through. A config nearly always holds one
    (``base_url``), so each credential field is judged as a ``key: value`` line of its own, which
    keeps the redactor's exemptions (``${VAR}``, env lookups, ``true``, placeholders). The
    round-trip keeps comments and layout, and a masked value stays valid YAML. An unparseable
    file is left to the text pass."""
    import hermes_yaml
    from agent.redact import is_secret_field_name, redact_sensitive_text

    def names_credential(key: object) -> bool:  # a credential field, or the stored hash of one
        return is_secret_field_name(key) or (
            isinstance(key, str) and is_secret_field_name(key.removesuffix("_hash")))

    def mask(node) -> bool:
        changed = False
        for key, value in list(node.items() if isinstance(node, dict) else enumerate(node)):
            if isinstance(value, (dict, list)):
                changed |= mask(value)
            elif names_credential(key) and isinstance(value, (str, int, float)) and not isinstance(value, bool):
                line = f"{key}: {value}"
                if redact_sensitive_text(line, force=True) != line:
                    node[key] = "***"  # whole value: a second pass over a head/tail mask would differ
                    changed = True
        return changed

    yaml = hermes_yaml.roundtrip_yaml()
    try:
        doc = yaml.load(text)
    except (ValueError, RecursionError, hermes_yaml.YAMLError):  # ValueError: a scalar it cannot build (2025-02-29)
        return text
    if not isinstance(doc, (dict, list)) or not mask(doc):
        return text
    out = StringIO()
    yaml.dump(doc, out)
    return out.getvalue()


def scrub_export_secrets(staged: Path) -> None:
    """Force-redact secret-shaped strings in a staged export tree (same pass as ``hermes
    sessions export --redact``). Runs on the staged copy only; symlinks to text files are
    materialized when content changes so redaction never follows a link back into the source."""
    from agent.redact import redact_sensitive_text
    for path in staged.rglob("*"):
        try:
            is_link = path.is_symlink()
            if not path.is_file():  # broken links, symlinked dirs, non-files
                continue
        except OSError:
            continue
        if not _should_redact_export_file(path):
            continue
        try:
            source = path.read_bytes()
            text = source.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        except (UnicodeDecodeError, OSError):
            continue
        # Skill sync compares these hashes to tell a local edit from an upstream update; the text pass
        # takes ``1password:<md5>`` for a password.
        if path == staged / "skills" / ".bundled_manifest" and _BUNDLED_MANIFEST_RE.fullmatch(text):
            continue
        masked = _mask_secret_envelopes(text)
        if _is_config_yaml(path):
            masked = _mask_config_credentials(masked)
        redacted = redact_sensitive_text(masked, force=True)
        if redacted == text:
            continue
        # Only the masked values may differ from the source: its BOM and CRLF line endings stay.
        data = redacted.encode("utf-8")
        if b"\r\n" in source:
            data = data.replace(b"\n", b"\r\n")
        if source.startswith(codecs.BOM_UTF8):
            data = codecs.BOM_UTF8 + data
        if is_link:
            path.unlink()
            path.write_bytes(data)
            continue
        mode = path.stat().st_mode  # copytree kept the source's mode: a read-only file stays one
        os.chmod(path, mode | stat.S_IWUSR)
        path.write_bytes(data)
        os.chmod(path, mode)
