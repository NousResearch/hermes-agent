"""Compare a model's chat template with the official one, from a file or the publisher's own repository."""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

from hermes_cli.local_runtime.hf_browse import fetch_text, list_repo_tree
from hermes_cli.model_file_scan.findings import FileScan, Severity, printable
from hermes_cli.model_file_scan.folder import json_templates
from hermes_cli.model_file_scan.gguf import scan_gguf

_REPO = re.compile(r"[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}")
_MAX_TEMPLATE = 16 << 20
_MAX_DIFF_LINES = 40
_DEFAULT_KEYS = ("tokenizer.chat_template", "chat_template", "default")


class OfficialTemplateError(ValueError):
    """The official template could not be read."""


def _default_template(templates: dict[str, str]) -> str | None:
    return next((templates[key] for key in _DEFAULT_KEYS if key in templates), None)


def _from_file(path: Path) -> str | None:
    if path.suffix.lower() == ".gguf":
        return _default_template(scan_gguf(path).templates)
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    return _default_template(json_templates(json.loads(text))) if path.suffix.lower() == ".json" else text


def _from_repo(repo: str) -> str | None:
    """Repositories keep the template in different places, so look the file up by name."""
    paths = sorted((str(f.get("path", "")) for f in list_repo_tree(repo)), key=lambda p: (p.count("/"), p))
    for name in ("chat_template.jinja", "chat_template.json", "tokenizer_config.json"):
        for path in (p for p in paths if p.rsplit("/", 1)[-1] == name):
            text = fetch_text(repo, path, _MAX_TEMPLATE)
            template = _default_template(json_templates(json.loads(text))) if name.endswith(".json") else text
            if template:
                return template
    return None


def official_template(source: str) -> str:
    """The template at ``source``: a .jinja, .json or .gguf file, or a Hugging Face ``org/name``."""
    path = Path(source).expanduser()
    try:
        if path.is_file():
            template = _from_file(path)
        elif _REPO.fullmatch(source):
            template = _from_repo(source)
        else:
            raise OfficialTemplateError(f"{source} is neither a file nor a Hugging Face org/name")
    except (OSError, ValueError) as exc:
        if isinstance(exc, OfficialTemplateError):
            raise
        raise OfficialTemplateError(f"cannot read the official template from {source}: {exc}") from exc
    if not template:
        raise OfficialTemplateError(f"{source} has no chat template")
    return template


def _lines(template: str) -> list[str]:
    """Line endings and trailing spaces differ between tools and change nothing a model sees that matters."""
    return [line.rstrip() for line in template.strip().splitlines()]


def compare_template(scan: FileScan, official: str, source: str) -> None:
    """Record on ``scan`` whether its default chat template is the official one."""
    template = _default_template(scan.templates)
    if template is None:
        return
    ours, theirs = _lines(template), _lines(official)
    if ours == theirs:
        scan.reference = f"the chat template matches {source}"
        return
    changes = [line for line in difflib.unified_diff(theirs, ours, "official", "this file", lineterm="", n=0)]
    scan.reference = f"the chat template differs from {source}"
    scan.template_diff = [printable(line) for line in changes[:_MAX_DIFF_LINES]]
    if len(changes) > _MAX_DIFF_LINES:
        scan.template_diff.append(f"({len(changes) - _MAX_DIFF_LINES} more lines)")
    scan.add(Severity.WARNING, "template-changed",
             f"{scan.reference}; quantizers do edit templates, so read the change before trusting it")
