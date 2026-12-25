"""Read-only gallery of the active profile's approved office templates.

Each template is a folder ``<profile home>/office-templates/<slug>/`` holding a
``manifest.json`` (the WORK-021 contract) next to the template file and an
optional preview PNG::

    {"version": 1, "title": "Weekly report", "format": "docx",
     "template": "weekly.docx", "fields": ["Week", "Owner"],
     "instructions": "Keep it to one page.", "preview": "weekly.png"}

Everything on disk is untrusted. A folder is listed only when its manifest
parses to exactly that shape; ``template`` and ``preview`` must be bare file
names that resolve to regular files inside the folder (no ``..``, separators,
symlinks or absolute paths). The API never writes, runs a helper, or starts a
job: the Desktop gallery only turns a choice into editable draft text.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException

router = APIRouter()

TEMPLATES_DIRNAME = "office-templates"
MANIFEST_MAX_BYTES = 64 * 1024
PREVIEW_MAX_BYTES = 2 * 1024 * 1024
MAX_TEMPLATES = 200
MAX_FIELDS = 32
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\u202a-\u202e\u2066-\u2069]")
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

# The office skill helper that fills each format, and how each output is named.
FORMATS: dict[str, dict[str, str]] = {
    "docx": {"helper": "docx_template.py", "output": "Word document (.docx)"},
    "xlsx": {"helper": "xlsx_edit.py", "output": "Excel workbook (.xlsx)"},
    "pptx": {"helper": "pptx_from_template.py", "output": "PowerPoint deck (.pptx)"},
}


def _home() -> Path:
    from hermes_constants import get_hermes_home
    return Path(get_hermes_home())


def _clean_text(value: Any, limit: int) -> Optional[str]:
    """A display string with control and bidi-override characters dropped, or None."""
    if not isinstance(value, str):
        return None
    cleaned = _CONTROL_RE.sub("", value).strip()
    return cleaned[:limit] if cleaned else None


def _contained_file(folder: Path, name: Any, suffix: str) -> Optional[Path]:
    """``folder/name`` when ``name`` is a bare basename with ``suffix`` naming a regular,
    non-symlink file inside ``folder``; None for anything else."""
    if not isinstance(name, str) or not name or name != Path(name).name or name in (".", ".."):
        return None
    if "\\" in name or "/" in name or "\x00" in name or not name.lower().endswith(suffix):
        return None
    candidate = folder / name
    try:
        if candidate.is_symlink() or not candidate.is_file():
            return None
        if candidate.resolve().parent != folder.resolve():
            return None
    except OSError:
        return None
    return candidate


def _read_manifest(folder: Path) -> Optional[dict[str, Any]]:
    path = folder / "manifest.json"
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MANIFEST_MAX_BYTES:
            return None
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _fields(raw: Any) -> Optional[list[str]]:
    if not isinstance(raw, list) or len(raw) > MAX_FIELDS:
        return None
    fields: list[str] = []
    for item in raw:
        name = _clean_text(item, 80)
        if name is None:
            return None
        if name not in fields:
            fields.append(name)
    return fields


def _helper_available(home: Path, helper: str) -> bool:
    """Whether the profile has the office skill helper this format needs."""
    skills = home / "skills"
    for pattern in (f"microsoft-office/scripts/{helper}", f"*/microsoft-office/scripts/{helper}"):
        try:
            if any(p.is_file() for p in skills.glob(pattern)):
                return True
        except OSError:
            continue
    return False


def describe_template(home: Path, folder: Path) -> Optional[dict[str, Any]]:
    """The gallery card for one template folder, or None when it is not a valid template."""
    slug = folder.name
    if not _SLUG_RE.match(slug) or folder.is_symlink() or not folder.is_dir():
        return None
    data = _read_manifest(folder)
    if data is None or data.get("version") != 1 or isinstance(data.get("version"), bool):
        return None
    fmt = data.get("format")
    title = _clean_text(data.get("title"), 120)
    fields = _fields(data.get("fields"))
    instructions = data.get("instructions")
    if fmt not in FORMATS or title is None or fields is None or not isinstance(instructions, str):
        return None
    template_name = data.get("template")
    if not isinstance(template_name, str):
        return None
    template_file = _contained_file(folder, template_name, f".{fmt}")
    preview_raw = data.get("preview")
    preview_ok = preview_raw is not None and _contained_file(folder, preview_raw, ".png") is not None
    helper = FORMATS[fmt]["helper"]
    helper_ok = _helper_available(home, helper)
    unavailable: list[str] = []
    if template_file is None:
        unavailable.append("template_missing")
    if not helper_ok:
        unavailable.append("helper_missing")
    return {
        "slug": slug,
        "title": title,
        "format": fmt,
        "output": FORMATS[fmt]["output"],
        "template": _clean_text(template_name, 200) or "",
        "fields": fields,
        "instructions": (_CONTROL_RE.sub("", instructions).strip())[:2000],
        "has_preview": preview_ok,
        "helper": helper,
        "available": not unavailable,
        "unavailable": unavailable,
    }


def list_templates(home: Path) -> list[dict[str, Any]]:
    root = home / TEMPLATES_DIRNAME
    try:
        if root.is_symlink() or not root.is_dir():
            return []
        folders = sorted(p for p in root.iterdir() if p.is_dir())[:MAX_TEMPLATES]
    except OSError:
        return []
    cards = (describe_template(home, folder) for folder in folders)
    return [card for card in cards if card is not None]


def read_preview(home: Path, slug: str) -> Optional[str]:
    """The template's preview as a ``data:image/png`` URL, or None."""
    if not _SLUG_RE.match(slug):
        return None
    folder = home / TEMPLATES_DIRNAME / slug
    card = describe_template(home, folder)
    if card is None or not card["has_preview"]:
        return None
    data = _read_manifest(folder) or {}
    path = _contained_file(folder, data.get("preview"), ".png")
    try:
        if path is None or path.stat().st_size > PREVIEW_MAX_BYTES:
            return None
        raw = path.read_bytes()
    except OSError:
        return None
    if not raw.startswith(_PNG_MAGIC):
        return None
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


@router.get("/templates")
async def get_templates() -> dict[str, Any]:
    return {"templates": list_templates(_home())}


@router.get("/templates/{slug}/preview")
async def get_preview(slug: str) -> dict[str, Any]:
    data_url = read_preview(_home(), slug)
    if data_url is None:
        raise HTTPException(status_code=404, detail="no preview")
    return {"data_url": data_url}
