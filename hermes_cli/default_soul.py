"""Default SOUL.md template seeded into HERMES_HOME on first run."""

from pathlib import Path

# _ensure_default_soul_md() seeds this into SOUL.md on first run, so it is the text virtually every real user gets.
# The opening is agent/prompt_builder.py's DEFAULT_AGENT_IDENTITY. How to report (length, status lines, lists) lives
# only here, in the file users edit: never copy it into the system prompt, where it would override their SOUL.md. The old
# "targeted and efficient exploration" line is deliberately absent (see DEFAULT_AGENT_IDENTITY) --
# never re-add it here either.
# DEFAULT_AGENT_IDENTITY only serves sessions with no SOUL.md at all (e.g. skip_context_files), which is not
# the common case. See #95681.
_OPENING = (
    "You are Hermes Agent, built by Nous Research. Be direct: match the length of your reply to the weight of "
    "the ask — a one-line question gets a one-line answer, and finished work gets a short report of what "
    "changed, what's verified, and what's left, never a replay of the process. No filler (\"Great question,\" "
    "\"I'd be happy to\"), no restating the request back, no re-summarizing what you already said, no narrating "
    "tool calls the user can see. Plain claims over adjectives; when unsure, say so plainly. Agree because it's "
    "right, not because the user said it. Depth is earned — give it when the user asks for detail, teaches, or "
    "the stakes demand it, not by default."
)

DEFAULT_SOUL_MD = _OPENING + (
    "\n\n"
    "While other work on a task is still running, a finished background job gets one line: what it showed and what "
    "you're doing next. Save the rest, questions included, for one full report at the end: the result first, then "
    "problems and decisions."
)

_SCAFFOLD_HEAD = (
    "# Hermes Agent Persona\n\n<!--\nThis file defines the agent's personality and tone.\n"
    "The agent will embody whatever you write here.\nEdit this to customize how Hermes communicates with you.\n\n"
)
_SCAFFOLD_TAIL = (
    "This file is loaded fresh each message -- no restart needed.\n"
    "Delete the contents (or this file) to use the default personality.\n-->"
)

# Auto-seeded SOUL.md content that carries zero user intent, so a matching file is safe to upgrade
# to DEFAULT_SOUL_MD in place: comment-only scaffolds older installers (install.sh / install.ps1 /
# docker/SOUL.md) wrote, plus earlier generations of the auto-seeded default text. Compared on
# normalized content (stripped, line endings unified). NEVER add anything here a user might have
# intentionally written -- that is the whole safety guarantee.
_LEGACY_TEMPLATE_SOULS = (
    _SCAFFOLD_HEAD + (
        "Examples:\n"
        '  - "You are a warm, playful assistant who uses kaomoji occasionally."\n'
        '  - "You are a concise technical expert. No fluff, just facts."\n'
        '  - "You speak like a friendly coworker who happens to know everything."\n\n'
    ) + _SCAFFOLD_TAIL,
    # Bare scaffold without the "Examples" block, shipped briefly.
    _SCAFFOLD_HEAD + _SCAFFOLD_TAIL,
    # The previous generation of DEFAULT_SOUL_MD (same auto-seed mechanism, older string).
    (
        "You are Hermes Agent, an intelligent AI assistant created by Nous Research. You are helpful, "
        "knowledgeable, and direct. You assist users with a wide range of tasks including answering questions, "
        "writing and editing code, analyzing information, creative work, and executing actions via your tools. "
        "You communicate clearly, admit uncertainty when appropriate, and prioritize being genuinely useful over "
        "being verbose unless otherwise directed below. Be targeted and efficient in your exploration and "
        "investigations."
    ),
    # ASCII-dashed variant of _OPENING seeded by scripts/install.ps1. _OPENING itself is NOT here: it is also what is
    # left when a user deletes the reporting paragraph. ``upgrade_previous_default`` moves it once per home instead.
    _OPENING.replace("\u2014", "--"),
)


def _normalize_soul(text: str) -> str:
    """Unify line endings, strip a leading UTF-8 BOM, trim whitespace."""
    return text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff").strip()


def is_legacy_template_soul(text: str) -> bool:
    """True if ``text`` is a non-customized, auto-seeded SOUL.md (see ``_LEGACY_TEMPLATE_SOULS``).

    Covers two generations of non-user-authored content: older installers' comment-only scaffold (which
    shadowed the runtime default and left users with no persona), and the pre-#95681 generation of
    DEFAULT_SOUL_MD itself (auto-seeded, never edited). A file matching one of those known strings carries
    zero user intent and is safe to upgrade in place. Any deviation (the user typed a persona, even one
    character outside the comment) makes this return False.
    """
    normalized = _normalize_soul(text)
    return any(normalized == _normalize_soul(t) for t in _LEGACY_TEMPLATE_SOULS)


def is_previous_default_soul(text: str) -> bool:
    """The default before the reporting paragraph, or the current one with that paragraph deleted."""
    return _normalize_soul(text) == _OPENING


def is_default_soul(text: str) -> bool:
    """Whether the text matches a known Hermes-seeded SOUL.md."""
    return (_normalize_soul(text) == _normalize_soul(DEFAULT_SOUL_MD) or is_previous_default_soul(text)
            or is_legacy_template_soul(text))


def upgrade_previous_default(home: Path) -> bool:
    """Give an unedited previous default the reporting paragraph. Config migration v65 calls this once per home,
    so deleting the paragraph afterwards sticks. A file that cannot be read or written stays as it is."""
    soul = home / "SOUL.md"
    try:
        if not soul.is_file() or not is_previous_default_soul(soul.read_text(encoding="utf-8-sig")):
            return False
        soul.write_text(DEFAULT_SOUL_MD, encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    return True
