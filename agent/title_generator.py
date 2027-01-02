"""Auto-generate short session titles from the user's opening message.

Two stages, both off the critical path: an **instant** deterministic title (written before the model
is called, cannot fail), then an **upgrade** from one small-model call (cheap tier, thinking off,
JSON-constrained). Storage enforces provenance ``derived < llm < user``: stage 2 only replaces stage 1
and neither replaces a name the user typed.

An opener that only points at something ("investigate this <link>") has no topic to name yet: its model
title stays replaceable, and ``TitleFollowup`` renames the chat from what the agent then says."""

import itertools
import json
import logging
import os
import re
import threading
import time
import unicodedata
import weakref
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Callable, Optional

from agent.auxiliary_client import call_llm
from agent.compaction.context_compressor import LEGACY_SUMMARY_PREFIX
from agent.delegation_context import is_dispatcher_owned_worker_context
from hermes_constants import get_hermes_home
from session_rules.reference_labels import label_without_leading_references
from session_rules.turns import flatten_message_text

logger = logging.getLogger(__name__)

# In-flight stage-2 upgrade threads. They bill their aux usage to the session from a daemon thread,
# so a process that reads the ledger right before exit (``-z --usage-file``) must be able to join
# them (bounded) instead of racing the write (#112848).
_UPGRADE_THREADS: weakref.WeakSet[threading.Thread] = weakref.WeakSet()
# (profile home, session id) -> the newest title worker of that chat. The next turn's worker waits for it, so
# an answer names the chat before a quick second message can, whichever agent instance runs either turn.
_CHAT_WORKERS: weakref.WeakValueDictionary[tuple[str, str], threading.Thread] = weakref.WeakValueDictionary()


def wait_for_title_upgrades(timeout: float = 10.0) -> None:
    """Bounded join of the auto-title threads still running; never raises."""
    deadline = time.monotonic() + timeout
    for thread in list(_UPGRADE_THREADS):
        thread.join(max(0.0, deadline - time.monotonic()))

# (task_name, exception) -> None; surfaces auxiliary failures so silent drops don't pile up as NULL titles.
FailureCallback = Callable[[str, BaseException], None]
# (title, source) -> None; source is the persisted provenance (``derived`` / ``llm``). Consumers paying a
# rate-limited remote rename per title (Discord thread, Telegram topic) should act on ``llm`` only.
TitleCallback = Callable[[str, str], None]
# () -> bool, called right before the LLM request; False skips (e.g. the user switched models and
# the request would reload one the runtime already evicted).
# Validation callback: () -> bool. See #19027.
RuntimeValidator = Callable[[], bool]

# Text budget handed to the model (Claude Code / OpenClaw converged on 1000).
MAX_TITLE_INPUT_CHARS = 1000
_FOLLOWUP_OPENER_CHARS = 400
_FOLLOWUP_LABEL = "\n\nWhat the assistant found so far:\n"
_MAX_PROGRESS_TITLES = 3
_PASTE_PREVIEW_LABEL = "\n\nPasted content:\n"
# Footers the @-reference expander appends below the typed text (agent/context_references.py).
_CONTEXT_FOOTER_RE = re.compile(r"\n+--- (?:Context Warnings|Attached Context) ---\n.*", re.DOTALL)
# The folder in a generated attachment note (``[Image attached at: /home/me/shot.png]``): the title model needs
# to know that a file came along and its name, not where it is stored.
_ATTACHMENT_FOLDER_RE = re.compile(
    r"(?m)^(\[(?:[^\]\n]*\b(?:image_url|saved at): |(?:Image|Audio|Video) attached at: |Video frames from "
    r"|(?:The user|User) (?:sent|attached) [^\]\n:]*: |Shared attachment\] file: ))(?:(?!\. )[^\n|])*[/\\]")
# Cap on the instant derived title; a raw fragment reads worse the longer it runs.
MAX_DERIVED_TITLE_CHARS = 48
# Answer-shaped guard: a tiny model sometimes answers instead of titling; longer is rejected, not truncated.
# Upper bound on accepted title word count. Titling is a 3-7 word task; a small tiny-model sometimes ignores
# the task and answers the user's message instead — that answer must never become the session title (see the
# answer-shaped output guard in generate_title; port of can1357/oh-my-pi#7306). 12 leaves headroom for
# legitimate wordy titles while excluding full-sentence answers.
_MAX_TITLE_WORDS = 12
# Answer-shaped guard, CJK half: Han, kana and Hangul have no inter-word spaces, so the word count above
# cannot see a full reply in those scripts (a 76-character Chinese answer counts as three "words"). Length
# alone does not separate them: a plain Japanese title such as "クラウドストレージの同期エラーを解決する方法"
# runs 22 characters. A reply is a sentence, so over 20 characters it is rejected when it carries sentence
# punctuation, and past 40 (twice a sidebar title, where the 80-char cut would truncate it anyway) always.
_MAX_TITLE_CJK_CHARS = 20
_MAX_UNPUNCTUATED_TITLE_CJK_CHARS = 40
# CJK script ranges counted by _cjk_char_count (after NFC): Han (Unified Ideographs, Extension A and the
# supplementary-plane extensions), kana, Hangul syllables, and the CJK punctuation/fullwidth/halfwidth
# blocks a reply in those scripts is written with, so "可以，直接在这说。…" counts its punctuation too.
_CJK_RANGES = (
    ("\u3000", "\u303f"),
    ("\u3040", "\u30ff"),
    ("\u3400", "\u4dbf"),
    ("\u4e00", "\u9fff"),
    ("\uac00", "\ud7af"),
    # Twelve unified ideographs in the compatibility block survive NFC unchanged.
    ("\ufa0e", "\ufa29"),
    ("\uff01", "\uff9f"),
    ("\U00020000", "\U00033479"),  # Through Extension J (Unicode 17.0).
)
# Sentence punctuation after NFKC (fullwidth ！？，． fold to ASCII): the ideographic full stop, and ASCII
# ! ? , or a full stop that ends a sentence (followed by space or the end, so "Node.js" is not one).
# Not "、" or ":": list commas and "Topic: detail" prefixes are title shapes.
_SENTENCE_PUNCTUATION = re.compile(r"[\u3002!?,]|\.(?:\s|$)")
# Chat-template control tokens (``<|channel|>``, ``<|im_end|>``): a title model that leaks one has not titled.
_CONTROL_TOKEN_RE = re.compile(r"<\|[^|<>\s]{1,40}\|>")
# Output budget for the title call: room for a fenced/prefixed JSON reply and for a reasoning model that
# thinks despite the thinking-disabled request, without letting a runaway reply burn minutes.
TITLE_MAX_TOKENS = 512

# The example titles shown to the model in the prompt, and the echo-guard
# set: when the opening message carries little topical signal, a small model
# sometimes takes the cheapest schema-valid answer and parrots one of these
# back verbatim — most visibly "Fix login button on mobile" naming sessions
# that have nothing to do with a login button. The prompt's example lines are
# rendered from these constants so the guard set and the prompt cannot drift
# apart. Port of QwenLM/qwen-code#9709.
_PROMPT_GOOD_EXAMPLES = (
    "Fix login button on mobile",
    "Postgres connection pool exhaustion",
    "Friendly greeting",
)
_PROMPT_VAGUE_EXAMPLE = "Code changes"

# "Friendly greeting" is deliberately NOT in the reject set: the prompt
# instructs the model to produce it for bare greetings, so it is a legitimate
# output, not an echo failure. The too-vague example is rejected too — a model
# repeating the counter-example says nothing about the session, and the
# derived title the guard falls back to is strictly more informative.
_EXAMPLE_ECHO_REJECT = frozenset(
    t.lower() for t in _PROMPT_GOOD_EXAMPLES if t != "Friendly greeting"
) | {_PROMPT_VAGUE_EXAMPLE.lower()}

# "Friendly greeting" is what the prompt asks for when the opener has no topic yet, so
# it is the one model title that must NOT settle the session: it is persisted at
# ``derived`` authority (a placeholder, like the instant title) and the next substantive
# turn upgrades it. Kept as a prompt example on purpose — a predictable placeholder is
# detectable, an improvised one ("Casual check-in chat") would lock the title as ``llm``.
_PROVISIONAL_GREETING_TITLE = "friendly greeting"


_TITLE_PROMPT_TEMPLATE = (
    "You name chat sessions. Given the user's opening message, write a title "
    "that lets them find this conversation again in a list.\n\n"
    "Rules:\n"
    "- 3 to 7 words, sentence case (capitalize only the first word and proper nouns).\n"
    "- Name what the user wants DONE, not that they asked a question.\n"
    "- Start with the subject. Skip lead-ins such as Investigate, Review, or Check status of.\n"
    "- Keep technical terms, filenames, numbers, and error codes exact, but never use a long ID from a link.\n"
    "- Drop filler words: the, this, my, a, an.\n"
    "- No trailing punctuation, no quotes, no tool names, no 'Title:' prefix.\n"
    "- Never answer the message. Name it.\n"
    "- Always produce something, even for a bare greeting.\n"
    "- Set needs_context to true when the message only points at something you cannot see (a link, an ID, an "
    "attachment, 'this') and does not say what it is about. A login or error page is not the topic. "
    "Otherwise, and for a greeting, set it to false.\n"
    "__LANGUAGE_RULE__\n"
    + "".join(f'Good: {{"title": "{t}", "needs_context": false}}\n' for t in _PROMPT_GOOD_EXAMPLES)
    + f'Too vague: {{"title": "{_PROMPT_VAGUE_EXAMPLE}"}}\n'
    'Too long: {"title": "Investigate and fix the issue where the login button '
    'does not respond on mobile devices"}\n\n'
    'Reply with JSON only: {"title": "...", "needs_context": false}'
)

_LANGUAGE_RULE_MATCH_USER = "- Write the title in the same language as the user's message."
_LANGUAGE_RULE_PINNED = "- Write the title in {language}."

# Constrains the response to the title and its flag ("model answered instead of titling" failure class).
_TITLE_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "session_title", "strict": True, "schema": {
        "type": "object", "properties": {"title": {"type": "string"}, "needs_context": {"type": "boolean"}},
        "required": ["title", "needs_context"], "additionalProperties": False}},
}

# Control-tag wrappers around machine-authored content inside a nominal "user" message (Codex CLI's
# RECOGNIZED_CONTROL_WRAPPERS): stripped, titling continues on what remains.
_CONTROL_WRAPPERS = tuple(
    (f"<{tag}>", f"</{tag}>")
    for tag in ("command-message", "command-name", "command-args", "local-command-caveat", "local-command-stderr",
                "local-command-stdout", "task-notification", "system-reminder", "ide_opened_file", "ide_selection")
)

# Hermes' own machine-authored openers: a compaction handoff or resumed session must not be titled after them.
_MACHINE_PREFIXES = (
    "[CONTEXT COMPACTION", LEGACY_SUMMARY_PREFIX, "[Runtime note:", "[System note:", "[SYSTEM]",
    # tui_gateway.server._MODEL_SWITCH_MARKER_PREFIX (keep in sync); persisted as role="user" because
    # strict providers reject a non-first system message.
    # Model-switch marker from tui_gateway.server._append_model_switch_marker. It is persisted with
    # role="user" (strict OpenAI-compatible providers reject a system message that is not first — #48338),
    # so without this entry it looks like a real opening turn: switching models before the first real
    # message titled the session "[System: The active model for this chat has…" instead of the user's actual
    # question.
    "[System: The active model for this chat has changed to ",
)


def _title_config() -> dict:
    """``auxiliary.title_generation`` (lazy read-only import: no hermes_cli cycle, no migration writes)."""
    from hermes_cli.config import load_config_readonly
    return ((load_config_readonly() or {}).get("auxiliary") or {}).get("title_generation") or {}


def _title_language() -> str:
    """Configured title language, or "" to match the user."""
    try:
        return str(_title_config().get("language", "")).strip()
    except Exception:
        return ""


def _auto_title_enabled() -> bool:
    try:
        from utils import is_truthy_value
        return is_truthy_value(_title_config().get("enabled"), default=True)
    except Exception:
        logger.debug("Failed to read title_generation.enabled", exc_info=True)
        return True


def _model_title_upgrade_enabled() -> bool:
    """Distinct from ``enabled``: keep the instant derived title, skip the background model call (#85194)."""
    try:
        from utils import is_truthy_value
        return is_truthy_value(_title_config().get("model_upgrade_enabled"), default=True)
    except Exception:
        logger.debug("Failed to read title_generation.model_upgrade_enabled", exc_info=True)
        return True


def _canonical_endpoint_url(url: str, *, provider: str = "") -> str:
    """Normalize OpenAI-compat base URLs for same-slot comparison.

    Local-server clients append ``/v1`` when the configured path is empty, and default
    HTTP/HTTPS ports (``:80`` / ``:443``) are the same socket as an omitted port. Compare
    host/port/path after those rewrites so pre-resolution spellings still match.
    """
    from urllib.parse import urlparse

    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        from agent.auxiliary_client import _to_openai_base_url

        raw = _to_openai_base_url(raw)
    except Exception:
        raw = raw.rstrip("/")
    parsed = urlparse(raw)
    path = (parsed.path or "").rstrip("/")
    prov = str(provider or "").strip().lower()
    local_aliases = {
        "ollama", "vllm", "llamacpp", "llama.cpp", "llama-cpp", "lmstudio", "custom", "local",
    }
    is_localish = (
        prov in local_aliases
        or prov.startswith("custom:")
        or not prov
        or prov == "auto"
    )
    if is_localish and not path.strip("/"):
        path = "/v1"
    scheme = (parsed.scheme or "http").lower()
    hostname = (parsed.hostname or "").lower()
    if hostname:
        port = parsed.port
        default_port = 443 if scheme == "https" else 80 if scheme == "http" else None
        if port is not None and default_port is not None and port == default_port:
            port = None
        if ":" in hostname and not hostname.startswith("["):
            host_part = f"[{hostname}]"
        else:
            host_part = hostname
        netloc = host_part if port is None else f"{host_part}:{port}"
    else:
        netloc = (parsed.netloc or "").lower()
        if scheme == "http" and netloc.endswith(":80"):
            netloc = netloc[:-3]
        elif scheme == "https" and netloc.endswith(":443"):
            netloc = netloc[:-4]
    return f"{scheme}://{netloc}{path}".rstrip("/").lower()


def _endpoints_share_slot(main_url: str, pin_url: str, *, main_provider: str = "", pin_provider: str = "") -> bool:
    """True when main and title base URLs resolve to the same OpenAI-compat endpoint.

    ``strip_v1`` is deliberately provider-agnostic: bare root vs ``/v1`` is the same wire
    endpoint for any provider name.
    """
    a = _canonical_endpoint_url(main_url, provider=main_provider)
    b = _canonical_endpoint_url(pin_url, provider=pin_provider)
    if a and b and a == b:
        return True
    if not a or not b:
        return False

    def strip_v1(u: str) -> str:
        return u[:-3] if u.endswith("/v1") else u

    return strip_v1(a) == strip_v1(b) and bool(strip_v1(a))


def _resolved_title_pin(cfg: dict) -> tuple[str, str]:
    """Effective title provider/base_url, including env-inherited openai routes."""
    pinned_provider = str(cfg.get("provider") or "").strip().lower()
    pinned_base_url = str(cfg.get("base_url") or "").strip().rstrip("/")
    try:
        from agent.auxiliary_client import _resolve_task_provider_model

        resolved_provider, _model, resolved_base, _key, _mode = _resolve_task_provider_model(
            task="title_generation",
            provider=pinned_provider or None,
            model=str(cfg.get("model") or "").strip() or None,
            base_url=pinned_base_url or None,
            api_key=str(cfg.get("api_key") or "").strip() or None,
        )
        if resolved_provider:
            pinned_provider = str(resolved_provider).strip().lower() or pinned_provider
        if resolved_base:
            pinned_base_url = str(resolved_base).strip().rstrip("/")
    except Exception:
        try:
            from hermes_cli.runtime_provider_custom import expand_direct_api_alias

            if pinned_provider:
                alt_provider, alt_base = expand_direct_api_alias(
                    pinned_provider, pinned_base_url or None
                )
                if alt_provider:
                    pinned_provider = str(alt_provider).strip().lower() or pinned_provider
                if alt_base:
                    pinned_base_url = str(alt_base).strip().rstrip("/")
        except Exception:
            pass
    return pinned_provider, pinned_base_url


def title_upgrade_must_wait_for_turn(main_runtime: Optional[dict]) -> bool:
    """True when the model title call would hit the SAME self-hosted endpoint as the turn's own request.

    A self-hosted main route (``_is_self_hosted_provider``: custom, lmstudio, local and their aliases)
    whose ``auxiliary.title_generation`` is not pinned elsewhere (a pin naming the same custom route —
    ``custom:<name>``, bare ``<name>`` or its display name — is not "elsewhere", #120558)
    shares one local server between the streaming main request and the
    concurrent ``response_format: json_schema`` title request. Single-slot servers then serve the
    title grammar/completion into the main turn: the user's reply arrives as ``{"title": ...}``, is
    persisted as a genuine assistant row and replayed, and the model adopts the format (#117296).
    Running the title call after the turn settles keeps the two requests off the wire at once.
    Hosted providers multiplex requests independently and keep the turn-start timing.

    ``provider`` on the main runtime wins: a hosted main label does not defer solely because
    ``requested_provider`` still carries a custom* identity.
    """
    provider = str((main_runtime or {}).get("provider") or "").strip().lower()
    if not _is_self_hosted_provider(provider):
        return False
    try:
        cfg = _title_config()
    except Exception:
        return True
    raw_pin = str(cfg.get("provider") or "").strip().lower()
    pinned_provider, pinned_base_url = _resolved_title_pin(cfg if isinstance(cfg, dict) else {})
    if not pinned_provider:
        pinned_provider = raw_pin
    main_base_url = str((main_runtime or {}).get("base_url") or "").strip().rstrip("/")
    try:
        if pinned_provider not in ("", "auto") and not _title_pin_may_share_endpoint(
                pinned_provider, provider, main_base_url):
            # Hosted pin name, but resolved base_url may still collide with the main local slot
            # (e.g. provider openai + OPENAI_BASE_URL → same llama.cpp endpoint).
            if not (pinned_base_url and _endpoints_share_slot(
                main_base_url,
                pinned_base_url,
                main_provider=provider,
                pin_provider=pinned_provider or raw_pin,
            )):
                return False
    except Exception:
        return True
    if not pinned_base_url:
        return True
    return _endpoints_share_slot(
        main_base_url,
        pinned_base_url,
        main_provider=provider,
        pin_provider=pinned_provider or raw_pin,
    )


def _is_self_hosted_provider(provider: str) -> bool:
    """``custom``, a named ``custom:<name>`` route, LM Studio or ``local`` (vllm/llama.cpp): one local server per route.

    Normalised here so the main route and the title pin resolve aliases (``ollama``, ``lm-studio``…) the same way.
    """
    from hermes_cli.providers import normalize_provider
    provider = normalize_provider(provider)
    return provider in ("custom", "lmstudio", "local") or provider.startswith("custom:")


def _title_pin_may_share_endpoint(pinned_provider: str, main_provider: str, main_base_url: str) -> bool:
    """A title pin that can land on the turn's own self-hosted server (only its ``base_url`` can prove otherwise).

    Hosted pins (``openrouter``…) multiplex and never share the slot. A pin to ``custom``/``lmstudio``/``local``/any
    ``custom:<name>`` is assumed to share until the caller compares ``base_url``, and a bare ``<name>`` /
    display-name pin is the same endpoint when it aliases the main ``custom:<name>`` route
    (``hermes_cli.providers.custom_provider_aliases`` — the resolver's own identity set) or resolves to a
    configured custom entry serving ``main_base_url`` (a keyed ``providers:`` entry's display name does not
    alias its ``custom:<key>`` id).
    """
    from hermes_cli.config import get_compatible_custom_providers, load_config_readonly
    from hermes_cli.providers import custom_provider_aliases, resolve_custom_provider
    if _is_self_hosted_provider(pinned_provider):
        return True
    if custom_provider_aliases(pinned_provider) & custom_provider_aliases(main_provider):
        return True
    pdef = resolve_custom_provider(pinned_provider, get_compatible_custom_providers(load_config_readonly()))
    return bool(pdef and main_base_url and pdef.base_url.strip().rstrip("/") == main_base_url)


def start_title_upgrade(upgrade: Optional[threading.Thread]) -> None:
    """Start a (deferred) title upgrade thread; joinable via ``wait_for_title_upgrades`` only once started."""
    if upgrade is None or upgrade.ident is not None:
        return
    _UPGRADE_THREADS.add(upgrade)
    upgrade.start()


def strip_control_wrappers(text: str) -> str:
    """Remove leading control wrappers (nested too) so a slash-command turn reduces to the prose the user typed."""
    current = (text or "").strip()
    for _ in range(len(_CONTROL_WRAPPERS) * 2):  # bounded: each pass must remove a wrapper or we stop
        stripped = _strip_one_wrapper(current)
        if stripped == current:
            break
        current = stripped
    return current


def _strip_one_wrapper(text: str) -> str:
    lowered = text.lower()
    for open_tag, close_tag in _CONTROL_WRAPPERS:
        if not lowered.startswith(open_tag):
            continue
        end = lowered.find(close_tag)
        if end == -1:  # unterminated wrapper: drop the opening tag and keep the body
            return text[len(open_tag):].strip()
        # Prefer trailing prose; otherwise the wrapper body is all we have.
        return (text[end + len(close_tag):].strip() or text[len(open_tag):end].strip()).strip()
    return text


# Matches an ``@file:``/``@folder:`` context reference the way the canonical
# ``agent.context_references`` reference pattern does: an unquoted ``\S+``
# value, or a backtick/double/single-quoted value (a space-bearing path is
# written backtick-quoted). Kept local so the titler doesn't import the
# context-reference machinery (circularity / startup cost) just to detect the
# attachment-only shape (#92068).
_QUOTED = r"(?:`[^`\n]+`|\"[^\"\n]+\"|'[^'\n]+')"
# Mirrors the canonical agent.context_references value shape: a quoted
# (space-bearing) path may carry a ``:start[-end]`` line-range suffix, and a
# bare path swallows its own range via ``\S+``.
_CONTEXT_REFERENCE_TOKEN_RE = re.compile(
    rf"(?<![\w/])@(?:file|folder):(?:{_QUOTED}(?::\d+(?:-\d+)?)?|\S+)"
)


def _attachment_only_opener(message: str) -> bool:
    """True when nothing but context references (and their expansion footer)
    remain — a manual-attach opener with no typed request and no paste
    preview has no topic of its own to title (#92068)."""
    residual = _CONTEXT_REFERENCE_TOKEN_RE.sub("", _CONTEXT_FOOTER_RE.sub("", message))
    return not residual.strip()


def _summarize_user_message(user_message: str) -> str:
    """Text worth titling: describe a ``/skill`` invocation (it embeds the whole skill body), then strip wrappers
    and the folders of attached files."""
    if not user_message:
        return ""
    described = None
    try:
        from session_rules.turns import describe_skill_invocation
        described = describe_skill_invocation(user_message)
    except Exception:
        logger.debug("Skill-scaffolding summary failed; titling raw", exc_info=True)
    return _ATTACHMENT_FOLDER_RE.sub(r"\1", strip_control_wrappers(user_message if described is None else described))


def build_title_input(user_message: str, title_preview: str | None = None) -> str:
    """Combine the opening text with a bounded Desktop-generated paste preview.

    ``title_preview`` is deliberately an explicit, auxiliary-only value: ordinary
    attachments never populate it, and it is never returned to the main turn.
    Keep enough of a separately typed request to preserve a useful instruction,
    then spend the remaining title budget on the beginning of the pasted topic.
    """
    message = _summarize_user_message(user_message)
    preview = title_preview.strip() if isinstance(title_preview, str) else ""
    if not preview:
        return message[:MAX_TITLE_INPUT_CHARS]
    # The titler sees the message AFTER @-reference expansion, so the generated ref drags a
    # warnings/attached-context footer along; the preview already carries the topic, so drop it.
    message = _CONTEXT_FOOTER_RE.sub("", message).strip()
    # A paste-only opener is just the generated `@file:` ref: the preview IS the topic, so it
    # leads (derive_title takes the first line, and a file path is not a title).
    if _attachment_only_opener(message):
        return preview[:MAX_TITLE_INPUT_CHARS]
    message_budget = min(len(message), MAX_TITLE_INPUT_CHARS // 2)
    preview_budget = MAX_TITLE_INPUT_CHARS - message_budget - len(_PASTE_PREVIEW_LABEL)
    if preview_budget <= 0:
        return message[:MAX_TITLE_INPUT_CHARS]
    return message[:message_budget] + _PASTE_PREVIEW_LABEL + preview[:preview_budget]


def is_titleable_user_message(user_message: str, title_preview: str | None = None) -> bool:
    """False for machine-authored openers and turns that reduce to nothing once scaffolding is stripped."""
    return (isinstance(user_message, str) and bool(user_message.strip()) and not user_message.lstrip().startswith(_MACHINE_PREFIXES)
            and bool(_summarize_user_message(user_message).strip())
            # An attachment-only opener (manual attach, no paste preview) is a
            # file drop, not a request: deriving its "title" from the message
            # names the session after the truncated file path (#92068).
            and (not _attachment_only_opener(user_message)
                 or (isinstance(title_preview, str) and is_titleable_user_message(title_preview))))


# A line that is only a code-fence delimiter (```json) or only images: it says nothing about the topic.
# Same rule as ``apps/desktop/src/lib/draft-title.ts``.
_IMAGE = r"!\[[^\]]*\]\(\S*\)"
_MARKUP_LINE_RE = re.compile(rf"(?:`{{3,}}|~{{3,}})\s*[^\s`]*|{_IMAGE}(?:\s+{_IMAGE})*")


def _opening_line(text: str) -> str:
    """First line that is more than markup, so a pasted code block or picture does not name the chat after
    its delimiter (every such chat then collided on ```` ```json ````, up to "#10"). Only markup: the first line."""
    lines = (line.strip() for line in text.splitlines())
    return next((line for line in lines if line and not _MARKUP_LINE_RE.fullmatch(line)), "") or _first_line(text)


def derive_title(user_message: str, title_preview: str | None = None) -> Optional[str]:
    """Instant title: first meaningful line trimmed to a word boundary. No model, never fails."""
    # Attachment-only opener, no paste preview: a file drop has no topic —
    # refuse rather than name the session after the truncated path (#92068).
    if _attachment_only_opener(user_message) and not is_titleable_user_message(user_message, title_preview):
        return None
    opening = label_without_leading_references(build_title_input(user_message, title_preview))
    line = " ".join(_opening_line(opening).split())
    if len(line) > MAX_DERIVED_TITLE_CHARS:
        cut = line[:MAX_DERIVED_TITLE_CHARS]
        space = cut.rfind(" ")
        line = (cut[:space] if space > MAX_DERIVED_TITLE_CHARS // 2 else cut).rstrip(" ,.;:—-") + "…"
    return line or None


def _strip_title_prefix(text: str) -> str:
    return text[6:].strip() if text.lower().startswith("title:") else text


def _first_line(text: str) -> str:
    return next((ln.strip() for ln in text.splitlines() if ln.strip()), "")


def _extract_json_title(raw: str) -> tuple[Optional[str], bool]:
    """Read both fields from one object, even when a provider wraps it in prose: the last one, since a model
    that thinks in its reply drafts before it answers."""
    decoder, found, start = json.JSONDecoder(), None, raw.find("{")
    while start != -1:
        end = start + 1
        with suppress(ValueError):
            parsed, end = decoder.raw_decode(raw, start)
            if isinstance(parsed.get("title"), str):
                found = parsed["title"].strip(), parsed.get("needs_context") is True
        start = raw.find("{", end)
    if found is not None:
        return found
    # A loose title can still name the chat, but prose cannot opt it into follow-up requests.
    match = re.search(r'"title\"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    if match:
        with suppress(ValueError):
            return json.loads(f'"{match.group(1)}"').strip(), False
        return match.group(1).strip(), False
    return None, False


def _is_truncated_structured_output(raw: str) -> bool:
    """Structured output the token cap cut before its closing quote/brace/fence (``{"title``, a bare fence opener).

    Checked only after the JSON paths failed, and on structure alone (a JSON-shaped opener, a fence
    opener that is never closed) so quoted, *emphasized* or ``[WIP]``-prefixed prose titles are
    untouched (#83903)."""
    return raw.startswith(('{"', '["', "[{")) or (raw.startswith("```") and raw.count("```") % 2 == 1)


def _extract_title_text(content: str) -> tuple[str, bool]:
    """Strict JSON, then a loose JSON scan, then first-line prose (a provider ignoring ``response_format`` still titles).

    A truncated structured payload is dropped rather than handed to the prose fallback: the fragment
    would otherwise be persisted as the session title."""
    if not content:
        return "", False
    raw = content.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", raw, re.DOTALL)
    if fenced:
        raw = fenced.group(1).strip()
    title, needs_context = _extract_json_title(raw)
    if title is not None:
        return title, needs_context
    if _is_truncated_structured_output(raw):
        return "", False
    # Prose fallback: scrub <think> blocks so reasoning can't leak into a title.
    try:
        from agent.agent_runtime_helpers import strip_think_blocks
        raw = strip_think_blocks(None, raw).strip()
    except Exception:
        logger.debug("strip_think_blocks unavailable for title output", exc_info=True)
    return _strip_title_prefix(_first_line(raw)).strip("\"'").strip(), False


def _title_from_reasoning(message: Any) -> tuple[str, bool]:
    """(title, needs_context): the ``{"title": ...}`` payload when a reasoning model put it in ``reasoning_content`` / ``reasoning``
    and left ``content`` empty (glm-5 / minimax under ``json_schema``, #82291). Structured extraction only:
    chain-of-thought prose is never a title, so there is no prose fallback here."""
    for field in ("reasoning_content", "reasoning"):
        text = getattr(message, field, None)
        if isinstance(text, str) and text.strip():
            title, needs_context = _extract_json_title(text.strip())
            if title is not None and (title or needs_context):
                return title, needs_context
    return "", False


# Code pages a model's UTF-8 bytes have come back through (``à`` = C3 A0 read as cp1250 gives ``Ă`` plus
# a no-break space, which the whitespace collapse below would then make permanent).
_MOJIBAKE_CODECS = ("cp1252", "cp1250", "latin-1")


def _repair_mojibake(text: str, typed: Optional[set[str]] = None) -> str:
    """``text`` with UTF-8 restored when it is UTF-8 read through a single-byte code page; unchanged
    otherwise. Strict both ways, so ordinary accented text never round-trips into something else. With
    ``typed`` (the non-ASCII characters of the title input), a repair must only produce characters the
    user typed: clean Romanian ``Ăş`` is also valid cp1250-read UTF-8 for ``ú``."""
    for codec in _MOJIBAKE_CODECS:
        try:
            repaired = text.encode(codec).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if repaired != text and (typed is None or all(c in typed for c in repaired if ord(c) > 0x7F)):
            return repaired
    return text


def _typed_chars(source: str) -> set[str]:
    """Non-ASCII characters of the title input, in both cases (a title may capitalize what the user typed)."""
    return {c for char in source if ord(char) > 0x7F for c in (char, *char.upper(), *char.lower())}


def _byte_spellings() -> dict[str, tuple[int, ...]]:
    """Each glyph a UTF-8 byte >= 0x80 shows as under the code pages models echo: cp1252/cp1250/latin-1
    plus Greek cp1253 and Turkish cp1254 (#149025's ``ArkadaμƒΔ±ΕŸ`` mixes cp1252 and cp1253 glyphs)."""
    table: dict[str, list[int]] = {}
    for codec in (*_MOJIBAKE_CODECS, "cp1253", "cp1254"):
        for byte in range(0x80, 0x100):
            with suppress(UnicodeDecodeError):
                spelled = table.setdefault(bytes([byte]).decode(codec), [])
                if byte not in spelled:
                    spelled.append(byte)
    return {glyph: tuple(found) for glyph, found in table.items()}


_BYTE_SPELLINGS = _byte_spellings()


def _decode_spelled(glyphs: str) -> str:
    """The single character whose UTF-8 bytes ``glyphs`` spell, one glyph per byte; ``""`` otherwise."""
    options = [_BYTE_SPELLINGS.get(glyph) for glyph in glyphs]
    if not all(options):
        return ""
    for combo in itertools.product(*options):
        with suppress(UnicodeDecodeError):
            decoded = bytes(combo).decode("utf-8")
            if len(decoded) == 1:
                return decoded
    return ""


def _repair_spelled_chars(text: str, typed: set[str]) -> Optional[str]:
    """``text`` with each character the user typed restored where the model spelled out its UTF-8 bytes
    (a model can emit that mixed with intact words, so a whole-string round trip cannot undo it, #149025).

    Only characters in ``typed`` (``_typed_chars`` of the title input) count as repairs, so ordinary text whose letters happen to form a
    UTF-8 sequence (Turkish ``İş``) stays as is. Once a repair proves the output is byte-damaged, a leftover
    letter or symbol the user never typed is undecodable residue (``μƒ``): None, so the caller keeps the
    title derived from the user's own words."""
    out: list[str] = []
    i, repaired = 0, False
    while i < len(text):
        char = next((c for n in (2, 3, 4) if (c := _decode_spelled(text[i:i + n])) in typed), "")
        if char:
            i += len(char.encode("utf-8"))
            out.append(char)
            repaired = True
        else:
            out.append(text[i])
            i += 1
    if not repaired:
        return text
    fixed = "".join(out)
    if any(c not in typed and ord(c) > 0x7F and unicodedata.category(c)[0] in "LS" for c in fixed):
        logger.debug("Rejecting byte-damaged title output: %r", text)
        return None
    return fixed


def _clean_title(text: str, source: str = "") -> Optional[str]:
    """Normalize a model-produced title, or None when nothing usable remains. ``source`` is the text the
    title was generated from; it lets byte-spelled characters the user typed be restored."""
    typed = _typed_chars(source) if source else None
    text = _repair_mojibake(text or "", typed)
    if typed is not None:
        repaired = _repair_spelled_chars(text, typed)
        if repaired is None:
            return None
        text = repaired
    title = _strip_title_prefix(" ".join((text or "").split()).strip("\"'").strip()).rstrip(".!,;:")
    if len(title) > 80:
        title = title[:77].rstrip() + "..."
    return title or None


def _safe_callback(callback: Optional[Callable], args: tuple, log_fmt: str, label: str) -> None:
    """Invoke an optional consumer callback, never raising."""
    try:
        if callback is not None:
            callback(*args)
    except Exception:
        logger.debug(log_fmt, label, exc_info=True)


def _report_failure(failure_callback: Optional[FailureCallback], exc: BaseException, label: str) -> None:
    _safe_callback(failure_callback, ("title generation", exc), "%s failure_callback raised", label)


def _notify_title(title_callback: Optional[TitleCallback], title: str, source: str, label: str) -> None:
    _safe_callback(title_callback, (title, source), "%s callback failed", label)


def _is_provisional_greeting_title(title: str) -> bool:
    """The prompt's greeting placeholder (also "Friendly greeting in chat" and quoted/bracketed variants)."""
    normalized = re.sub(r"^[\W_]+|[\W_]+$", "", title.strip(), flags=re.UNICODE).lower()
    return normalized in (_PROVISIONAL_GREETING_TITLE, _PROVISIONAL_GREETING_TITLE + " in chat")


def _is_prompt_example_echo(title: str) -> bool:
    """Return True when *title* is one of the prompt's own example titles.

    Comparison is case-insensitive after stripping any leading/trailing run of
    non-letter/non-digit characters, so bracket/quote wrappers cannot bypass
    the guard — while ``_clean_title`` keeps brackets for real titles like
    "(WIP) Fix build". Unicode-aware so full-width wrappers are covered too.
    """
    normalized = re.sub(r"^[\W_]+|[\W_]+$", "", title.strip(), flags=re.UNICODE).lower()
    return normalized in _EXAMPLE_ECHO_REJECT


def _cjk_char_count(text: str) -> int:
    """CJK script characters in ``text`` after canonical composition (NFD Hangul is conjoining jamo,
    outside the syllable block, so the same visible reply would otherwise count 0)."""
    return sum(1 for ch in unicodedata.normalize("NFC", text) if any(lo <= ch <= hi for lo, hi in _CJK_RANGES))


def _is_answer_shaped(title: str) -> bool:
    """True when the model answered the user instead of titling the session.

    Titling is a 3-7 word task with a short result; a reply is a full sentence. The word count covers
    space-delimited text and the character budget covers CJK, where ``str.split()`` sees no boundaries.
    NFKC first, for the judgement only (the stored title keeps its bytes): decomposed Hangul is the
    same text as precomposed, and fullwidth punctuation the same as ASCII. The character count reads
    the NFC text, where fullwidth punctuation still counts as CJK text.
    """
    text = unicodedata.normalize("NFKC", title)
    if len(text.split()) > _MAX_TITLE_WORDS:
        return True
    cjk = _cjk_char_count(title)
    return cjk > _MAX_UNPUNCTUATED_TITLE_CJK_CHARS or (
        cjk > _MAX_TITLE_CJK_CHARS and _SENTENCE_PUNCTUATION.search(text) is not None)


@dataclass(frozen=True)
class TitleReply:
    """One title request's outcome; ``needs_context``: the text named no topic, so the title is a stopgap."""

    title: Optional[str] = None
    needs_context: bool = False


def _followup_title_input(user_message: str, found: str) -> str:
    """The typed opener without its attachments (a login page is noise by now, and an opener that is only an
    attachment is a file path), then what the agent said."""
    typed = "" if _attachment_only_opener(user_message) else _CONTEXT_FOOTER_RE.sub(
        "", _summarize_user_message(user_message)).strip()[:_FOLLOWUP_OPENER_CHARS]
    return (typed + _FOLLOWUP_LABEL + found.strip())[:MAX_TITLE_INPUT_CHARS]


def generate_title(user_message: str, **kwargs: Any) -> Optional[str]:
    """The title :func:`request_title` got for ``user_message``, or None."""
    return request_title(user_message, **kwargs).title


def request_title(
    user_message: str,
    timeout: Optional[float] = None,
    failure_callback: Optional[FailureCallback] = None,
    main_runtime: dict | None = None,
    runtime_validator: Optional[RuntimeValidator] = None,
    title_preview: str | None = None,
    found: str | None = None,
) -> TitleReply:
    """Title from the opening message alone, so the chat is named at once; ``found`` adds what the agent has
    said since, for an opener that named no topic. ``runtime_validator`` runs right before the request;
    False skips silently.

    If it returns False (e.g. the user's model was switched since the background thread captured its runtime
    snapshot), the call is skipped silently — no request is sent, so a stale title request can't reload a
    model the runtime already unloaded (#19027).
    """
    if not _auto_title_enabled():
        logger.debug("Auto-title skipped: auxiliary.title_generation.enabled=false")
        return TitleReply()
    try:
        if runtime_validator is not None and not runtime_validator():
            logger.debug("Title generation skipped: runtime validator returned False")
            return TitleReply()
    except Exception:  # fail open: a broken validator must not disable titling
        logger.debug("Title runtime validator raised; proceeding", exc_info=True)
    if not found and _attachment_only_opener(user_message) and not is_titleable_user_message(user_message, title_preview):
        return TitleReply()
    user_snippet = _followup_title_input(user_message, found) if found else build_title_input(user_message, title_preview)
    if not user_snippet.strip() or (
        # An attachment-only opener (manual attach, no paste preview) reaches
        # here via auto_title_session, which lacks the instant-title guard:
        # refuse it rather than titling the session after the file path (#92068).
        not title_preview and _attachment_only_opener(user_snippet)
    ):
        return TitleReply()
    language = _title_language()
    # str.replace, not str.format: the prompt embeds literal JSON braces.
    prompt = _TITLE_PROMPT_TEMPLATE.replace(
        "__LANGUAGE_RULE__", _LANGUAGE_RULE_PINNED.format(language=language) if language else _LANGUAGE_RULE_MATCH_USER,
    )
    try:
        # Use the provider's default temperature instead of forcing 0.3.
        # Some models (e.g. GPT-5.6) only accept their server-side default
        # and reject explicit temperature values, causing the daemon title
        # thread to fail with "Unsupported value: 'temperature'".
        # See: #72351, #51083, #51157
        response = call_llm(
            task="title_generation",
            messages=[{"role": "system", "content": prompt}, {"role": "user", "content": user_snippet}],
            # A title is a handful of tokens, but 64 was cut mid-JSON by fenced/prefixed replies and by
            # reasoning models whose thinking survives the disable below (#83903, #82291). A model that
            # honours the JSON contract stops after ~15 tokens regardless, so the ceiling only costs on
            # replies that would have been garbage anyway. temperature=None: omitted from the wire so
            # default-only reasoning models accept the first request (#72351).
            max_tokens=TITLE_MAX_TOKENS, temperature=None, timeout=timeout, main_runtime=main_runtime,
            extra_body={"response_format": _TITLE_RESPONSE_FORMAT},
            # The module contract above promises thinking-disabled operation,
            # but nothing enforced it: with the aux default reasoning_effort
            # "" (provider default), Gemini enables internal thinking and
            # bills thought tokens against max_tokens=64 — the JSON payload
            # never lands, and the prose fallback stores the opening fence
            # ("```json") as the session title (#91927).
            reasoning_config={"enabled": False},
        )
        message = response.choices[0].message
        raw_title, needs_context = _extract_title_text(message.content or "")
        if not raw_title and not needs_context:
            raw_title, needs_context = _title_from_reasoning(message)
        title = _clean_title(raw_title, user_snippet)
        if title is None and getattr(response.choices[0], "finish_reason", None) == "length":
            # e.g. thinking spent the output budget, or the cut left only text cleanup drops ("...");
            # without this the derived title just stays, unlogged.
            logger.warning("Title generation ended with finish_reason=length before returning a usable title")
        # Answer-shaped output guard: titling is a 3-7 word task, so a title with many words is a model that
        # ignored the task and answered the user's message instead ("I don't have context on X — that's not
        # something I recognize..."). Truncating would store half an assistant blob as the session title,
        # which is still an assistant blob — reject instead so the caller retries on the next exchange
        # (maybe_auto_title retries a placeholder title through the third exchange). Port of can1357/oh-my-pi#7306.
        # Measured on the text before _clean_title's 80-char cut, so a long URL prefix cannot push
        # most of an answer past the cut and hide it from the guard.
        if title is not None and _is_answer_shaped(" ".join(raw_title.split())):
            # Answer-shaped output: reject (not truncate) so the caller retries next exchange.
            logger.debug("Rejecting answer-shaped title output (%r)", title)
            title = None
        # Example-echo guard: a title that parrots one of the prompt's own
        # examples back verbatim says nothing about the session — reject it so
        # the instant derived title (a slice of the user's actual words)
        # survives instead. Exact match after wrapper-stripping, deliberately
        # not fuzzy, so a genuinely topical title that merely resembles an
        # example still passes. Wrappers are stripped for the comparison only
        # ("(Fix login button on mobile)" is the same canned echo as the bare
        # example). Port of QwenLM/qwen-code#9709.
        if title is not None and _is_prompt_example_echo(title):
            logger.debug("Rejecting prompt-example echo title: %r", title)
            title = None
        # Leaked chat-template token (``<|channel|>final``): reject so the next exchange retries, unless the user's
        # own message carries it (a question about ``<|endoftext|>``). Read before _clean_title's 80-char cut, which
        # can split the token. Port of can1357/oh-my-pi#22502.
        if title is not None and any(tok not in user_snippet for tok in _CONTROL_TOKEN_RE.findall(raw_title)):
            logger.debug("Rejecting title with a leaked control token: %r", title)
            title = None
        return TitleReply(title, needs_context)
    except Exception as e:
        # WARNING so it shows in agent.log without debug mode; stack at debug.
        logger.warning("Title generation failed: %s", e)
        logger.debug("Title generation traceback", exc_info=True)
        _report_failure(failure_callback, e, "Title generation")
        return TitleReply()


def _has_upgraded_title(session_db, session_id: str, *, persistence=None) -> bool:
    """True when the session already carries an ``llm``/``user`` title (or the check fails)."""
    try:
        if persistence is not None:
            from persistence.conversation.sessions import TitleSource
            return persistence.sessions.get_title_source(session_id) not in (None, TitleSource.DERIVED)
        source_fn = getattr(session_db, "get_session_title_source", None)
        if source_fn is not None:
            return source_fn(session_id) not in (None, "derived")
        return bool(session_db.get_session_title(session_id))
    except Exception:
        return True


def _has_derived_title(session_db, session_id: str, *, persistence=None) -> bool:
    """True when the session holds a placeholder; False when it can't tell (the store still ranks the write)."""
    try:
        if persistence is not None:
            from persistence.conversation.sessions import TitleSource
            return persistence.sessions.get_title_source(session_id) is TitleSource.DERIVED
        return session_db.get_session_title_source(session_id) == "derived"
    except Exception:
        logger.debug("Title source check failed for %s", session_id, exc_info=True)
        return False


def _persist_session_title(session_db, session_id, title, *, source, dedupe=True, persistence=None, replace=False):
    """Persist at *source* authority via ``set_auto_title`` (precedence check + write in one
    transaction, so a manual ``/title`` is never overwritten); None when a higher authority held the row.
    ``ValueError`` = unique-title index collision → append ``#N`` via ``get_next_title_in_lineage``;
    ``dedupe=False`` re-raises instead (the derived title is on the critical path, collides constantly
    on "hi", and the model replaces it a second later anyway).

    ``ValueError`` means the name is taken by an unrelated session (the unique-title index); rather than
    leave the session untitled (#50537), append a ``#N`` suffix via ``get_next_title_in_lineage``.

    A ``derived`` title leaves an existing placeholder alone unless ``replace``.
    """
    if source == "derived" and not replace and _has_derived_title(session_db, session_id, persistence=persistence):
        return None
    if persistence is not None:
        from persistence.conversation.sessions import TitleSource

        def auto_fn(sid, candidate, *, source):
            return persistence.sessions.set_auto_title(sid, candidate, source=TitleSource(source))
    else:
        auto_fn = getattr(session_db, "set_auto_title", None)

    def _set(candidate):
        if auto_fn is not None:
            if auto_fn(session_id, candidate, source=source):
                return candidate
            logger.debug("Skipping %s title: a higher-authority title already holds session %s", source, session_id)
            return None
        if session_db.set_session_title(session_id, candidate) is False:
            raise RuntimeError(f"session {session_id} not found when storing title")
        return candidate

    try:
        return _set(title)
    except ValueError:
        next_title_fn = (persistence.sessions.next_title_in_lineage if persistence is not None
                         else getattr(session_db, "get_next_title_in_lineage", None))
        deduped = next_title_fn(title) if dedupe and next_title_fn is not None else None
        if not deduped or deduped == title:
            raise
        return _set(deduped)


def apply_subagent_title(session_db, session_id: str, goal: str, *, persistence=None) -> Optional[str]:
    """Title a delegate run ``Subagent: <goal's first line>`` at ``derived`` authority. No model call:
    runs fan out in bulk, and the prefix alone is what tells them apart from conversations wherever
    ``sessions.show_subagents`` lists them (#97202). Collisions get ``#N``. Never raises."""
    try:
        derived = derive_title(goal) if is_titleable_user_message(goal) else None
        return _persist_session_title(
            session_db, session_id, f"Subagent: {derived}", source="derived", persistence=persistence,
        ) if derived else None
    except Exception:
        logger.debug("Subagent title failed for %s", session_id, exc_info=True)
        return None


def apply_instant_title(
    session_db, session_id: str, user_message: str, title_callback: Optional[TitleCallback] = None,
    title_preview: str | None = None, *, persistence=None,
) -> Optional[str]:
    """Write the derived title inline. Returns it, or None (no usable text, or a ``derived``+ title exists). Never raises.

    ``title_preview`` must reach this stage too: the model upgrade's own ``derive_title`` fallback writes
    ``derived`` provenance, which never replaces the ``derived`` title written here."""
    if not session_db or not session_id:
        return None
    try:
        title = derive_title(user_message, title_preview) if is_titleable_user_message(user_message, title_preview) else None
        persisted = _persist_session_title(
            session_db, session_id, title, source="derived", dedupe=False, persistence=persistence,
        ) if title else None
        if persisted:
            _notify_title(title_callback, persisted, "derived", "Instant-title")
        return persisted
    except Exception:
        logger.debug("Instant title failed", exc_info=True)
        return None


def _bind_title_accounting(session_db, session_id: str, *, persistence=None) -> None:
    """Tie this title thread's model call to the session."""
    # This thread starts AFTER the turn's ambient context was reset; republish it so the call carries
    # the same Portal ``conversation=`` tag (root-of-lineage) and bills usage to this session.
    from agent.aux_accounting import set_accounting_context
    from agent.portal_tags import set_conversation_context
    conversation_id = session_id
    with suppress(Exception):
        conversation_id = (persistence.lineage.conversation_root(session_id) if persistence is not None
                           else session_db.get_conversation_root(session_id)) or session_id
    set_conversation_context(conversation_id)
    # Same for the accounting context, so the title call's token usage is recorded against this session
    # (task='title_generation', #23270).
    set_accounting_context(session_db, session_id, persistence=persistence)


def auto_title_session(
    session_db,
    session_id: str,
    user_message: str,
    failure_callback: Optional[FailureCallback] = None,
    main_runtime: dict | None = None,
    title_callback: Optional[TitleCallback] = None,
    runtime_validator: Optional[RuntimeValidator] = None,
    title_preview: str | None = None,
    *,
    persistence=None,
    followup: Optional["TitleFollowup"] = None,
) -> None:
    """Generate and store the model title (daemon-thread target); skips sessions already carrying an
    ``llm``/``user`` title (a ``derived`` one is expected — upgrading it is the point). Never lets an
    exception escape (the threading excepthook would spray a traceback into the terminal); the canonical
    trigger is the post-``hermes update`` window where lazy imports read NEW source against OLD modules."""
    try:
        if followup is not None:
            followup.wait_for_previous_turn()
            main_runtime, runtime_validator = followup.runtime()
        if not session_db or not session_id or _has_upgraded_title(session_db, session_id, persistence=persistence):
            return
        _bind_title_accounting(session_db, session_id, persistence=persistence)
        reply = request_title(
            user_message, failure_callback=failure_callback, main_runtime=main_runtime,
            runtime_validator=runtime_validator, title_preview=title_preview,
        )
        title, source, replace = reply.title, "llm", False
        if followup is not None and reply.needs_context:
            followup.needed = True
            # Only over this message's own instant title: a later "keep going" must not rename the chat.
            source, replace = "derived", _stored_title(session_db, session_id, persistence=persistence) == derive_title(
                user_message, title_preview)
        elif title and _is_provisional_greeting_title(title):
            source = "derived"
        if not title:  # the inline attempt declined collisions; off the critical path the lineage scan is affordable
            title, source = derive_title(user_message, title_preview), "derived"
        if not title:
            return
        try:
            persisted = _persist_session_title(
                session_db, session_id, title, source=source, persistence=persistence, replace=replace)
        except Exception as e:
            logger.debug("Failed to set auto-generated title: %s", e)
            return
        if persisted is not None:
            logger.debug("Auto-generated session title: %s", persisted)
            _notify_title(title_callback, persisted, source, "Auto-title")
    except Exception as e:
        # WARNING so operators see it in agent.log; names the likely cause.
        logger.warning("Auto-title failed (harmless; if this started after an update, restart the running Hermes process): %s", e)
        logger.debug("Auto-title traceback", exc_info=True)
        _report_failure(failure_callback, e, "Auto-title")
    finally:
        if followup is not None:
            followup.drain(persistence)


def _run_holding_store(hold, target, *args, **kwargs) -> None:
    """``target`` while ``hold``, the thread's own reference on the store it writes, keeps it open."""
    try:
        target(*args, **kwargs)
    finally:
        hold.close()


def _title_thread(target: Callable, *args: Any, persistence=None, **kwargs: Any) -> threading.Thread:
    """An unstarted daemon thread running ``target`` in the caller's context."""
    # The thread must resolve auxiliary.title_generation (config, provider key, language) for the
    # profile whose turn this is: a bare Thread starts with an empty context and lands on the launch
    # profile under multiplex, titling X's session with the default profile's model and billing its key.
    from agent.memory_provider import spawn_context_thread
    if persistence is None:
        return spawn_context_thread(target, name="auto-title", args=args, kwargs=kwargs)
    # The caller may close its handle while the model is still answering: the thread writes through its own
    # reference, which keeps the profile's store open until the title is written (released when the thread ends,
    # or when a thread that never started is collected).
    from persistence_assembly import close_when_collected, open_persistence
    hold = open_persistence(persistence.scope)
    thread = spawn_context_thread(
        _run_holding_store, name="auto-title", args=(hold, target, *args), kwargs={**kwargs, "persistence": hold})
    close_when_collected(thread, hold)
    return thread


def title_runtime(agent: Any) -> dict[str, Any]:
    """``main_runtime`` and ``runtime_validator`` for a title request made now: it is skipped when the user
    switches models before it goes out (#19027)."""
    # ``session_id`` rides along so the background titler's OpenCode request carries the same
    # ``x-opencode-session`` affinity as the turn it belongs to (#112717).
    runtime = {k: getattr(agent, k, None)
               for k in ("model", "provider", "base_url", "api_key", "api_mode", "session_id")}
    return dict(main_runtime=runtime, runtime_validator=lambda: (
        getattr(agent, "model", None) == runtime["model"] and getattr(agent, "provider", None) == runtime["provider"]))


class TitleFollowup:
    """Renames a chat whose opener named no topic, from what the agent says during that turn.

    Progress updates write replaceable titles, since an early guess can be wrong; the turn's answer writes the
    final one. One worker runs at a time and keeps only the latest text. The opener's own title thread is the
    first worker: until its reply says the opener named no topic (``needed``), nothing else is asked."""

    def __init__(self, session_db, session_id: str, user_message: str, *, content_attached: bool = False,
                 persistence=None, title_callback: Optional[TitleCallback] = None, **request_kwargs: Any):
        self._session_db = session_db
        self.session_id = session_id
        self.content_attached = content_attached
        self.needed = False
        self._user_message = user_message
        self._persistence = persistence
        self._title_callback = title_callback
        self._request_kwargs = request_kwargs
        self._previous_worker: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._working = False
        self._closed = False
        self._pending: Optional[tuple[str, bool]] = None
        self._progress_left = _MAX_PROGRESS_TITLES
        self._numbered: dict[str, str] = {}  # title asked for -> title stored ("Name" -> "Name #2")

    def watch(self, opener: threading.Thread) -> None:
        self._working = True
        self._queue(opener)

    def _queue(self, worker: threading.Thread) -> None:
        chat = (str(get_hermes_home()), self.session_id)
        self._previous_worker = _CHAT_WORKERS.get(chat)
        _CHAT_WORKERS[chat] = worker

    def follow(self, agent: Any) -> None:
        """Take over what the turn may have changed: compression moves the chat to a new row, and a failover
        moves it to another model, which would fail the opener's own stale-model check."""
        self.session_id = agent.session_id
        self._request_kwargs.update(title_runtime(agent))

    def runtime(self) -> tuple[Optional[dict], Optional[RuntimeValidator]]:
        """The runtime a title request made now should use."""
        return self._request_kwargs.get("main_runtime"), self._request_kwargs.get("runtime_validator")

    def expect_answer(self) -> None:
        """The opener is only an attachment, with no text to title: name an unnamed chat from the reply."""
        self.content_attached = True
        self.needed = (_auto_title_enabled() and _model_title_upgrade_enabled()
                       and _session_is_untitled(self._session_db, self.session_id, persistence=self._persistence))

    def wait_for_previous_turn(self) -> None:
        """The previous turn's answer names the chat before this turn may (worker thread)."""
        worker, self._previous_worker = self._previous_worker, None
        if worker is not None and worker.is_alive():
            worker.join()

    def progress(self, text: str) -> None:
        if (self.needed or self._working) and self._progress_left > 0 and not title_upgrade_must_wait_for_turn(
                self._request_kwargs.get("main_runtime")):
            self._offer(text, final=False)

    def answer(self, text: str) -> None:
        self._offer(text, final=True)

    def _offer(self, text: str, *, final: bool) -> None:
        with self._lock:
            if self._closed or not text.strip() or not (self.needed or self._working):
                return
            self._closed = final
            self._pending = (text, final)
            if self._working:
                return
            self._working = True
        worker = _title_thread(self.drain, persistence=self._persistence)
        self._queue(worker)
        start_title_upgrade(worker)

    def drain(self, persistence=None) -> None:
        """Title from the latest text until none is left (worker thread)."""
        self.wait_for_previous_turn()
        while True:
            with self._lock:
                pending, self._pending = self._pending, None
                if pending is None or not self.needed:
                    self._working = False
                    return
            self._retitle(*pending, persistence)

    def _retitle(self, text: str, final: bool, persistence) -> None:
        session_db, session_id = self._session_db, self.session_id
        try:
            from agent.history_commentary import visible_commentary
            from agent.redact import redact_for_egress
            # What the user sees (no recalled memory or thinking), without secrets: it goes to the title model.
            found = redact_for_egress(visible_commentary(text), urls=True)
            if not found or not (final or self._progress_left) or _has_upgraded_title(
                    session_db, session_id, persistence=persistence):
                return
            self._progress_left -= 1
            _bind_title_accounting(session_db, session_id, persistence=persistence)
            reply = request_title(self._user_message, found=found, **self._request_kwargs)
            if not reply.title or reply.needs_context:
                return
            source = "llm" if final else "derived"
            # The chat's own numbered name, when the answer repeats an update's title: numbering it again would
            # skip to the next one.
            title = self._numbered.get(reply.title, reply.title)
            persisted = _persist_session_title(
                session_db, session_id, title, source=source, persistence=persistence, replace=True)
            if persisted:
                self._numbered[reply.title] = persisted
                self._progress_left = 0
                _notify_title(self._title_callback, persisted, source, "Follow-up title")
        except Exception:
            logger.warning("Follow-up title failed; the chat keeps its current name", exc_info=True)


def offer_title_progress(agent: Any, text: str, *, after_tool: bool) -> None:
    """Offer one of the agent's mid-turn updates to the title follow-up; never fatal.

    Text before the first tool result says what the agent will look at, not what it found, unless the opener
    carried the content itself (an image, an attached file). A reply a plugin is still holding back stays out of the title."""
    followup = getattr(agent, "_title_followup", None)
    if followup is None or getattr(agent, "_hold_stream", False) or not (after_tool or followup.content_attached):
        return
    try:
        followup.follow(agent)
        followup.progress(text)
    except Exception:
        logger.debug("Title progress update failed", exc_info=True)


def note_title_progress(agent: Any, messages: list[Any], assistant_msg: dict) -> None:
    """:func:`offer_title_progress` for the assistant row a tool round just appended to ``messages``."""
    if getattr(agent, "_title_followup", None) is None:
        return
    previous = messages[-2] if len(messages) > 1 else None
    offer_title_progress(agent, agent._interim_assistant_visible_text(assistant_msg),
                         after_tool=isinstance(previous, dict) and previous.get("role") == "tool")


def settle_title_from_answer(agent: Any, final_response: Any, *, stopped: bool) -> None:
    """Give the title follow-up the turn's answer; a stopped or failed turn has none. Never fatal."""
    followup = getattr(agent, "_title_followup", None)
    if followup is None or stopped or not isinstance(final_response, str):
        return
    try:
        followup.follow(agent)
        followup.answer(final_response)
    except Exception:
        logger.debug("Title settlement failed", exc_info=True)


def _is_real_user_turn(message: Any) -> bool:
    """A question a person actually asked (Hermes persists machinery under ``role="user"``)."""
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    content = message.get("content")
    metadata = message.get("display_metadata")
    preview = metadata.get("title_preview") if isinstance(metadata, dict) else None
    return is_titleable_user_message(content if isinstance(content, str) else flatten_message_text(content), preview)


def _stored_title(session_db, session_id: str, *, persistence=None) -> Optional[str]:
    """The session's title, "" when it has none, None when it can't tell."""
    getter = persistence.sessions.get_title if persistence is not None else getattr(session_db, "get_session_title", None)
    try:
        return str(getter(session_id) or "").strip() if callable(getter) else None
    except Exception:
        logger.debug("Title read failed for %s", session_id, exc_info=True)
        return None


def _session_is_untitled(session_db, session_id: str, *, persistence=None) -> bool:
    """No title of any provenance; False when it can't tell (no model call per turn for an unreadable title)."""
    return _stored_title(session_db, session_id, persistence=persistence) == ""


def _kanban_task_title() -> Optional[str]:
    """Kanban worker: the card's title, or ``Kanban task <id>`` when the board can't be read; None elsewhere
    (including delegate_task children of the worker, which inherit the env var but are not the card)."""
    task_id = (os.environ.get("HERMES_KANBAN_TASK") or "").strip()
    if not task_id or not is_dispatcher_owned_worker_context():
        return None
    try:
        from hermes_cli import kanban_db, kanban_db_connect
        from persistence.conversation.sessions import MAX_TITLE_LENGTH
        with kanban_db_connect.connect_closing() as conn:
            task = kanban_db.get_task(conn, task_id)
        title = " ".join((task.title or "").split()) if task is not None else ""
        # Cards have no length cap; the title store rejects past MAX_TITLE_LENGTH (and the ``#N``
        # retry suffix needs room), which would leave the worker nameless.
        cap = MAX_TITLE_LENGTH - 4
        if len(title) > cap:
            title = title[: cap - 1].rstrip() + "…"
    except Exception:
        logger.debug("Kanban task %s unreadable; naming the session after its id", task_id, exc_info=True)
        title = ""
    return title or f"Kanban task {task_id}"


def maybe_auto_title(
    session_db,
    session_id: str,
    user_message: str,
    conversation_history: Optional[list] = None,
    failure_callback: Optional[FailureCallback] = None,
    main_runtime: dict | None = None,
    title_callback: Optional[TitleCallback] = None,
    runtime_validator: Optional[RuntimeValidator] = None,
    title_preview: str | None = None,
    *,
    persistence=None,
    followup: Optional[TitleFollowup] = None,
) -> Optional[threading.Thread]:
    """Instant inline title, then a daemon-thread upgrade. Call at the START of a turn, before the model.

    Returns the upgrade thread: already started, or — when ``title_upgrade_must_wait_for_turn`` — left
    UNSTARTED for the caller to hand to ``start_title_upgrade`` once the turn's model request settled."""
    if not session_db or not session_id or not user_message:
        return None
    # History may be pre- or post-message. Past the opening turn, skip once the session holds an
    # ``llm``/``user`` name: count alone left a machinery-opened session nameless, and a ``derived``
    # name is still a placeholder (instant slice, or the model's greeting title for a bare "hi") that
    # the first substantive turn should replace. Untitled sessions always get another shot; a
    # placeholder gets turns 2-3, so a failing title model costs at most three calls, not one per turn.
    # The count only has to tell 1, 2-3 and more apart, so it stops at 4: reading a message for this costs time by
    # its length, and the whole history was read again on every turn of a long chat.
    user_msg_count = len(list(itertools.islice(filter(_is_real_user_turn, conversation_history or []), 4)))
    if user_msg_count > 1 and (
        _has_upgraded_title(session_db, session_id, persistence=persistence)
        or (user_msg_count > 3 and not _session_is_untitled(session_db, session_id, persistence=persistence))
    ):
        return None
    kanban_title = _kanban_task_title()
    if kanban_title:
        # The card already carries a human-written name; an auxiliary model call per spawned worker
        # only competes with the worker for capacity (#111166). Final (``llm``) authority: nothing
        # upgrades it later, and a manual ``/title`` still wins inside ``set_auto_title``.
        with suppress(Exception):
            persisted = _persist_session_title(session_db, session_id, kanban_title, source="llm", persistence=persistence)
            if persisted:
                _notify_title(title_callback, persisted, "llm", "Kanban task title")
        return None
    if not is_titleable_user_message(user_message, title_preview):
        if followup is not None and _attachment_only_opener(user_message):
            followup.expect_answer()
        return None
    if not _auto_title_enabled():  # config read after the cheap guards so the file isn't touched every turn
        logger.debug("Auto-title skipped: auxiliary.title_generation.enabled=false")
        return None
    apply_instant_title(session_db, session_id, user_message, title_callback, title_preview=title_preview,
                        persistence=persistence)
    if not _model_title_upgrade_enabled():
        logger.debug("Instant title persisted; model upgrade disabled by auxiliary.title_generation.model_upgrade_enabled=false")
        return None
    upgrade_kwargs: dict[str, Any] = dict(failure_callback=failure_callback, main_runtime=main_runtime,
                                          title_callback=title_callback, runtime_validator=runtime_validator)
    if isinstance(title_preview, str) and title_preview.strip():
        upgrade_kwargs["title_preview"] = title_preview
    if followup is not None:
        upgrade_kwargs["followup"] = followup
    upgrade = _title_thread(
        auto_title_session, session_db, session_id, user_message, persistence=persistence, **upgrade_kwargs)
    if followup is not None:
        followup.watch(upgrade)
    if title_upgrade_must_wait_for_turn(main_runtime):
        logger.debug("Auto-title upgrade deferred past the turn: shares the self-hosted endpoint with the main request")
        return upgrade
    start_title_upgrade(upgrade)
    return upgrade
