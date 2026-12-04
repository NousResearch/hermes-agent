"""Cron delivery: target resolution (origin/home/explicit/bot-chat/room), transcript mirroring and
session seeding, live-adapter / relay / standalone send lanes, and ``_deliver_result``.

Split out of ``cron.scheduler``. Import names from this module directly (``cron.scheduler`` only
imports the few it calls itself). Origin-resident helpers and sibling split modules are reached
late-bound (``_sched`` / module refs at the bottom) so monkeypatching the defining module works.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, List, Optional

from gateway.inbound_reply_context import record_cron_delivery, recording_cron_delivery
from gateway.outbound.targets import unknown_platform_error
from cron import inbox as _inbox


# Log-record parity with the origin module.
logger = logging.getLogger("cron.scheduler")


# Validates user-supplied delivery platform names, preventing env-var enumeration via crafted names.
# Plugin platforms are known through ``PlatformEntry.cron_deliver_env_var``, or as registered plugin
# platforms that deliver only to their config.yaml ``home_channel`` (WeCom callback); ``webhook`` is
# core-only and has neither.
_KNOWN_DELIVERY_PLATFORMS = frozenset({"webhook"})

# Gateway platforms whose adapter declares ``supports_async_delivery = False`` (request/response
# only, ``send()`` is a stub) — a cron report can never reach them, so they are never a
# deliver=origin destination.
_NON_PUSH_ORIGIN_PLATFORMS = frozenset({"api_server"})

# Home-target platforms tried first, in this order, by ``deliver=origin`` with no origin (first
# platform with a home chat wins) and ``deliver=all``; their env var is the plugin's
# ``cron_deliver_env_var``. Other plugin platforms follow by name (a fresh process loads deferred
# entries in name order, so this is the order they had when they trailed a static table).
_HOME_TARGET_PRIORITY = (
    "matrix", "telegram", "discord", "slack", "signal", "mattermost", "sms", "email", "dingtalk",
    "feishu", "wecom", "weixin", "bluebubbles", "qqbot", "whatsapp", "whatsapp_cloud",
)

# Back-compat: primary env var -> previous name, consulted when the primary is unset.
_LEGACY_HOME_TARGET_ENV_VARS = {"QQBOT_HOME_CHANNEL": "QQ_HOME_CHANNEL"}


def _resolve_cron_surface_mode(pconfig, logical_platform_name: str) -> str:
    """Return ``"in_channel"`` or ``"thread"`` (default) for a platform config.

    Native: flat ``platforms.<p>.extra.cron_continuable_surface``. Relay-fronted:
    ``platforms.relay.extra.<logical>.cron_continuable_surface`` (same sub-block as the relay's
    Slack knobs); the sub-block wins and is scoped to its logical platform. Unlike
    _relay_slack_extra, a sub-block that omits the knob falls back to the flat key (deliberate —
    the flat key must keep working), so a flat value applies to EVERY platform the relay fronts.
    """
    with contextlib.suppress(Exception):
        extra = getattr(pconfig, "extra", None) or {}
        sub = extra.get(str(logical_platform_name or "").lower())
        raw = sub.get("cron_continuable_surface") if isinstance(sub, dict) else None
        if raw is None:
            raw = extra.get("cron_continuable_surface")
        if raw is not None and str(raw).strip().lower() == "in_channel":
            return "in_channel"
    return "thread"


def _fresh_thread_overrides_origin_topic(pconfig) -> bool:
    """``platforms.<p>.extra.cron_fresh_thread_per_run: true``: a continuable job created inside a
    topic/thread opens a fresh thread per run instead of delivering back to its origin topic
    (#76548). Off by default; any value but a boolean ``true`` keeps the origin topic and warns."""
    extra = getattr(pconfig, "extra", None) or {}
    raw = extra.get("cron_fresh_thread_per_run", False) if isinstance(extra, dict) else False
    if isinstance(raw, bool):
        return raw
    logger.warning("cron_fresh_thread_per_run must be true or false, got %r; keeping the origin topic", raw)
    return False


def _origin_thread_is(job: dict, thread_id) -> bool:
    """Whether ``thread_id`` is the thread/topic recorded on the job's own origin."""
    origin_thread = (_resolve_origin(job) or {}).get("thread_id")
    return origin_thread is not None and str(origin_thread) == str(thread_id)


def _resolve_origin(job: dict) -> Optional[dict]:
    """Extract origin info from a job. Non-dict origins (provenance strings, hand-edited
    jobs.json) are treated as missing — otherwise every fire crashed on ``origin.get``.

    Without this guard, a job tagged with e.g. ``"combined-digest-replaces-x-and-y"`` crashed every fire
    attempt with ``'str' object has no attribute 'get'`` — ``mark_job_run`` recorded the failure, but the
    next tick re-loaded the same poisoned origin and crashed identically until the field was patched
    manually (#18722).
    """
    origin = job.get("origin")
    if isinstance(origin, dict) and origin.get("platform") and origin.get("chat_id"):
        # Jobs stamped before non-push origins stopped being captured (#69304): the api_server
        # adapter's send() is a stub, so honouring this origin fails every fire with
        # last_status=ok. Treat it as missing so deliver=origin takes the home-channel fallback.
        if str(origin["platform"]).lower() in _NON_PUSH_ORIGIN_PLATFORMS:
            return None
        return origin
    return None


def _cron_mirror_delivery_enabled(job: dict, cfg: Optional[dict] = None) -> bool:
    """Whether a cron delivery is also mirrored into the target chat's session transcript.

    Default OFF. Precedence: per-job ``attach_to_session`` (bool) → global
    ``cron.mirror_delivery`` → False. CARVE-OUT: the ``in_channel`` surface seeds its session
    independently of this knob (the seed IS that feature) — this governs only the thread-surface
    mirror. ``mirror_to_session`` runs at a turn boundary, so it is alternation- and cache-safe.
    """
    per_job = job.get("attach_to_session")
    if isinstance(per_job, bool):
        return per_job
    try:
        if cfg is None:
            cfg = _sched.load_config() or {}
        return bool((cfg.get("cron", {}) or {}).get("mirror_delivery", False))
    except Exception:
        return False


def _target_matches_origin(origin: dict, platform_name: str, chat_id: str,
                           thread_id: Optional[str]) -> bool:
    """True when a delivery target is the job's own origin conversation. A pinned origin
    thread_id must match — a target without it is a different lane. Mirror eligibility for
    non-origin targets is decided by ``_target_mirror_eligible``."""
    if (
        not origin
        or str(origin.get("platform", "")).lower() != str(platform_name).lower()
        or str(origin.get("chat_id", "")) != str(chat_id)
    ):
        return False
    origin_thread = origin.get("thread_id")
    return origin_thread is None or str(origin_thread) == str(thread_id or "")


# Provenance rank for the dedup OR-merge in _resolve_delivery_targets (higher = stronger mirror
# claim). Broadcasts rank 0 so "origin,all"/"all,origin" keep the origin tag regardless of order.
_MIRROR_PROVENANCE_RANK = {"origin": 3, "origin_fallback": 2, "home": 2, "explicit": 1}


def _target_mirror_eligible(
    job: dict, target: dict, *, global_mirror: bool, origin_match: Optional[bool] = None) -> bool:
    """Whether a resolved delivery target may receive the transcript mirror. Origin targets:
    always. ``origin_fallback`` (deliver=origin with no captured origin → home channel, standing
    in for the primary conversation) and ``home`` (user-written bare-platform token, e.g.
    ``deliver: slack`` — deliberately addresses that platform's home channel): same flags as a
    true origin. ``explicit`` ``platform:chat_id``: ONLY with per-job ``attach_to_session: true``
    — the global flag must never write transcripts into arbitrary explicitly-addressed chats.
    Untagged broadcast expansions (``all``) are never eligible. ``origin_match`` may be
    precomputed."""
    if origin_match is None:
        origin = _resolve_origin(job) or {}
        origin_match = _target_matches_origin(
            origin, target.get("platform", ""), target.get("chat_id", ""), target.get("thread_id"))
    if origin_match:
        return True
    resolved_from = target.get("_resolved_from")
    if resolved_from in ("origin_fallback", "home"):
        # Same precedence as _cron_mirror_delivery_enabled (keep in sync): a per-job False must
        # beat a global True even for callers that don't pre-merge `global_mirror`.
        per_job = job.get("attach_to_session")
        return per_job if isinstance(per_job, bool) else bool(global_mirror)
    if resolved_from == "explicit":
        return job.get("attach_to_session") is True
    return False


def _inchannel_seed_allowed(*, is_dm: bool, user_id: Optional[str]) -> bool:
    """Whether the flat in_channel seed may run. Group keys are user-isolated
    (``…:group:<chat_id>:<user_id>``): seeding without a real user_id creates an orphan session no
    reply resolves to — worse than no seed. DM keys omit user_id, so DMs are always seedable."""
    return bool(is_dm or user_id)


def _redact_cron_payload(text: str, what: str) -> str:
    """Fail-closed secret redaction for anything a cron job emits outward.

    Every outward lane — chat message, session mirror, bot-chat turn — must apply the same policy,
    so the policy lives in one place. ``force=True`` because this is a safety boundary, not
    logging: the ``security.redact_secrets`` preference governs how much is scrubbed from the
    user's own logs and must not be able to turn scrubbing off on the way out to a chat (same
    reasoning as ``agent/subagents/live_log.py``). Empty input is returned as-is; any failure
    inside the redactor replaces the payload entirely rather than letting an unscanned value out.
    """
    if not text:
        return text
    try:
        from agent.redact import redact_sensitive_text
        return redact_sensitive_text(text, force=True)
    except Exception as e:
        logger.warning("Failed to redact secrets from cron %s: %s", what, e)
        return "[REDACTED - redaction failed]"


def _cron_display_name(job: dict) -> str:
    """Job name/id as it appears in outward-facing text. The mirror sinks and the thread title
    splice the job *name* around the redacted payload, and the name is user-controlled config — a
    name embedding a credential would re-leak it next to the scrubbed body."""
    return _redact_cron_payload(job.get("name") or job.get("id", "cron"), "job name")


def _cron_mirror_message(job: dict, text: str) -> str:
    return f"[Cron delivery: {_cron_display_name(job)}]\n{text}"


def _cron_fresh_session_enabled(job: dict) -> bool:
    """Per-job opt-in: each delivery opens a NEW session and seeds the brief as assistant.

    Tape: system → assistant(brief) → user(reply). Avoids main-DM attach_to_session fake-user
    mirrors (alternation hack #2221/#2313). Phone uses a unique chat_id so Threads + reply
    routing stay isolated from the home DM.
    """
    return job.get("fresh_session") is True


def _fresh_session_chat_id(job: dict) -> str:
    """Stable-looking unique chat_id per fire so phone provisional threads + gateway keys isolate."""
    import re
    from datetime import datetime

    name = re.sub(r"[^a-z0-9]+", "-", str(job.get("name") or "cron").lower()).strip("-")[:32] or "cron"
    jid = str(job.get("id") or "job")[:12]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"cron-{name}-{jid}-{ts}"


def _title_cron_seed_session(adapter, session_id: Optional[str], job: dict) -> None:
    """Best-effort title the fresh session with the job name (never raises)."""
    if not session_id:
        return
    title = (job.get("name") or job.get("id") or "Cron brief").strip()
    if not title:
        return
    try:
        store = getattr(adapter, "_session_store", None)
        db = getattr(store, "_db", None) or getattr(store, "db", None)
        if db is not None and hasattr(db, "set_session_title"):
            from cron.scheduler import _set_cron_session_title
            _set_cron_session_title(db, session_id, title)
            return
        if store is not None and hasattr(store, "set_session_title"):
            store.set_session_title(session_id, title)
    except Exception as e:
        logger.debug(
            "Job '%s': could not title fresh session %s: %s",
            job.get("id", "?"), session_id, e,
        )


def _maybe_mirror_cron_delivery(
    job: dict, platform_name: str, chat_id: str, mirror_text: str, thread_id: Optional[str] = None,
    user_id: Optional[str] = None, *, enabled: bool = False,
) -> None:
    """Best-effort mirror of a cron delivery into the origin chat's session. No-op unless
    ``enabled`` (caller resolves it, scoped to the origin target). Rides the same
    ``mirror_to_session`` path as ``send_message``, passing ``user_id`` so user-isolated group
    chats resolve to the scheduling member. All failures swallowed — a successful delivery must
    never be reported failed because the mirror broke."""
    if not enabled:
        return
    if _cron_fresh_session_enabled(job):
        # fresh_session seeds its own assistant turn; never fake-user into the home DM.
        return
    text = (mirror_text or "").strip()
    if not text:
        return
    try:
        from gateway.mirror import mirror_to_session
        # The brief is not the agent speaking; an assistant-role mirror lands as assistant→assistant after
        # the agent's last turn and breaks strict alternation (issue #2221, the exact failure #2313
        # removed). A user-role turn collapses safely via repair_message_sequence's consecutive-user merge
        # on every provider, and the prefix preserves the "this came from cron" context that the dropped
        # SQLite mirror metadata would otherwise lose on replay.
        # Exception: jobs with fresh_session=true open a NEW session and seed role=assistant instead.
        ok = mirror_to_session(
            platform_name, str(chat_id), _cron_mirror_message(job, text),
            source_label="cron", thread_id=thread_id, user_id=user_id, role="user")
        if ok:
            logger.info(
                "Job '%s': mirrored delivery into %s:%s session transcript",
                job.get("id", "?"), platform_name, chat_id)
        else:
            logger.debug(
                "Job '%s': delivery mirror skipped for %s:%s "
                "(no matching gateway session — cold start)",
                job.get("id", "?"), platform_name, chat_id)
    except Exception as e:
        logger.debug(
            "Job '%s': delivery mirror failed for %s:%s: %s", job.get("id", "?"), platform_name,
            chat_id, e,
        )


# chat_type slot a platform's adapter puts on a NON-DM in-thread reply. Discord (and the default)
# key the shared "thread" lane; Slack, Matrix and Telegram (forum topics: ``_build_message_event``
# types every supergroup "group") keep the parent channel/room's "group" — a seed on the wrong slot
# is a row no reply ever resolves to (#111896, #112918).
_THREAD_REPLY_CHAT_TYPE = {"slack": "group", "matrix": "group", "telegram": "group"}


def _open_continuable_cron_thread(job: dict, adapter, chat_id: str, loop) -> Optional[str]:
    """Open a thread for a continuable cron job via ``adapter.create_handoff_thread``. Returns the
    thread_id, or ``None`` (no thread primitive / failed) = caller falls back to the DM mirror."""
    create_thread = getattr(adapter, "create_handoff_thread", None)
    if not callable(create_thread) or loop is None:
        return None
    thread_name = f"Hermes — {_cron_display_name(job)}"
    try:
        from agent.async_utils import safe_schedule_threadsafe
        coro = create_thread(str(chat_id), thread_name)
        future = safe_schedule_threadsafe(coro, loop)  # type: ignore[arg-type]
        if future is None:
            return None
        new_thread_id = future.result(timeout=30)
        return str(new_thread_id) if new_thread_id else None
    except Exception as e:
        logger.debug(
            "Job '%s': create_handoff_thread failed on %s — falling back to "
            "DM-session mirror: %s",
            job.get("id", "?"), getattr(adapter, "name", "?"), e)
        return None


def _seed_cron_session(
    job: dict, adapter, platform_name: str, chat_id: str, text: str, *, thread_id: Optional[str],
    chat_type: str, user_id: Optional[str], user_name: Optional[str] = None,
    chat_name: Optional[str], scope_id: Optional[str], discord_keys_on_thread: bool = False,
    role: str = "user", force_new: bool = False, labeled: bool = True,
) -> bool:
    """Create the session row (so the mirror has a target) and mirror the brief.

    Default role=user + labeled [Cron delivery] prefix (attach-into-existing-DM path, #2221/#2313).
    fresh_session jobs seed separately (bootstrap user + assistant brief) so the tape is
    system → user([scheduled check-in]) → assistant(brief) → user(reply) on a dedicated session.
    The seeded key must equal the reply's ``build_session_key``: chat_type, user_id, thread_id and
    scope_id (Slack team id) are all part of it, so callers pass exactly what the reply carries."""
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.mirror import mirror_to_session
    seeded_session_id: Optional[str] = None
    session_store = getattr(adapter, "_session_store", None)
    if session_store is not None:
        # Built-ins resolve via Platform(); plugin platforms (phone) may only exist after the
        # gateway registers them — fall back to a pseudo member so SessionSource keys still match
        # the reply path.
        platform_enum = None
        try:
            platform_enum = Platform(str(platform_name).lower())
        except (ValueError, KeyError):
            platform_enum = None
        if platform_enum is None:
            with contextlib.suppress(Exception):
                platform_enum = Platform._add_pseudo_member(str(platform_name).lower())
        if platform_enum is not None:
            # Discord keys in-thread messages with chat_id == thread_id; Slack/Telegram use the
            # parent channel.
            seed_chat_id = (
                str(thread_id)
                if discord_keys_on_thread and getattr(platform_enum, "value", None) == "discord"
                else str(chat_id)
            )
            dest_source = SessionSource(
                platform=platform_enum, chat_id=seed_chat_id, chat_name=chat_name,
                chat_type=chat_type,
                user_id=user_id, user_name=user_name, thread_id=thread_id,
                scope_id=str(scope_id) if scope_id else None)
            # Create the row and pass its exact id to the mirror — origin-heuristic rediscovery
            # bails on populated chats. force_new=True opens a dedicated row per brief.
            create_kwargs = {}
            if force_new:
                create_kwargs["force_new"] = True
            _entry = session_store.get_or_create_session(dest_source, **create_kwargs)
            seeded_session_id = getattr(_entry, "session_id", None)
    content = _cron_mirror_message(job, text) if labeled else text
    ok = mirror_to_session(
        platform_name, str(chat_id), content,
        source_label="cron", thread_id=thread_id, user_id=user_id, role=role,
        session_id=seeded_session_id,
    )
    if ok and force_new:
        _title_cron_seed_session(adapter, seeded_session_id, job)
    return ok


def _seed_cron_thread_session(
    job: dict, adapter, platform_name: str, chat_id: str, thread_id: str, mirror_text: str,
    chat_name: Optional[str] = None, is_dm: bool = False, scope_id: Optional[str] = None,
) -> None:
    """Seed the freshly-opened cron thread's session with the brief (never raises), else the
    user's in-thread reply resolves to a transcript without it. Threads are participant-shared
    (no real user_id); a DM thread must seed ``chat_type="dm"`` — DM-thread replies route through
    the DM arm (``…:dm:<chat>:<thread>``), so a "thread"-typed seed is a row no DM reply hits.
    Non-DM threads seed the slot the platform's adapter puts on an in-thread reply
    (``_THREAD_REPLY_CHAT_TYPE``)."""
    text = (mirror_text or "").strip()
    if not text:
        return
    try:
        ok = _seed_cron_session(
            job, adapter, platform_name, chat_id, text,
            thread_id=str(thread_id),
            chat_type="dm" if is_dm else _THREAD_REPLY_CHAT_TYPE.get(platform_name.lower(), "thread"),
            user_id="system:cron", user_name="Cron", chat_name=chat_name, scope_id=scope_id,
            discord_keys_on_thread=True)
        if ok:
            logger.info(
                "Job '%s': opened continuable thread %s on %s:%s and seeded the brief",
                job.get("id", "?"), thread_id, platform_name, chat_id)
        else:
            logger.warning(
                "Job '%s': thread seed did NOT land on %s:%s thread=%s — an "
                "in-thread reply will not see this brief",
                job.get("id", "?"), platform_name, chat_id, thread_id)
    except Exception as e:
        # WARNING, not debug: a silent seed failure IS the continuation-amnesia bug.
        logger.warning(
            "Job '%s': seeding cron thread session failed for %s:%s:%s: %s",
            job.get("id", "?"), platform_name, chat_id, thread_id, e)


def _seed_cron_channel_session(
    job: dict, adapter, platform_name: str, chat_id: str, mirror_text: str, *, is_dm: bool,
    user_id: Optional[str], chat_name: Optional[str] = None, scope_id: Optional[str] = None,
) -> bool:
    """Seed the FLAT (thread_id=None) session for an ``in_channel`` delivery; True on success.
    ``mirror_to_session`` only APPENDS to an existing session and the flat row is only created by
    an inbound human message, so create the row first or the brief is silently dropped. Group keys
    are user-isolated (``…:group:<chat_id>:<user_id>``): the seed MUST carry the origin's real
    user_id, not ``system:cron``; DM keys omit user_id. chat_type mirrors the inbound handler."""
    text = (mirror_text or "").strip()
    if not text:
        return False
    try:
        chat_type = "dm" if is_dm else "group"
        ok = _seed_cron_session(
            job, adapter, platform_name, chat_id, text,
            thread_id=None,  # flat — the whole-channel/DM session
            chat_type=chat_type, user_id=str(user_id) if user_id else None,
            chat_name=chat_name, scope_id=scope_id,
        )
        if ok:
            logger.info(
                "Job '%s': seeded flat in_channel session on %s:%s (chat_type=%s)",
                job.get("id", "?"), platform_name, chat_id, chat_type)
        return bool(ok)
    except Exception as e:
        # WARNING, not debug: a silent seed failure IS the continuation-amnesia bug.
        logger.warning(
            "Job '%s': seeding in_channel session failed for %s:%s: %s",
            job.get("id", "?"), platform_name, chat_id, e)
        return False


def _seed_cron_fresh_session(
    job: dict, adapter, platform_name: str, chat_id: str, mirror_text: str, *,
    chat_name: Optional[str] = None, scope_id: Optional[str] = None,
) -> bool:
    """Open a NEW session and seed bootstrap user + assistant brief (never raises).

    Phone replies key on chat_id alone; the delivery chat_id is unique per fire so this row is
    what the reply resolves to.

    Tape: system → user(\"[scheduled check-in]\") → assistant(brief) → user(reply).
    The thin user opener satisfies Anthropic's first-content-must-be-user rule without harming
    OpenAI-compat providers; the brief itself stays role=assistant (not a fake-user main-DM mirror).
    """
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.mirror import mirror_to_session

    text = (mirror_text or "").strip()
    if not text:
        return False
    bootstrap = "[scheduled check-in]"
    try:
        seeded_session_id: Optional[str] = None
        session_store = getattr(adapter, "_session_store", None)
        if session_store is not None:
            platform_enum = None
            try:
                platform_enum = Platform(str(platform_name).lower())
            except (ValueError, KeyError):
                platform_enum = None
            if platform_enum is None:
                with contextlib.suppress(Exception):
                    platform_enum = Platform._add_pseudo_member(str(platform_name).lower())
            if platform_enum is not None:
                dest_source = SessionSource(
                    platform=platform_enum,
                    chat_id=str(chat_id),
                    chat_name=chat_name or (job.get("name") or "Cron brief"),
                    chat_type="dm",
                    user_id=None,
                    thread_id=None,
                    scope_id=str(scope_id) if scope_id else None,
                )
                _entry = session_store.get_or_create_session(dest_source, force_new=True)
                seeded_session_id = getattr(_entry, "session_id", None)

        if not seeded_session_id:
            logger.warning(
                "Job '%s': fresh_session could not create session for %s:%s — seed skipped",
                job.get("id", "?"), platform_name, chat_id)
            return False

        # Bootstrap user first (Anthropic), then the real brief as assistant.
        ok_boot = mirror_to_session(
            platform_name, str(chat_id), bootstrap,
            source_label="cron", thread_id=None, user_id=None, role="user",
            session_id=seeded_session_id,
        )
        ok_brief = mirror_to_session(
            platform_name, str(chat_id), text,
            source_label="cron", thread_id=None, user_id=None, role="assistant",
            session_id=seeded_session_id,
        )
        ok = bool(ok_boot and ok_brief)
        if ok:
            _title_cron_seed_session(adapter, seeded_session_id, job)
            logger.info(
                "Job '%s': fresh_session seeded user bootstrap + assistant brief on %s:%s",
                job.get("id", "?"), platform_name, chat_id)
        else:
            logger.warning(
                "Job '%s': fresh_session seed incomplete on %s:%s "
                "(bootstrap=%s brief=%s) — a reply may not see this brief",
                job.get("id", "?"), platform_name, chat_id, ok_boot, ok_brief)
        return ok
    except Exception as e:
        logger.warning(
            "Job '%s': fresh_session seed failed for %s:%s: %s",
            job.get("id", "?"), platform_name, chat_id, e)
        return False


def _cron_job_origin_log_suffix(job: dict) -> str:
    """Secret-free provenance suffix (origin platform/chat/source-IP fields) for security warnings
    about a bad stored ``context_from`` reference, where no live request object exists."""
    origin = job.get("origin")
    if not isinstance(origin, dict):
        return ""
    fields = []
    for key in ("platform", "chat_id", "thread_id", "source_ip", "remote", "forwarded_for"):
        value = origin.get(key)
        if value is None:
            continue
        text = str(value).replace("\r", " ").replace("\n", " ").strip()
        if text:
            fields.append(f"origin_{key}={text[:200]!r}")
    return " " + " ".join(fields) if fields else ""


def _registry_entry(platform_name: str):
    """The ``PlatformEntry`` registered for *platform_name* (plugins discovered first), else ``None``."""
    with contextlib.suppress(Exception):
        from hermes_cli.plugins import discover_plugins
        discover_plugins()  # idempotent
        from gateway.platform_registry import platform_registry
        return platform_registry.get(platform_name.lower())
    return None


def _plugin_cron_env_var(platform_name: str) -> str:
    """Cron home-channel env var registered by a plugin ``PlatformEntry.cron_deliver_env_var``."""
    return getattr(_registry_entry(platform_name), "cron_deliver_env_var", None) or ""


def _is_known_delivery_platform(platform_name: str) -> bool:
    """Valid cron delivery platform: built-in, a plugin with a ``cron_deliver_env_var`` (read via the primary's
    registration for a moved platform), or a registered plugin platform (its home target then comes from
    config.yaml only)."""
    name = platform_name.lower()
    return (name in _KNOWN_DELIVERY_PLATFORMS or bool(_resolve_home_env_var(name))
            or getattr(_registry_entry(platform_name), "source", None) == "plugin")


def resolve_cron_destination(
    job: dict, deliver_value: str, *, from_broadcast: bool = False, skipped: Optional[list] = None
) -> tuple[Optional[dict], Optional[str]]:
    """``(target, error)`` for one destination: delivery's resolver, and preflight's dry run of it.
    A platform that left core and whose plugin is not loaded here is served only by the primary's
    bot through an exact route on the parsed chat; when none serves it the error names the install.
    A bare token for such a platform whose home is saved in config.yaml is that saved home, so its error
    is the skipped-home one ``all``/``origin`` add to *skipped* (:func:`_note_unloaded_homes`): one per home."""
    target = _resolve_single_delivery_target(job, deliver_value, from_broadcast=from_broadcast, skipped=skipped)
    platform_name = str(target["platform"] if target else deliver_value.split(":", 1)[0]).strip()
    if not _unloaded.moved_platform_hint(platform_name) or (target and _preflight.shared_route_serves(target)):
        return target, None
    if ":" not in deliver_value and platform_name.lower() in _unloaded._unloaded_home_platforms():
        return None, _unloaded._unloaded_home_error(platform_name.lower())
    return None, unknown_platform_error(platform_name)


def _resolve_home_env_var(platform_name: str) -> str:
    """Env var name for a platform's cron home channel (``PlatformEntry.cron_deliver_env_var``). A moved
    platform whose plugin is not loaded here takes the name from the primary's registration, else from what core
    read (a managed worker has no registration), so its home address resolves like an explicit chat and
    ``resolve_cron_destination`` sends it only where a route serves it."""
    name = platform_name.lower()
    env_var = _plugin_cron_env_var(name)
    if env_var or not _unloaded.moved_platform_hint(name):
        return env_var
    from hermes_cli.left_core_migration import platform_home_env_var
    return getattr(_unloaded._primary_registration(name), "cron_deliver_env_var", None) or platform_home_env_var(name)


def _get_config_home_channel(platform_name: str):
    """Persisted ``HomeChannel`` from gateway config — the canonical store ``/sethome`` writes.
    The ``<PLATFORM>_HOME_CHANNEL`` env var is only a best-effort mirror; relay-fronted platforms
    may exist solely in config.yaml, so reading only the env mirror would drop their delivery."""
    try:
        from gateway.config import load_gateway_config, Platform
        return load_gateway_config().get_home_channel(Platform(platform_name.lower()))
    except Exception:
        logger.debug(
            "config home_channel lookup failed for platform %r", platform_name, exc_info=True)
        return None


def _home_env_lookup(env_var: str, suffix: str = "", *, strip: bool = False) -> str:
    """Value of ``<env_var><suffix>``, falling back to the legacy name (same suffix) when unset.
    Reads via ``get_secret``, not ``os.getenv``: in a multiplex gateway the tick runs with the
    job-owning profile's secret scope (run_one_job sets it), so this resolves the OWNING profile's
    value, not the host environ. ``os.getenv`` only if the scope module is missing."""
    try:
        from agent.secret_scope import get_secret
    except Exception:
        get_secret = None  # type: ignore

    def read(name: str) -> str:
        value = (get_secret(name, "") or "") if get_secret is not None else os.getenv(name, "")
        return value.strip() if strip else value

    value = read(env_var + suffix)
    legacy = _LEGACY_HOME_TARGET_ENV_VARS.get(env_var)
    if not value and legacy:
        value = read(legacy + suffix)
    return value


def _env_home_target_chat_id(platform_name: str) -> str:
    """Home chat id from the env mirror only (no config).

    Reads through ``get_secret`` (not raw ``os.getenv``) so a profile-scoped secret scope wins in a
    multiplex gateway. ``DISCORD_HOME_CHANNEL`` lives in each profile's ``.env``; in a multiplex process the
    winning cron tick runs with the job-owning profile's scope installed (run_one_job sets it), so reading
    via ``get_secret`` resolves the OWNING profile's chat id rather than the host process's ``os.environ``
    (#83182, chat-id leg — the token leg was fixed earlier; chat id / thread id resolve through the same
    leak).
    """
    env_var = _resolve_home_env_var(platform_name)
    return _home_env_lookup(env_var) if env_var else ""


def _get_home_target_chat_id(platform_name: str) -> str:
    """Home target chat id: env var (first, so operator overrides win) → legacy env var →
    config.yaml ``home_channel``."""
    value = _env_home_target_chat_id(platform_name)
    if value:
        return value
    home = _get_config_home_channel(platform_name)
    if home is None and _unloaded.moved_platform_hint(platform_name):
        return str(_unloaded._saved_home_channel(platform_name).get("chat_id") or "")
    return str(home.chat_id) if home is not None and home.chat_id else ""


def _get_home_target_thread_id(platform_name: str) -> Optional[str]:
    """Optional thread/topic id for a platform home target. Telegram: ``TELEGRAM_CRON_THREAD_ID``
    overrides ``TELEGRAM_HOME_CHANNEL_THREAD_ID`` — in topic mode a root-DM delivery lands in the
    system-only lobby where the user cannot reply.

    When topic mode is enabled, deliveries that land in the root DM (thread_id unset) end up in the
    system-only lobby where the user cannot reply — the gateway returns the lobby reminder and drops
    ``reply_to_message_id`` (#24409). Pointing cron at a dedicated topic via this env var lets replies work
    as expected without changing the lobby invariant.
    """
    if platform_name.lower() == "telegram":
        cron_thread = _home_env_lookup("TELEGRAM_CRON_THREAD_ID", strip=True)
        if cron_thread:
            return cron_thread
    env_var = _resolve_home_env_var(platform_name)
    value = _home_env_lookup(env_var, "_THREAD_ID", strip=True) if env_var else ""
    if value:
        return value
    # config.yaml fallback only when the chat id also came from config (an env-provided chat id
    # keeps its env-provided thread semantics).
    if not _env_home_target_chat_id(platform_name):
        home = _get_config_home_channel(platform_name)
        if home is None and _unloaded.moved_platform_hint(platform_name):
            return str(_unloaded._saved_home_channel(platform_name).get("thread_id") or "") or None
        if home is not None and home.thread_id:
            return str(home.thread_id)
    return None


def _home_target_order(named: list) -> list:
    """*named* with ``_HOME_TARGET_PRIORITY`` members first, the rest in their given order."""
    return [n for n in _HOME_TARGET_PRIORITY if n in named] + [n for n in named if n not in _HOME_TARGET_PRIORITY]


def _iter_home_target_platforms():
    """Iterate plugin platform names that expose a home channel, ``_HOME_TARGET_PRIORITY`` first."""
    with contextlib.suppress(Exception):
        from hermes_cli.plugins import discover_plugins
        discover_plugins()  # idempotent
        from gateway.platform_registry import platform_registry
        yield from _home_target_order([e.name for e in platform_registry.plugin_entries() if e.cron_deliver_env_var])


def _relay_fronted_delivery_platforms(connected: set) -> set:
    """Logical platforms deliverable through a connected relay. ``get_connected_platforms()`` only
    sees native platforms; fronted ones come from the same ``GATEWAY_RELAY_PLATFORMS`` stamp
    fire-time routing uses (validation symmetric with routing). No relay -> empty set."""
    if "relay" not in connected:
        return set()
    try:
        from gateway.relay import relay_fronted_platforms
        return relay_fronted_platforms()
    except Exception:
        logger.debug("relay fronted-platform lookup failed", exc_info=True)
        return set()


def cron_delivery_targets() -> list[dict]:
    """Platforms a cron job can auto-deliver to (single source of truth for UIs): valid delivery
    platform AND gateway-configured; ``home_target_set`` flags whether the home channel exists.
    ``{"id", "name", "home_target_set", "home_env_var"}`` dicts in canonical order; callers
    prepend the implicit ``local`` option themselves."""
    targets: list[dict] = []
    try:
        from gateway.config import load_gateway_config
        connected = {p.value for p in load_gateway_config().get_connected_platforms()}
        connected |= _relay_fronted_delivery_platforms(connected)
    except Exception:
        logger.debug("cron_delivery_targets: gateway config unavailable", exc_info=True)
        connected = set()

    for name in _iter_home_target_platforms():
        if name not in connected or not _is_known_delivery_platform(name):
            continue
        targets.append({
            "id": name,
            "name": name.replace("_", " ").title(),
            "home_target_set": bool(_get_home_target_chat_id(name)),
            "home_env_var": _resolve_home_env_var(name) or None})

    # Bot Chat targets: one per local profile (machine-local; no gateway config or home channel).
    try:
        from hermes_cli.profiles import list_profile_names
        for profile_name in list_profile_names():
            targets.append({
                "id": f"{BOT_CHAT_PLATFORM}:{profile_name}",
                "name": f"Bot Chat ({profile_name})",
                "home_target_set": True,
                "home_env_var": None})
    except Exception:
        logger.debug("cron_delivery_targets: profile listing unavailable", exc_info=True)
    return targets


def _origin_thread_is_stale(origin: dict) -> bool:
    """True when a Slack origin's thread is a stale creation-turn artifact. Thread-per-message
    Slack stamps each top-level message id as the session thread (a KEY, not a location); old jobs
    carry it as ``origin.thread_id``. Heuristic: if the origin chat IS the Slack home chat, the
    pinned thread is that artifact and delivery goes top-level (or to the home target's thread)."""
    if str(origin.get("platform") or "").lower() != "slack" or not origin.get("thread_id"):
        return False
    home_chat = _get_home_target_chat_id("slack")
    return bool(home_chat) and str(origin.get("chat_id")) == str(home_chat)


def _origin_delivery_thread(origin: dict):
    """The thread a deliver=origin job should use, stale stamps dropped."""
    if _origin_thread_is_stale(origin):
        return _get_home_target_thread_id("slack") or None
    return origin.get("thread_id")


def _home_target(platform_name: str, chat_id: str, resolved_from: Optional[str] = None) -> dict:
    """Target dict for a platform's configured home channel (+ optional mirror provenance)."""
    target = {
        "platform": platform_name,
        "chat_id": chat_id,
        "thread_id": _get_home_target_thread_id(platform_name)}
    if resolved_from:
        target["_resolved_from"] = resolved_from
    return target


def _resolve_single_delivery_target(
    job: dict, deliver_value: str, *, from_broadcast: bool = False, skipped: Optional[list] = None
) -> Optional[dict]:
    """Resolve one concrete auto-delivery target for a cron job.

    ``from_broadcast`` marks a bare-platform token that was produced by expanding a broadcast
    token (``all``) rather than written by the user; broadcast expansions carry no mirror
    provenance (fan-out is never continuable), while a user-written bare platform token is a
    deliberate home-channel address and gets the ``home`` tag. ``skipped`` collects the error of
    each saved home the origin fallback passed over because its platform plugin is not loaded."""
    origin = _resolve_origin(job)
    if deliver_value == "local":
        return None
    if _inbox.is_inbox_token(deliver_value):
        return _inbox.target_for(job, lambda: _resolve_single_delivery_target(job, "origin", skipped=skipped))
    room_address = parse_room_deliver_token(deliver_value)
    if room_address is not None:
        return resolve_room_target(job, room_address)
    # Must precede the generic platform:chat_id split so the profile name isn't parsed as chat_id.
    bot_chat_profile = parse_bot_chat_deliver_token(deliver_value)
    if bot_chat_profile is not None:
        return _resolve_bot_chat_target(job, bot_chat_profile)

    if deliver_value == "origin":
        if origin:
            return {
                "platform": origin["platform"],
                "chat_id": str(origin["chat_id"]),
                "thread_id": _origin_delivery_thread(origin),
                "_resolved_from": "origin",  # provenance for _target_mirror_eligible
            }
        # No origin (API/script job): fall back to a home channel instead of silently dropping. A saved
        # home ranked ahead of the one chosen but whose plugin is not loaded is reported, not skipped silently.
        deliverable = list(_iter_home_target_platforms())
        unloaded = [n for n in _unloaded._unloaded_home_platforms() if n not in deliverable]
        for platform_name in _home_target_order(deliverable + unloaded):
            if platform_name in unloaded:
                _unloaded._note_unloaded_homes([platform_name], skipped)
                continue
            chat_id = _get_home_target_chat_id(platform_name)
            if chat_id:
                logger.info(
                    "Job '%s' has deliver=origin but no origin; falling back to %s home channel",
                    job.get("name", job.get("id", "?")), platform_name)
                # Stands in for the primary conversation (NOT a broadcast): mirror-eligible.
                return _home_target(platform_name, chat_id, "origin_fallback")
        return None

    if ":" in deliver_value:
        platform_name, rest = deliver_value.split(":", 1)
        platform_key = platform_name.lower()
        from gateway.outbound.send import prepare_send_message_platforms, resolve_send_target
        prepare_send_message_platforms()
        # pass_unresolved_references: no model in the loop to react; an unknown-to-directory target
        # must reach the adapter as written or the job's output is silently lost.
        chat_id, thread_id, resolution_error = resolve_send_target(
            platform_key, rest, pass_unresolved_references=True)
        if resolution_error and _unloaded.moved_platform_hint(platform_key):
            # No plugin here to parse it; resolve_cron_destination sends it only where a route serves it.
            chat_id, thread_id, resolution_error = _unloaded._moved_platform_ref(platform_key, rest)
        if resolution_error:
            # Recorded in the run result, not only logged: another target reaching its chat must not
            # hide this one (a saved route to a platform that left core carries its install command).
            logger.warning("Invalid cron delivery target '%s': %s", deliver_value, resolution_error)
            if skipped is not None:
                skipped.append(f"delivery target '{deliver_value}' skipped: {resolution_error}")
            return None
        # Chat-only target on the origin chat adopts the origin lane where it is a durable place
        # (Telegram topic, Slack thread); Matrix/Mattermost threads are per-message ids -> top-level.
        if (
            thread_id is None and platform_key in ("telegram", "slack")
            and origin
            and str(origin.get("platform") or "").lower() == platform_key
            and str(origin.get("chat_id")) == str(chat_id)
            and origin.get("thread_id")
            and not _origin_thread_is_stale(origin)
        ):
            thread_id = origin.get("thread_id")
        return {
            "platform": platform_name,
            "chat_id": chat_id,
            "thread_id": thread_id,
            "_resolved_from": "explicit",  # mirror-eligible only under attach_to_session opt-in
        }
    platform_name = deliver_value
    home_provenance = None if from_broadcast else "home"
    if origin and origin.get("platform") == platform_name:
        chat_id = _get_home_target_chat_id(platform_name)
        if chat_id:
            return _home_target(platform_name, chat_id, home_provenance)
        # No home configured: falls back to the origin chat. No tag needed — the
        # origin-match check in _target_mirror_eligible already covers this target.
        return {
            "platform": platform_name,
            "chat_id": str(origin["chat_id"]),
            "thread_id": origin.get("thread_id"),
        }
    if not _is_known_delivery_platform(platform_name):
        if saved := [n for n in _unloaded._unloaded_home_platforms() if n == platform_name.lower()]:
            _unloaded._note_unloaded_homes(saved, skipped)
        elif (hint := _unloaded.moved_platform_hint(platform_name)) and skipped is not None:
            # A bare route to a moved platform (home in its *_HOME_CHANNEL env) is reported, never dropped.
            skipped.append(f"delivery target '{deliver_value}' skipped: no loaded plugin provides it{hint}")
        return None
    chat_id = _get_home_target_chat_id(platform_name)
    return _home_target(platform_name, chat_id, home_provenance) if chat_id else None


def _get_standalone_send_timeout() -> int:
    """Wall-clock bound for one standalone-lane send (#115469).

    ``_send_to_platform``'s gateway-loop dispatch deliberately awaits its future with no
    timeout ("the adapter and outer run_async bound the wait") — but on this lane the
    outer runner is a bare ``asyncio.run``, not ``tools.context.run_async``, so without a
    bound here a reconnecting transport pins the run (and the restart drain behind it)
    indefinitely. Mirrors the sibling lanes: live dispatch ``future.result(timeout=60)``,
    thread fallback ``result(timeout=30)``. ``cron.standalone_send_timeout_seconds``;
    default 60."""
    try:
        cfg = _sched.load_config()
        value = int(cfg.get("cron", {}).get("standalone_send_timeout_seconds", 60))
        return value if value > 0 else 60
    except Exception:
        return 60


def bot_chat_message(job: dict, content: str) -> str:
    """The inbound Bot Chat turn text for one cron output.

    Outward lane: this text becomes an inbound turn in another profile's Bot Chat through the
    live owner's durable admission record, so it gets the same fail-closed scrub as the chat
    message and the session mirror; the admitted record carries the scrubbed copy, never the raw
    output.
    """
    content = _redact_cron_payload(content, "bot-chat payload")
    job_name = _redact_cron_payload(job.get("name", job.get("id", "?")), "job name")
    return (
        f'[Cronjob "{job_name}" output — '
        f"scheduled job, not the user. Review it, act on anything that needs action, and "
        f"summarize for the chat.]\n\n{content}"
    )


def _deliver_to_bot_chat(job: dict, content: str, profile: str, *,
                         for_failure: bool = False) -> Optional[str]:
    """Admit job output to the target profile's authority as a real inbound Bot Chat turn.

    None means the target's durable receipt is settled (or a failure notice was recorded as
    ``suppressed`` — a durable disposition, never a send — and flagged on the job); anything
    else is an explicit unverified status string so Optional[str] callers cannot misreport
    admission as delivery. ``profile`` is ``""`` for the job's own profile. There is no
    second-writer fallback: a target whose authority is not ready gets the payload parked under
    the same delivery id (``cron.bot_chat_legacy.defer``) and admitted by a later tick.
    """
    import hashlib
    import json
    import uuid
    from hermes_constants import get_hermes_home
    from hermes_cli.profiles import get_profile_dir
    from bots.live_delivery import (
        deliver_to_live_owner, find_canonical_live_owner, read_delivery_result,
    )

    job_id = job.get("id", "?")
    profile_label = profile or "(own)"
    message = bot_chat_message(job, content)
    try:
        source_home = get_hermes_home().resolve()
        home = (get_profile_dir(profile) if profile else source_home).resolve()
        from gateway.warning_notifications import warning_notifications_enabled
        from hermes_cli.config_effective import load_user_config_effective
        suppress_notification = for_failure and not warning_notifications_enabled(
            BOT_CHAT_POLICY_PLATFORM, load_user_config_effective(home / "config.yaml"))
        # run_one_job/claim_fire attach the durable execution id before delivery. The
        # transient fallback supports direct helper callers, never deduping recurring
        # runs by their (potentially identical) output or previous last_run timestamp.
        run_id = job.get("execution_id")
        if not run_id:
            run_id = job.setdefault("_bot_chat_run_id", uuid.uuid4().hex)
        key = hashlib.sha256(json.dumps(
            [str(source_home), job_id, str(run_id), str(home)],
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        # Read BEFORE discovery: the previous owner may have exited after accepting.
        receipt = read_delivery_result(home, key)
        target = f"bot-chat:{profile_label}"
        if receipt is None and suppress_notification:
            # Suppression is a durable disposition, not a send: the failure notice is booked
            # against the job and never handed to the owner (the target profile hides
            # warning notifications).
            job.setdefault("_bot_chat_delivery_receipts", {})[target] = {
                "status": "suppressed", "delivery_id": key}
            job["_notification_all_targets_suppressed"] = True
            return None
        if receipt is None:
            try:
                owner = find_canonical_live_owner(home)
            except ValueError:  # the target's gateway is down or starting: not a disposition
                from cron.bot_chat_legacy import defer
                defer(key, job, content, home, for_failure=for_failure)
                job.setdefault("_bot_chat_delivery_receipts", {})[target] = {"status": "queued", "delivery_id": key}
                return f"{target} queued (receipt {key}): target profile not running; admitted once it is"
            if owner is None:
                return f"bot-chat delivery to profile '{profile_label}' unverified: no canonical Bot Chat"
            # A failure notice rides as ``diagnostic`` so the target's reply stays muted.
            receipt = deliver_to_live_owner(home, owner, message, delivery_id=key,
                **({"notification_category": "diagnostic"} if for_failure else {}))
        if (receipt["message"] != message
                or receipt.get("notification_category", "result") != ("diagnostic" if for_failure else "result")):
            raise ValueError("delivery id already belongs to a different payload")
        status = receipt["status"]
        receipts = job.setdefault("_bot_chat_delivery_receipts", {})
        receipts[target] = {"status": status, "delivery_id": key}
        logger.info("Job '%s': Bot Chat %s receipt=%s status=%s",
                    job_id, profile_label, key, status)
        if status == "settled":
            return None
        detail = ("completion unverified; do not resend" if status in ("queued", "claimed")
                  else receipt.get("error") or receipt.get("reason") or "not completed")
        return f"{target} {status} (receipt {key}): {detail}"
    except Exception as exc:
        return f"bot-chat delivery to profile '{profile_label}' unverified: {exc}"


def _normalize_deliver_value(deliver) -> str:
    """Normalize ``deliver`` to its canonical comma-separated string; ``"local"`` when falsy.
    Lists/tuples (MCP clients, hand-edited jobs.json) are flattened — ``str(["telegram"])`` would
    yield ``"['telegram']"`` and fail resolution silently."""
    if deliver is None or deliver == "":
        return "local"
    if isinstance(deliver, (list, tuple)):
        parts = [str(p).strip() for p in deliver if str(p).strip()]
        return ",".join(parts) if parts else "local"
    return str(deliver)


# Routing tokens resolve at fire time (a job outlives platform wiring). ``all`` = platforms with a
# configured home chat_id (_expand_routing_tokens); ``bot-chat`` is NOT in ``all`` (costs a turn).
_ROUTING_TOKENS = frozenset({"all"})

# Pseudo-platform: deliver output as a real inbound turn into a profile's "Bot Chat" (not a mirror).
# ``bot-chat`` = own profile; ``bot-chat:<name>`` = named profile on THIS machine.
BOT_CHAT_PLATFORM = "bot-chat"
# Bot Chat is the TUI/Desktop transcript, so its warning policy is display.platforms.tui.
BOT_CHAT_POLICY_PLATFORM = "tui"


def parse_bot_chat_deliver_token(part: str) -> Optional[str]:
    """``bot-chat[:<name>]`` → ``""`` (own profile), the name, or ``None`` if not a bot-chat
    token. Token is case-insensitive; the name is normalized later by the profile layer."""
    raw = (part or "").strip()
    lowered = raw.lower()
    if lowered == BOT_CHAT_PLATFORM:
        return ""
    prefix = BOT_CHAT_PLATFORM + ":"
    if lowered.startswith(prefix):
        return raw[len(prefix):].strip()
    return None


def _resolve_bot_chat_target(job: dict, profile_arg: str) -> Optional[dict]:
    """Resolve a bot-chat token to a delivery target. ``""`` = own profile (no ``-p`` needed);
    otherwise the profile must exist locally — cross-machine delivery is intentionally unsupported
    so same-named profiles on other gateways can never be targeted by accident."""
    if not profile_arg:
        return {"platform": BOT_CHAT_PLATFORM, "chat_id": "", "thread_id": None}
    try:
        from hermes_cli.profiles import normalize_profile_name, profile_exists
        canon = normalize_profile_name(profile_arg)
        if not profile_exists(canon):
            logger.warning(
                "Job '%s': bot-chat delivery profile '%s' not found on this "
                "machine — skipping target",
                job.get("id", "?"), profile_arg)
            return None
        return {"platform": BOT_CHAT_PLATFORM, "chat_id": canon, "thread_id": None}
    except Exception:
        logger.warning(
            "Job '%s': failed to resolve bot-chat profile '%s'", job.get("id", "?"), profile_arg,
            exc_info=True,
        )
        return None


def _expand_routing_tokens(part: str) -> list[str]:
    """Expand ``all`` to every home-target platform with a configured chat_id; non-tokens pass
    through as a single-element list."""
    if part.lower() not in _ROUTING_TOKENS:
        return [part]
    return [p for p in _iter_home_target_platforms() if _get_home_target_chat_id(p)]


def _delivery_lane_value(job: dict, *, for_failure: bool = False):
    """Raw deliver-lane value for a run outcome: the failure lane when ``for_failure`` and the job
    overrides it, else ``deliver``. Bookkeeping (outcome classification, unresolved-origin, incident
    'alerted' marking) must read the SAME lane the notice was routed through (NS-788)."""
    if for_failure:
        failure_deliver = job.get("failure_deliver")
        if failure_deliver is not None and str(failure_deliver).strip():
            return failure_deliver
    return job.get("deliver", "local")


def _snapshot_delivery_job(job: Mapping[str, Any]) -> dict[str, Any]:
    """Capture the fields used by normal target resolution so mid-run edits do not affect hooks."""
    snapshot: dict[str, Any] = {
        "id": str(job["id"]),
        "name": str(job.get("name") or job["id"]),
    }
    if "deliver" in job:
        deliver = job["deliver"]
        snapshot["deliver"] = list(deliver) if isinstance(deliver, (list, tuple)) else deliver
    if "origin" in job:
        origin = job["origin"]
        snapshot["origin"] = dict(origin) if isinstance(origin, Mapping) else origin
    return snapshot


def _resolve_delivery_targets(
    job: dict, *, for_failure: bool = False, skipped: Optional[list] = None
) -> list[dict]:
    """Resolve auto-delivery targets from comma-separated ``deliver``; ``all`` expands to every
    platform with a home channel and combines with explicit targets. Dedup by (platform, chat_id,
    thread_id). ``for_failure=True`` (failure summaries, interrupted-run notices, drift/preflight
    alerts) resolves from ``failure_deliver`` INSTEAD when the job carries one —
    ``failure_deliver: local`` is the structural opt-out; absent, failures follow ``deliver``.
    ``skipped`` collects, once each, the error of every destination its platform plugin not being loaded
    left unreached: a saved home channel ``all``/``origin`` could not reach, and a destination whose platform
    left core with no route serving it (it names the install), so a run that reached the others reports it."""
    deliver = _normalize_deliver_value(_delivery_lane_value(job, for_failure=for_failure))
    if deliver == "local":
        return []

    seen = {}
    targets = []
    for raw in deliver.split(","):
        raw = raw.strip()
        if not raw:
            continue
        from_broadcast = raw.lower() in _ROUTING_TOKENS
        if from_broadcast:
            _unloaded._note_unloaded_homes(_unloaded._unloaded_home_platforms(), skipped)
        for part in _expand_routing_tokens(raw):
            target, error = resolve_cron_destination(job, part, from_broadcast=from_broadcast, skipped=skipped)
            if error and skipped is not None and error not in skipped:
                skipped.append(error)
            if not target:
                continue
            key = (target["platform"].lower(), str(target["chat_id"]), target.get("thread_id"))
            kept = seen.get(key)
            if kept is None:
                seen[key] = target
                targets.append(target)
            elif (
                # Keep origin/origin_fallback/home provenance regardless of broadcast token order.
                _MIRROR_PROVENANCE_RANK.get(str(target.get("_resolved_from") or ""), 0)
                > _MIRROR_PROVENANCE_RANK.get(str(kept.get("_resolved_from") or ""), 0)
            ):
                kept["_resolved_from"] = target.get("_resolved_from")
    return targets


def _origin_unresolved(job: dict, *, for_failure: bool = False) -> bool:
    """``deliver: origin`` with nothing to deliver to (no origin, no home): not a failure. An origin
    ``resolve_cron_destination`` refused (its platform left core, no route serves it) is not this
    case, nor a saved home skipped because its platform plugin is not loaded; the run still reports it."""
    skipped: list = []
    return (_normalize_deliver_value(_delivery_lane_value(job, for_failure=for_failure)) == "origin"
            and not _resolve_delivery_targets(job, for_failure=for_failure, skipped=skipped)
            and not skipped)


def _resolve_delivery_target(job: dict) -> Optional[dict]:
    """Resolve the concrete auto-delivery target for a cron job, if any."""
    targets = _resolve_delivery_targets(job)
    return targets[0] if targets else None


def _result_field(send_result, key: str, default=None):
    """Read ``key`` from a SendResult-like object or the plain dict the silence filter returns."""
    if isinstance(send_result, dict):
        return send_result.get(key, default)
    return getattr(send_result, key, default)


def _confirm_adapter_delivery(
    send_result, job_id: str = "?", unverified: Optional[list] = None) -> bool:
    """Return True only if ``send_result`` unambiguously confirms delivery. ``None`` or no
    ``success`` attr/key is NOT success (would log "delivered" while nothing was sent).
    ``delivered is False`` REJECTS even with truthy ``success`` (the silence-narration filter
    returns ``{"success": True, "delivered": False}``). No ``message_id``/``raw_response`` is still
    accepted (some adapters return a bare success) but logged at WARNING as UNVERIFIED.

    A live adapter that returns ``None`` (e.g. a swallowed exception, a busy platform, or a code path that
    returns early without producing a ``SendResult``) must NOT be treated as success — doing so causes the
    scheduler to log ``"delivered to <chat> via live adapter"`` while the gateway never actually sees the
    message (#47056).
    * No ``message_id`` and no ``raw_response`` means we have no positive evidence of a send. Telegram
    ``SendResult`` objects carry ``message_id``; the dict-filter shape does not. See #77763.
    """
    if send_result is None:
        return False
    if isinstance(send_result, dict):
        has_success = "success" in send_result
    else:
        has_success = hasattr(send_result, "success")
    if not has_success or not bool(_result_field(send_result, "success")):
        return False
    if _result_field(send_result, "delivered") is False:
        return False
    if (
        _result_field(send_result, "message_id") is None
        and not _result_field(send_result, "raw_response")
    ):
        logger.warning(
            "Job '%s': live adapter reported success with no delivery evidence "
            "(no message_id, no raw_response) — treating as delivered but "
            "UNVERIFIED",
            job_id)
        if unverified is not None:
            unverified.append(True)
    return True


def _is_channel_dm_topic(runtime_adapter: Any, chat_id: Any, loop: Any, job_id: str) -> bool:
    """Is an ambiguous ``telegram:<positive_chat_id>:<numeric_thread_id>`` target a channel
    Direct-Messages topic (``direct_messages_topic_id``) rather than a private-chat forum topic
    (``message_thread_id``)? Shape cannot decide; signal is ``get_chat_info`` type == ``channel``.
    Fails SAFE to False (thread routing) without a probe or on any probe error/timeout.

    Callers gate this on the ambiguous shape first (``telegram:<positive_chat_id>:<numeric_thread_id>``) —
    that shape is identical for both cases, so shape alone cannot decide (this was the #52060 regression).
    Probe the live adapter's ``get_chat_info`` once and only return True when the chat is a channel.
    See #22773.
    """
    # Resolve on the CLASS, not the instance: a MagicMock instance auto-creates a truthy
    # ``get_chat_info``, so an instance-level probe would misclassify test doubles.
    get_chat_info = getattr(type(runtime_adapter), "get_chat_info", None)
    if not callable(get_chat_info):
        return False
    try:
        from agent.async_utils import safe_schedule_threadsafe
        coro = get_chat_info(runtime_adapter, str(chat_id))
        future = safe_schedule_threadsafe(coro, loop)  # type: ignore[arg-type]
        if future is None:
            return False
        # Metadata-only call, so a shorter bound than the send waits is intentional.
        info = future.result(timeout=10)
    except Exception:
        logger.debug(
            "Job '%s': get_chat_info probe failed for chat=%s — "
            "defaulting to message_thread_id routing",
            job_id, chat_id, exc_info=True)
        return False
    is_channel = isinstance(info, dict) and str(info.get("type") or "").lower() == "channel"
    if is_channel:
        logger.info(
            "Job '%s': chat=%s is a channel — routing via direct_messages_topic_id",
            job_id, chat_id)
    return is_channel


def _cron_delivery_notify_enabled(cfg: Optional[dict]) -> bool:
    """Resolve ``cron.delivery.notify`` (default True). Only an explicit ``False`` disables; a
    missing/malformed section keeps the default so a typo cannot silently mute briefs."""
    try:
        cron_cfg = (cfg or {}).get("cron")
        delivery_cfg = cron_cfg.get("delivery") if isinstance(cron_cfg, dict) else None
        return not isinstance(delivery_cfg, dict) or delivery_cfg.get("notify", True) is not False
    except Exception:
        return True


def _record_delivery_verification(job: dict, unverified_targets: list) -> None:
    """Persist ``last_delivery_unverified``: list of ``platform:chat_id[:thread_id]`` targets acked with no
    evidence, or None, alongside queued Bot Chat receipts and ``last_delivery_reached_none`` (from the
    transient ``_delivery_reached_none``: no target received a failed delivery). Never raises."""
    new_value = list(unverified_targets) or None
    queued = {target: receipt for target, receipt in
              job.get("_bot_chat_delivery_receipts", {}).items()
              if receipt["status"] in ("queued", "claimed")} or None
    values = {key: value for key, value in {
        "last_delivery_unverified": new_value, "last_delivery_queued": queued,
        "last_delivery_reached_none": job.pop("_delivery_reached_none", None) or None,
    }.items() if (job.get(key) or None) != value}
    if not values:
        return
    job.update(values)
    try:
        from cron.jobs import update_job
        update_job(job["id"], values)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Job '%s': could not record delivery verification: %s", job.get("id"), exc)


@dataclass
class _TargetDelivery:
    """Per-target delivery state shared by the live-adapter and standalone lanes."""

    job: dict
    platform: Any
    platform_name: str
    chat_id: str
    thread_id: Optional[str]
    transport: Any
    pconfig: Any
    runtime_adapter: Any
    target_adapters: Any
    config: Any
    loop: Any
    notify_delivery: bool
    origin: dict
    origin_target: bool
    origin_user_id: Optional[str]
    is_dm_target: bool
    mirror_text: str
    mirror_this_target: bool
    in_channel_surface: bool
    inchannel_continuable: bool
    opened_thread_id: Optional[str]
    live_adapter_ready: bool = False
    force_document: bool = False  # [[as_document]]: images go unrecompressed
    live_error: Optional[str] = None  # the live lane's own rejection string, e.g. "send_path_degraded"
    # The adapter's SendResult.retryable verdict for live_error (carried by DeliverySendError on the
    # exception arm, read off the SendResult on the unconfirmed arm). The string alone is ambiguous —
    # Telegram's "Not connected" is retryable while the bot client rebuilds, permanent when the fatal
    # is not — so the queue gate keys on this flag, not on widening a string set.
    live_retryable: Optional[bool] = None
    standalone_in_flight: bool = False  # the standalone send may have delivered (timeout, lost answer, partial)

    @property
    def is_relay(self) -> bool:
        return self.transport is not None and self.transport.is_relay

    @property
    def where(self) -> str:
        # A topic-routed target without its thread id names the wrong lane in failure reports.
        base = f"{self.platform_name}:{self.chat_id}"
        return f"{base}:{self.thread_id}" if self.thread_id else base


def _note_target_error(job: dict, msg: str, errors: list) -> None:
    """Log a per-target delivery failure as a WARNING and record it in ``errors``."""
    logger.warning("Job '%s': %s", job["id"], msg)
    errors.append(msg)


def _warn_live_lane_failure(job: dict, msg: str, is_relay: bool) -> None:
    """Relay targets have no standalone fallback, so the log line must not promise one."""
    if is_relay:
        logger.warning("Job '%s': %s", job["id"], msg)
    else:
        logger.warning("Job '%s': %s, falling back to standalone", job["id"], msg)


def _resolve_target_transport(
    job: dict, platform, platform_name: str, target: dict, adapters, config):
    """Resolve ``(transport, pconfig, runtime_adapter, target_adapters)`` for one target, or
    ``(None, error)`` when it cannot be served (relay-fronted with no live transport, or not
    configured/enabled)."""
    from gateway.delivery import DeliveryTransport, resolve_delivery_transport
    target_adapters = adapters
    transport = None
    if isinstance(adapters, _preflight.SharedRouteAdapters):
        # Credentialless satellite: the primary adapter serves THIS target only when an exact
        # primary route maps it to this profile; a miss fails closed below.
        # See #101113.
        shared = adapters.get(platform, target)
        target_adapters = {platform: shared} if shared is not None else {}
        if shared is not None:
            # The PRIMARY's route authorized this exact native adapter. The satellite's own
            # ``platforms.<p>`` block describes a connector it never runs (no credential), so
            # neither its absence nor ``enabled: false`` may veto the shared transport; only its
            # non-credential settings (continuable surface, reply mode) are kept (#89302, #103701).
            from dataclasses import replace
            from gateway.config import PlatformConfig
            own = config.platforms.get(platform)
            transport = DeliveryTransport(
                shared, replace(own, enabled=True) if own is not None else PlatformConfig(enabled=True),
                platform)
    if transport is None:
        transport = resolve_delivery_transport(platform, config, target_adapters)
    if transport is not None:
        pconfig = transport.config
        runtime_adapter = transport.adapter
    else:
        # Relay-fronted platforms have NO standalone fallback (the connector owns the credential),
        # so surface that instead of the native configured/enabled gate, which misdiagnoses them.
        from gateway.relay import relay_fronted_platforms
        if platform_name in relay_fronted_platforms():
            return None, (
                f"platform '{platform_name}' is relay-fronted and has no "
                "live gateway transport; start the gateway (its ticker "
                "owns relay-fronted delivery and will fire the job on "
                "schedule)"
            )
        pconfig = config.platforms.get(platform)
        runtime_adapter = None

    if transport is not None and (transport.is_relay or pconfig is None):
        # Relay transport carries the RELAY adapter's config (enablement already checked): the
        # logical platform is deliberately NOT natively enabled. A live NATIVE adapter with no
        # ``platforms.<p>`` block is the same shape — the owning process already authorized the
        # adapter; "no config" is not "disabled" (#89302).
        if pconfig is None:
            from gateway.config import PlatformConfig
            pconfig = PlatformConfig(enabled=True)
    elif not pconfig or not pconfig.enabled:
        return None, f"platform '{platform_name}' not configured/enabled{_unloaded.moved_platform_hint(platform_name)}"
    return (transport, pconfig, runtime_adapter, target_adapters), None


def _inchannel_surface_supported(runtime_adapter, platform_name: str) -> bool:
    """D6 probe: can this adapter deliver a continuable in_channel brief on ``platform_name``?
    Per-platform check first (one RelayAdapter fronts N platforms; the scalar attr only carries
    the PRIMARY identity's bit); native adapters use the class attribute."""
    per_platform_check = getattr(
        runtime_adapter, "supports_inchannel_continuable_for_platform", None)
    if callable(per_platform_check):
        try:
            return bool(per_platform_check(platform_name))
        except Exception:
            return False
    return bool(getattr(runtime_adapter, "supports_inchannel_continuable", False))


def _named_dm_topic(t: _TargetDelivery) -> Optional[str]:
    """The topic NAME of a ``telegram:<positive chat id>:<topic name>`` target, else None."""
    from gateway.config import Platform
    from gateway.delivery import _looks_like_int, looks_like_telegram_private_chat_id
    if (t.platform == Platform.TELEGRAM and t.thread_id is not None
            and looks_like_telegram_private_chat_id(str(t.chat_id)) and not _looks_like_int(str(t.thread_id))):
        return str(t.thread_id)
    return None


def _live_route_metadata(t: _TargetDelivery) -> tuple[Optional[str], dict, dict]:
    """Compute ``(route_thread_id, route_metadata, media_metadata)`` for a live send, ONCE so text
    and media agree. ``telegram:<positive_chat_id>:<numeric_thread_id>`` is ambiguous (private
    forum topic vs channel DM topic need OPPOSITE routing) — see ``_is_channel_dm_topic``.
    ``thread_id`` rides in ``route_metadata`` to bypass the router's private-chat anchor rule."""
    from gateway.config import Platform
    from gateway.delivery import _looks_like_int, looks_like_telegram_private_chat_id
    job = t.job
    thread_id = t.thread_id
    is_ambiguous_telegram_topic = (
        t.platform == Platform.TELEGRAM
        and thread_id is not None
        and looks_like_telegram_private_chat_id(str(t.chat_id))
        and _looks_like_int(str(thread_id))
    )
    if is_ambiguous_telegram_topic and _is_channel_dm_topic(
        t.runtime_adapter, t.chat_id, t.loop, job["id"]):
        # Channel DM topic: direct_messages_topic_id, no bare thread_id; media mirrors text.
        # See #22773.
        route_thread_id = None
        route_metadata = {
            "direct_messages_topic_id": str(thread_id), "job_id": job["id"],
            "notify": t.notify_delivery,
        }
        media_metadata = {"direct_messages_topic_id": str(thread_id), "notify": t.notify_delivery}
    else:
        # Forum-style topic or non-topic target: message_thread_id.
        # Put thread_id in *route_metadata* (not just the DeliveryTarget) deliberately — the
        # DeliveryRouter's private-chat topic detection (gateway/delivery.py) demands a reply anchor when
        # thread_id is absent from metadata; cron deliveries have no inbound reply anchor, so the metadata
        # key bypasses that check and lets the adapter route via a plain message_thread_id. See #52060.
        route_thread_id = str(thread_id) if thread_id is not None else None
        route_metadata = {"job_id": job["id"], "notify": t.notify_delivery}
        # A named private-DM topic stays on the target only: the router resolves the name
        # (ensure_dm_topic) and refreshes it on "thread not found" only when metadata carries no
        # thread routing key (#80483).
        if route_thread_id and _named_dm_topic(t) is None:
            route_metadata["thread_id"] = route_thread_id
        media_metadata = {"notify": t.notify_delivery}
        if thread_id:
            media_metadata["thread_id"] = thread_id

    # Relay egress discriminators (scope_id / user_id) from the persisted origin: the adapter's caches are cold
    # after a restart. See cron/scheduler_delivery_origin.py.
    _origin.stamp_origin_discriminators(t, route_metadata, media_metadata)
    return route_thread_id, route_metadata, media_metadata


_LIVE_SEND_CONFIRM_TIMEOUT_SECS = 60


def _live_send_text(
    t: _TargetDelivery, text_to_send: str, route_thread_id: Optional[str], route_metadata: dict, *,
    target_errors: list, delivery_errors: list, unverified_targets: list,
) -> tuple[bool, bool, Any]:
    """Schedule the text send on the gateway loop; returns ``(adapter_ok, timed_out, message_id)``.
    Re-raises a real send error so the caller falls through to standalone."""
    from agent.async_utils import safe_schedule_threadsafe
    from gateway.delivery import DeliveryRouter, DeliveryTarget, PartialDeliveryError
    job = t.job
    router = DeliveryRouter(t.config, t.target_adapters)
    route_target = DeliveryTarget(
        platform=t.platform, chat_id=str(t.chat_id), thread_id=route_thread_id, is_explicit=True)
    # Thread routing goes via the target (the router's Telegram DM-topic detection needs thread keys
    # absent from metadata). Send through the already-authorized transport: re-resolving from
    # target_adapters loses the SharedRouteAdapters satellite grant and drops the send (#115656).
    # cancel() cannot tell "never started" from "in flight": a run_coroutine_threadsafe future stays
    # PENDING until the coroutine finishes, so cancel() returns True mid-send AND kills it. The send
    # records its own start under a lock; a timeout abandons it only if it never began.
    dispatch_lock = threading.Lock()
    dispatch = {"started": False, "abandoned": False}
    import contextvars as _cv, functools as _ft  # chunk ids tagged at send end, in THIS profile
    record_ids = _ft.partial(_cv.copy_context().run, record_cron_delivery, t.platform_name, t.chat_id, text_to_send)

    async def _send_once():
        with dispatch_lock:
            if dispatch["abandoned"]:
                return None
            dispatch["started"] = True
        return await recording_cron_delivery(router._deliver_to_platform(
            route_target, text_to_send, route_metadata, transport=t.transport), record_ids)

    future = safe_schedule_threadsafe(_send_once(), t.loop)
    if future is None:
        target_errors.append("live adapter event loop scheduling failed")
        return False, False, None
    try:
        send_result = future.result(timeout=_LIVE_SEND_CONFIRM_TIMEOUT_SECS)
    except TimeoutError:
        # Slow confirmation != failure. Never started (loop wedged): nothing was sent, so fall through
        # to standalone or it is silently dropped. Started: in flight (a paced multi-chunk send can
        # legitimately outlast the wait) — leave it running; a standalone resend would DUPLICATE.
        with dispatch_lock:
            dispatch["abandoned"] = not dispatch["started"]
        if dispatch["abandoned"]:
            future.cancel()
            msg = f"live adapter send to {t.where} timed out before the coroutine was dispatched"
            logger.warning("Job '%s': %s, falling back to standalone", job["id"], msg)
            target_errors.append(msg)
            return False, False, None
        logger.warning(
            "Job '%s': live adapter send to %s:%s timed out "
            "after 60s; already dispatched (in flight), "
            "assuming delivered (skipping standalone fallback "
            "to avoid duplicate)",
            job["id"], t.platform_name, t.chat_id)
        return True, True, None
    except PartialDeliveryError as ex:
        # The head of a split send is already on screen: a standalone resend would duplicate it.
        raw = getattr(ex.result, "raw_response", None) or {}
        _note_target_error(
            job, f"live adapter send to {t.where} delivered {raw.get('delivered_chunks', '?')} of "
            f"{raw.get('total_chunks', '?')} chunks, then failed: {ex}", delivery_errors)
        return True, False, None
    except Exception as ex:
        # Real send error (not a slow confirmation): fall through to standalone. The router raises
        # a failed SendResult's error string, so this is where send_path_degraded arrives. The
        # adapter's retryable verdict rides DeliverySendError.send_retryable (None if it didn't).
        t.live_error = str(ex)
        t.live_retryable = getattr(ex, "send_retryable", None)
        target_errors.append(f"live adapter send failed: {ex}")
        raise

    # _deliver_to_platform returns a SendResult, or a plain dict {"success": True, "delivered":
    # False, ...} when the silence-narration filter drops the message.
    send_raw_response = _result_field(send_result, "raw_response")
    delivered_message_id = _result_field(send_result, "message_id")
    _evidence_gap: list = []
    send_success = _confirm_adapter_delivery(send_result, job["id"], _evidence_gap)
    if send_success and _evidence_gap:
        unverified_targets.append(t.where)

    if not send_success:
        if send_result is None:
            err, shape = "no response from adapter", "None"
        elif isinstance(send_result, dict):
            # A filtered drop carries no "error" — name the filter instead of reporting "unknown".
            err = send_result.get("error") or send_result.get("filtered") or "unknown"
            shape = "dict"
        else:
            err, shape = getattr(send_result, "error", None), type(send_result).__name__
        msg = f"live adapter send to {t.where} returned unconfirmed result ({shape}, error={err})"
        t.live_error = str(err) if err else None
        if isinstance(send_result, dict):
            t.live_retryable = send_result.get("retryable")
        else:
            t.live_retryable = getattr(send_result, "retryable", None)
        _warn_live_lane_failure(job, msg, t.is_relay)
        target_errors.append(msg)
        return False, False, None
    if send_raw_response and t.thread_id and send_raw_response.get("thread_fallback"):
        requested_thread_id = send_raw_response.get("requested_thread_id") or t.thread_id
        _note_target_error(
            job,
            f"configured thread_id {requested_thread_id} for "
            f"{t.where} was not found; delivered without thread_id",
            delivery_errors)
    return True, False, delivered_message_id


def _resolve_named_dm_topic(t: _TargetDelivery, topic_name: str, metadata: dict, delivery_errors: list,
                            n_media: int, *, refresh: bool) -> bool:
    """Resolve a named DM topic to its thread id through the router's resolver (cached by the
    adapter, so after a text send this is the id that send used), writing it to ``t.thread_id``
    (mirroring/seeding key on the numeric id) and ``metadata``. False = media dropped, never General."""
    from agent.async_utils import safe_schedule_threadsafe
    from gateway.delivery import _ensure_named_dm_topic
    future = safe_schedule_threadsafe(
        _ensure_named_dm_topic(t.runtime_adapter, str(t.chat_id), topic_name, refresh=refresh), t.loop)
    try:
        if future is None:
            raise RuntimeError("gateway loop unavailable")
        t.thread_id = future.result(timeout=30)
    except Exception as e:  # any resolver/adapter failure drops the media for this target
        logger.warning("Job '%s': named DM topic %r unresolved", t.job["id"], topic_name, exc_info=True)
        if n_media:
            delivery_errors.append(f"{n_media} media attachment(s) not delivered to {t.where}: {e}")
        return False
    metadata.update(thread_id=t.thread_id, telegram_dm_topic_created_for_send=True)
    return True


def _live_send_media(
    t: _TargetDelivery, media_metadata: dict, media_files: list, delivery_errors: list,
    unverified_targets: list, topic_name: Optional[str] = None) -> None:
    """Send extracted media as native attachments with the same routing as the text send."""
    routed_media_metadata = dict(media_metadata or {})
    if t.is_relay:
        routed_media_metadata["_relay_logical_platform"] = t.platform.value
        logical_home = t.config.get_home_channel(t.platform)
        if logical_home is not None and logical_home.chat_id == t.chat_id:
            if logical_home.user_id:
                routed_media_metadata["user_id"] = logical_home.user_id
            if logical_home.scope_id:
                routed_media_metadata["scope_id"] = logical_home.scope_id
    _media_errors = _send_media_via_adapter(
        t.runtime_adapter, t.chat_id, media_files, routed_media_metadata or None, t.loop, t.job,
        platform=t.platform, force_document=t.force_document,
    )
    if (topic_name and len(media_files) == sum("thread not found" in e.lower() for e in _media_errors)
            and _resolve_named_dm_topic(t, topic_name, routed_media_metadata, delivery_errors,
                                        len(media_files), refresh=True)):
        # The named topic vanished (a media-only job never runs the router's text refresh): recreate once.
        _media_errors = _send_media_via_adapter(
            t.runtime_adapter, t.chat_id, media_files, routed_media_metadata, t.loop, t.job,
            platform=t.platform, force_document=t.force_document)
    if t.job.pop("_media_ack_lost", False) and t.where not in unverified_targets:
        unverified_targets.append(t.where)
    # Surface per-file failures into run status: text delivered but attachment lost is not ok.
    for _me in _media_errors:
        delivery_errors.append(f"{_me} (target {t.where})")


def _seed_live_delivery_sessions(t: _TargetDelivery, delivered_message_id) -> None:
    """After a confirmed live send, seed continuation session(s) and run the generic mirror.
    Thread seeding is deferred here so open-succeeds/deliver-fails never seeds an unseen brief."""
    job = t.job
    origin = t.origin
    seed_kwargs = dict(
        chat_name=origin.get("chat_name"), is_dm=t.is_dm_target, scope_id=origin.get("scope_id"))
    # fresh_session: dedicated new session + assistant brief; no main-DM mirror / thread attach.
    if _cron_fresh_session_enabled(job):
        if t.runtime_adapter is not None:
            _seed_cron_fresh_session(
                job, t.runtime_adapter, t.platform_name, t.chat_id, t.mirror_text,
                chat_name=origin.get("chat_name") or job.get("name"),
                scope_id=origin.get("scope_id"),
            )
        else:
            logger.warning(
                "Job '%s': fresh_session requested but no runtime adapter for %s:%s — seed skipped",
                job.get("id", "?"), t.platform_name, t.chat_id)
        return
    thread_seeded = False
    inchannel_seeded = False
    if t.opened_thread_id:
        _seed_cron_thread_session(
            job, t.runtime_adapter, t.platform_name, t.chat_id, t.opened_thread_id, t.mirror_text,
            **seed_kwargs,
        )
        thread_seeded = True
    # in_channel: CREATE + seed the flat session (the mirror only APPENDS to an existing one). Same
    # `inchannel_continuable` gate as the flatten in _deliver_result (must not drift). Origin
    # seed without mirror opt-in; others only via _inchannel_seed_allowed (user-less seed = orphan).
    if t.in_channel_surface and t.inchannel_continuable and not thread_seeded:
        inchannel_seeded = _seed_cron_channel_session(
            job, t.runtime_adapter, t.platform_name, t.chat_id, t.mirror_text,
            user_id=t.origin_user_id, **seed_kwargs)
        if not inchannel_seeded:
            logger.warning(
                "Job '%s': in_channel seed did NOT land on %s:%s "
                "— a plain reply will not see this brief",
                job["id"], t.platform_name, t.chat_id)
        # Companion THREAD seed: a reply in the brief's own thread keys to (chat, thread=<ts>),
        # which the flat seed never touches. Seed it too so BOTH reply surfaces continue the job.
        if delivered_message_id:
            _seed_cron_thread_session(
                job, t.runtime_adapter, t.platform_name, t.chat_id, str(delivered_message_id),
                t.mirror_text,
                **seed_kwargs)
    elif t.in_channel_surface and not t.inchannel_continuable:
        logger.warning(
            "Job '%s': in_channel delivery to %s:%s is not a "
            "continuable target (origin=%s:%s thread=%s; not the "
            "origin conversation, and not a mirror-eligible "
            "fallback/opted-in target the seed can key) — seed "
            "skipped; the plain mirror below may still apply",
            job["id"], t.platform_name, t.chat_id,
            origin.get("platform"), origin.get("chat_id"), origin.get("thread_id"))
    _maybe_mirror_cron_delivery(
        job, t.platform_name, t.chat_id, t.mirror_text, thread_id=t.thread_id,
        user_id=t.origin_user_id,
        enabled=t.mirror_this_target and not thread_seeded and not inchannel_seeded)


def _deliver_via_live_adapter(
    t: _TargetDelivery, cleaned_text: str, media_files: list, *, target_errors: list,
    delivery_errors: list, unverified_targets: list,
) -> bool:
    """Deliver one target via the live gateway adapter; True once delivered. ``target_errors`` =
    this lane's soft failures (surfaced only if standalone also fails); ``delivery_errors`` =
    partial failures (media, thread fallback) that surface even on success."""
    job = t.job
    route_thread_id, route_metadata, media_metadata = _live_route_metadata(t)
    delivered = False
    try:
        # Send cleaned text (MEDIA tags stripped) through the gateway's DeliveryRouter so it gets
        # the same platform routing as live messages (Telegram's three-mode topic routing).
        text_to_send = cleaned_text.strip()
        adapter_ok, timed_out, delivered_message_id = True, False, None
        if not text_to_send and not media_files:
            # Fail closed so the run reports the empty payload.
            _note_target_error(
                job, f"live adapter send skipped (empty text and no media) for {t.where}",
                target_errors)
            adapter_ok = False
        elif text_to_send:
            adapter_ok, timed_out, delivered_message_id = _live_send_text(
                t, text_to_send, route_thread_id, route_metadata,
                target_errors=target_errors, delivery_errors=delivery_errors,
                unverified_targets=unverified_targets,
            )

        # Send extracted media files as native attachments via the live adapter, using the same
        # DM-topic-aware routing as the text send (#22773 — media previously used a bare thread_id and
        # landed in the General lane for private DM topics). Skip on an in-flight confirmation timeout: the
        # gateway loop is contended, so each media send would also block its 30s budget, and the text
        # payload is already assumed delivered (#38922). Record the skipped attachments so the drop is
        # visible rather than silently lost.
        if (topic_name := _named_dm_topic(t)) is not None and adapter_ok and not timed_out:
            adapter_ok = _resolve_named_dm_topic(
                t, topic_name, media_metadata, delivery_errors, len(media_files), refresh=False) or bool(text_to_send)
        if adapter_ok and not timed_out and media_files:
            _live_send_media(t, media_metadata, media_files, delivery_errors, unverified_targets, topic_name)
        elif timed_out and media_files:
            _note_target_error(job, f"{len(media_files)} media attachment(s) not delivered to {t.where} "
                               "(live adapter confirmation timed out)", delivery_errors)

        if adapter_ok:
            logger.info(
                # Log WHERE it went: a wrong-lane ghost delivery looks like a real one without it (#77763).
                "Job '%s': delivered to %s:%s via live adapter thread=%s message_id=%s",
                job["id"], t.platform_name, t.chat_id,
                route_thread_id if route_thread_id is not None else "-",
                delivered_message_id if delivered_message_id is not None else "-")
            delivered = True
            _seed_live_delivery_sessions(t, delivered_message_id)
    except Exception as e:
        err_msg = f"live adapter delivery to {t.where} failed: {e}"
        if not any(err_msg in err for err in target_errors):
            target_errors.append(err_msg)
        _warn_live_lane_failure(job, err_msg, t.is_relay)
    return delivered


def _deliver_standalone(
    t: _TargetDelivery, content: str, media_files: list, target_errors: list, delivery_errors: list,
) -> Optional[bool]:
    """Standalone fallback for a target the live lane did not deliver; True once the text was sent,
    in full or in part (a split send that failed after a chunk landed)."""
    job = t.job
    if t.is_relay:
        # Relay owns the destination and credential; a native retry could duplicate — fail closed.
        if not target_errors:
            target_errors.append(f"relay delivery to {t.where} failed")
        delivery_errors.extend(target_errors)
        return
    result, err = _standalone_send(t, content, media_files)
    partial = False
    if err is None and result and result.get("error"):
        # Not inside an except block — the error comes from the result dict, no traceback.
        err = f"delivery error: {result['error']} (target {t.where})"
        logger.error("Job '%s': %s", job["id"], err)
        # A sender's failure dict may follow a delivered (or partly delivered) payload: only the
        # contract's NONE (``gateway.platforms._shared.delivery_state``) makes a replay safe.
        from gateway.platforms._shared import NONE, PARTIAL, delivery_state
        state = delivery_state(result)
        t.standalone_in_flight = t.standalone_in_flight or state != NONE
        partial = state == PARTIAL
    if err is not None:
        target_errors.append(err)
        delivery_errors.extend(target_errors)
        # A partial split send: replies to the chunks that landed are framed as a past report too.
        record_cron_delivery(t.platform_name, t.chat_id, content.strip(), result or {})
        if t.standalone_in_flight:
            # The payload may be on screen (in full or in part); queueing it would let the
            # redelivery sweep post it twice. Possible loss over certain duplication: surface the
            # window loudly instead of queueing.
            logger.warning(
                "Job '%s': NOT queueing %s for post-reconnect redelivery — the standalone "
                "send may have delivered the payload; a replay could duplicate it",
                job["id"], t.where)
        else:
            # A satellite profile's worker has no platform token, so standalone cannot stand in
            # for a live adapter that is only waiting to reconnect: keep the payload for that adapter.
            _queue_for_live_reconnect(t, content, media_files, delivery_errors)
        # A partial send's head is on screen at this target, so the run did reach someone; so may
        # a send whose answer was lost (explicit ``uncertain``, or no result at all: timeout, raise).
        return partial or (t.standalone_in_flight and (result is None or result.get("delivery") == "uncertain"))
    # Standalone senders report per-file attachment failures in ``warnings`` while returning
    # success; surface them so a vanished attachment doesn't mark the run ok.
    for _w in (result.get("warnings") if isinstance(result, dict) else None) or []:
        msg = f"delivery warning: {_w} (target {t.where})"
        logger.error("Job '%s': %s", job["id"], msg)
        delivery_errors.append(msg)
    logger.info("Job '%s': delivered to %s:%s", job["id"], t.platform_name, t.chat_id)
    record_cron_delivery(t.platform_name, t.chat_id, content.strip(), result)  # replies to ANY chunk framed
    if _cron_fresh_session_enabled(job):
        if t.runtime_adapter is not None:
            _seed_cron_fresh_session(
                job, t.runtime_adapter, t.platform_name, t.chat_id, t.mirror_text,
                chat_name=(t.origin or {}).get("chat_name") or job.get("name"),
                scope_id=(t.origin or {}).get("scope_id"),
            )
        else:
            logger.warning(
                "Job '%s': fresh_session standalone delivery has no adapter for %s:%s — seed skipped",
                job.get("id", "?"), t.platform_name, t.chat_id)
        return
    # Thread seeding only happens on the live lane, so no thread_seeded gate applies here.
    _maybe_mirror_cron_delivery(
        job, t.platform_name, t.chat_id, t.mirror_text, thread_id=t.thread_id,
        user_id=t.origin_user_id,
        enabled=t.mirror_this_target)
    return True


def _prepare_target_delivery(
    job: dict, target: dict, *, adapters, loop, config, notify_delivery: bool, mirror_enabled: bool,
    mirror_text: str, delivery_errors: list,
) -> Optional[_TargetDelivery]:
    """Per-target prologue of ``_deliver_result``: origin/mirror/in_channel gates, transport
    resolution, continuable-thread open. None (error noted in ``delivery_errors``) if unservable."""
    from gateway.config import Platform
    platform_name = target["platform"]
    chat_id = target["chat_id"]
    thread_id = target.get("thread_id")
    fresh_session = _cron_fresh_session_enabled(job)

    # fresh_session + phone: unique chat_id so Threads + gateway session isolate from home DM.
    # Other platforms keep real chat_id (home/channel) so the push still lands; seed still
    # force_new with assistant role after send.
    if fresh_session and str(platform_name).lower() == "phone":
        chat_id = _fresh_session_chat_id(job)
        thread_id = None

    origin = _resolve_origin(job) or {}
    origin_thread = origin.get("thread_id")
    if origin_thread and not thread_id and not fresh_session:
        logger.warning(
            "Job '%s': origin has thread_id=%s but delivery target lost it (deliver=%s, target=%s)",
            job["id"], origin_thread, job.get("deliver", "local"), target)
    elif thread_id:
        logger.debug(
            "Job '%s': delivering to %s:%s thread_id=%s",
            job["id"], platform_name, chat_id, thread_id)

    # Mirror: origin, origin-less home fallback, user-written home, or explicit-target opt-in.
    # fresh_session never mirrors into an existing session.
    origin_target = _target_matches_origin(origin, platform_name, chat_id, thread_id)
    mirror_this_target = (
        False if fresh_session
        else (mirror_enabled and _target_mirror_eligible(
            job, target, global_mirror=mirror_enabled, origin_match=origin_target))
    )
    # Resolved for ANY origin match (not just mirror-enabled): the in_channel seed needs it too.
    origin_user_id = origin.get("user_id") if origin_target else None

    # DM shape for BOTH the flatten gate and seed chat_type (Slack DM ids start with "D").
    origin_chat_type = str(origin.get("chat_type") or "").lower()
    is_dm_target = (
        True if fresh_session else (
            origin_chat_type == "dm" or (
                not origin_chat_type and str(chat_id).startswith("D"))
        )
    )

    # in_channel gate shared by thread-flatten and flat seed — they MUST match or brief and
    # session land in different places. Origin qualifies unconditionally; others only when the
    # seed can create a resolvable session (_inchannel_seed_allowed).
    inchannel_continuable = (not fresh_session) and (
        origin_target or (
            mirror_this_target and _inchannel_seed_allowed(is_dm=is_dm_target, user_id=origin_user_id))
    )

    # Plugin platform names create dynamic members via Platform._missing_().
    try:
        platform = Platform(platform_name.lower())
    except (ValueError, KeyError):
        from gateway.outbound.targets import unknown_platform_error
        _note_target_error(job, unknown_platform_error(platform_name), delivery_errors)
        return None

    resolved, resolve_err = _resolve_target_transport(
        job, platform, platform_name, target, adapters, config)
    if resolved is None:
        _note_target_error(job, resolve_err, delivery_errors)
        return None
    transport, pconfig, runtime_adapter, target_adapters = resolved

    # Live send needs a RUNNING loop, not just an adapter. Computed ONCE so the in_channel
    # thread_id clear below stays in lockstep with the seed (standalone cannot seed flat).
    live_adapter_ready = (
        runtime_adapter is not None
        and loop is not None
        and getattr(loop, "is_running", lambda: False)()
    )

    # Continuable surface (D1/D2/D6) from platform config ``extra``; default "thread".
    # ``in_channel`` delivers FLAT so a plain channel reply continues via the shared session
    # ``(platform, chat_id, None)``. Unsupported adapters fail SAFE to thread.
    # fresh_session forces flat DM seed path (handled in _seed_live_delivery_sessions).
    in_channel_surface = (
        False if fresh_session
        else _resolve_cron_surface_mode(pconfig, platform_name) == "in_channel"
    )
    if (
        in_channel_surface
        and runtime_adapter is not None
        and not _inchannel_surface_supported(runtime_adapter, platform_name)
    ):
        logger.debug(
            "Job '%s': cron_continuable_surface=in_channel not supported on %s, using thread",
            job.get("id", "?"), platform_name)
        in_channel_surface = False
    if in_channel_surface and inchannel_continuable and live_adapter_ready:
        # Force flat (D2): an inherited thread_id would never match the flat seed (None). Gated
        # on `inchannel_continuable` (SAME gate as the seed) AND `live_adapter_ready` (fallback
        # never seeds). Stay AFTER mirror_this_target/origin_user_id (need ORIGINAL thread_id).
        thread_id = None

    # Thread-preferred continuable cron: open a DEDICATED thread; its session is seeded after a
    # successful send. DM-only platforms return None → mirror the origin DM. in_channel SKIPS
    # this: it posts flat and _seed_cron_channel_session CREATES the session.
    # fresh_session skips thread open — isolation is via unique phone chat_id / force_new seed.
    opened_thread_id: Optional[str] = None
    if (
        not fresh_session
        and mirror_this_target
        and not in_channel_surface
        and runtime_adapter is not None
        and loop is not None
        # Never override a target thread/topic unless the platform opted in AND it is the job's own
        # origin topic (#76548): an origin without a thread matches any thread as a wildcard, so a
        # topic the user named explicitly must not count as the origin's.
        and (not thread_id or (
            origin_target and _origin_thread_is(job, thread_id) and _fresh_thread_overrides_origin_topic(pconfig)))
    ):
        opened_thread_id = _open_continuable_cron_thread(
            job, runtime_adapter, chat_id, loop) or None
        if opened_thread_id:
            thread_id = opened_thread_id
    return _TargetDelivery(
        job=job, platform=platform, platform_name=platform_name, chat_id=chat_id,
        thread_id=thread_id, transport=transport, pconfig=pconfig, runtime_adapter=runtime_adapter,
        target_adapters=target_adapters, config=config, loop=loop, notify_delivery=notify_delivery,
        origin=origin, origin_target=origin_target, origin_user_id=origin_user_id,
        is_dm_target=is_dm_target, mirror_text=mirror_text, mirror_this_target=mirror_this_target,
        in_channel_surface=in_channel_surface, inchannel_continuable=inchannel_continuable,
        opened_thread_id=opened_thread_id, live_adapter_ready=live_adapter_ready)


def _unresolved_delivery_outcome(job: dict, for_failure: bool, skipped: list) -> Optional[str]:
    """``_deliver_result`` outcome when no target resolved: None (not a failure) for ``local`` and
    origin-less ``origin`` (CLI jobs never capture an origin — a spurious error every run), else
    an error string carrying ``skipped`` (destinations whose platform plugin is not loaded)."""
    deliver_value = _normalize_deliver_value(_delivery_lane_value(job, for_failure=for_failure))
    if deliver_value == "local":
        return None
    if deliver_value == "origin" and not skipped:
        logger.info(
            # deliver=origin with no resolvable origin and no configured home channels: treat as local
            # rather than reporting an error. CLI-created jobs never capture a {platform, chat_id} origin,
            # so failing here would make every CLI `deliver=origin` (or auto-detect) job emit a spurious "no
            # delivery target resolved" error on every run (#43014). The output is still persisted in
            # last_output for `cron list`/resume.
            "Job '%s': deliver=origin but no origin or home channels — "
            "skipping delivery (output saved in last_output)",
            job.get("name", job.get("id", "?")))
        return None
    msg = "; ".join([f"no delivery target resolved for deliver={deliver_value}", *skipped])
    logger.warning("Job '%s': %s", job["id"], msg)
    return msg


def _should_wrap_cron_response(job: dict, user_cfg: Any) -> bool:
    """Whether to wrap delivered output in the cron header/footer. A bool per-job
    ``wrap_response`` overrides the global ``cron.wrap_response`` (read from the active
    profile); an unreadable or malformed config falls back to the default (wrap)."""
    if isinstance(job.get("wrap_response"), bool):
        return job["wrap_response"]
    cron_cfg = user_cfg.get("cron") if isinstance(user_cfg, dict) else None
    if not isinstance(cron_cfg, dict):
        return True
    # Truthiness, as the inline check this replaces used; YAML yields real bools here.
    return bool(cron_cfg.get("wrap_response", True))


def _deliver_result(
    job: dict, content: str, adapters=None, loop=None, *, for_failure: bool = False
) -> Optional[str]:
    """Deliver job output to the configured target(s). With ``adapters``/``loop`` (gateway
    running) the live adapter is tried first (E2EE rooms can't use the standalone HTTP path), then
    standalone fallback. ``for_failure=True`` routes failure-category notices through the job's
    ``failure_deliver`` override when present (NS-788). Returns None on success, else an error."""
    job.pop("_bot_chat_delivery_receipts", None)
    job.pop("_notification_all_targets_suppressed", None)
    skipped: list = []
    targets = _resolve_delivery_targets(job, for_failure=for_failure, skipped=skipped)
    if not targets:
        job["_delivery_reached_none"] = (
            outcome := _unresolved_delivery_outcome(job, for_failure, skipped)) is not None
        _record_delivery_verification(job, [])
        return outcome

    # Restart-safe workers have no live gateway adapters: hand the send back through a durable
    # queue so the current or replacement gateway performs it with relay/E2EE parity. The execution
    # id is the idempotency key (the queue never retries an uncertain claimed send). Match on THIS
    # job's own attempt: a worker's script may dispatch another job in-process (`hermes cron run`),
    # and that nested delivery must not be keyed under the outer execution id.
    external_execution = os.environ.get("_HERMES_CRON_EXTERNAL_WORKER", "")
    if (external_execution and adapters is None
            and external_execution == str(job.get("execution_id") or "")
            and any(target["platform"] not in (BOT_CHAT_PLATFORM, ROOM_PLATFORM, _inbox.INBOX_PLATFORM) for target in targets)):
        from cron.delivery_queue import enqueue_and_wait, get_status
        _record_delivery_verification(job, [])
        error = enqueue_and_wait(external_execution, job, content, for_failure=for_failure)
        delivery_status = get_status(external_execution)
        if delivery_status and delivery_status["status"] == "suppressed":
            job["_notification_all_targets_suppressed"] = True
        from cron.jobs import get_job
        refreshed = get_job(job["id"]) or {}
        job["last_delivery_queued"] = refreshed.get("last_delivery_queued")
        return error

    from gateway.config import load_gateway_config

    # user_cfg is loaded either way: the wrap decision and the delivery settings below reuse it.
    user_cfg = None
    with contextlib.suppress(Exception):
        user_cfg = _sched.load_config()
    wrap_response = _should_wrap_cron_response(job, user_cfg)
    # Mark live sends FINAL so the platform pushes them (Telegram "important" mode mutes otherwise).
    notify_delivery = _cron_delivery_notify_enabled(user_cfg)
    # Targets acked with NO evidence (bare SendResult(success=True) — Slack/Matrix/Mattermost);
    # persisted as ``last_delivery_unverified`` so `hermes cron list` shows it.
    unverified_targets: list = []
    if wrap_response:
        task_name = job.get("name", job["id"])
        delivery_content = (
            f"Cronjob Response: {task_name}\n"
            f"(job_id: {job.get('id', '')})\n"
            f"-------------\n\n"
            f"{content}\n\n"
            "To stop or manage this job, send me a new message "
            f"(e.g. \"stop reminder {task_name}\")."
        )
    else:
        delivery_content = content

    from gateway.platforms.base import BasePlatformAdapter
    # Bridge media-policy config into the env vars the path validator reads. The gateway does this
    # at boot; standalone runs (`hermes cron run`) did not, silently dropping files. Idempotent.
    from gateway.media_policy import apply_media_policy_env
    apply_media_policy_env(user_cfg)
    media_files, cleaned_delivery_content = BasePlatformAdapter.extract_media(delivery_content)
    # Redact at this single chokepoint, BEFORE the live-adapter / standalone send lanes below.
    # Shell-job stdout/stderr is already redacted where it is captured, but an LLM cron job's
    # response text reaches delivery unscanned — so a job that surfaced a credential (echoed a
    # failing curl with an API key, summarised a config file) sent it verbatim to the chat.
    cleaned_delivery_content = _redact_cron_payload(cleaned_delivery_content, "delivery content")
    requested_media = len(media_files)
    media_files = BasePlatformAdapter.filter_media_delivery_paths(media_files)
    # Policy-dropped attachments will never be sent on ANY lane — record them in run status.
    _policy_dropped = requested_media - len(media_files)
    policy_drop_errors = [
        f"{_policy_dropped} media attachment(s) dropped by media path "
        "policy (missing file, denied prefix, or strict-mode miss); "
        "see gateway.strict / media_delivery_allow_dirs in config.yaml"
    ] if _policy_dropped > 0 else []

    # Resolve the mirror gate ONCE (default off): successful deliveries are appended to the target
    # chat's session transcript. Mirror the CLEAN, unwrapped output (not the header/footer).
    try:
        mirror_enabled = _cron_mirror_delivery_enabled(job, user_cfg)
    except Exception:
        mirror_enabled = False
    # Independent of the mirror knob: continuable surfaces (in_channel) must seed even when
    # attach_to_session=false and cron.mirror_delivery=false, else the seed gets "" and fails.
    _, mirror_text = BasePlatformAdapter.extract_media(content)
    # Derived from the raw `content`, so it does NOT inherit the redaction above. Without this,
    # enabling the mirror writes an unredacted credential into the session transcript even though
    # the chat message itself was clean — and a transcript outlives the message.
    mirror_text = _redact_cron_payload((mirror_text or "").strip(), "mirror payload")

    try:
        config = load_gateway_config()
    except Exception as e:
        msg = f"failed to load gateway config: {e}"
        logger.error("Job '%s': %s", job["id"], msg)
        return msg

    for error in skipped:
        logger.warning("Job '%s': %s", job["id"], error)
    delivery_errors = list(skipped)
    reached = 0  # targets that received the text (bot chat / room / local count when error-free)
    suppressed_targets = 0  # local: `job` is snapshotted into durable deferred records mid-loop
    for target in targets:
        # A failure notice for a platform that hides warning notifications is a suppressed
        # disposition, not a send; requested (non-failure) results are never gated.
        from gateway.warning_notifications import warning_notifications_enabled
        if (for_failure and target["platform"] != BOT_CHAT_PLATFORM
                and not warning_notifications_enabled(target["platform"], user_cfg)):
            suppressed_targets += 1
            continue
        # Bot Chat owns admission; never concurrently resume a live owner's transcript.
        if target["platform"] == BOT_CHAT_PLATFORM:
            bot_chat_error = _deliver_to_bot_chat(job, content, target["chat_id"], for_failure=for_failure)
            suppressed_targets += job.pop("_notification_all_targets_suppressed", False)
            receipt = None
            if bot_chat_error:
                receipt_target = f"bot-chat:{target['chat_id'] or '(own)'}"
                receipt = job.get("_bot_chat_delivery_receipts", {}).get(receipt_target)
                if not receipt or receipt["status"] not in ("queued", "claimed"):
                    delivery_errors.append(bot_chat_error)
                if receipt and receipt["status"] == "ambiguous":
                    unverified_targets.append(bot_chat_error)
            # A queued, claimed or ambiguous send may still arrive; anything else reached nobody.
            reached += not bot_chat_error or bool(receipt and receipt["status"] in ("queued", "claimed", "ambiguous"))
            continue
        if target["platform"] in (ROOM_PLATFORM, _inbox.INBOX_PLATFORM):  # local stores, no adapter
            store_error = (deliver_to_room(job, content, target["chat_id"], for_failure=for_failure)
                           if target["platform"] == ROOM_PLATFORM else _inbox.file_run(job, mirror_text))
            delivery_errors.extend([store_error] if store_error else [])
            reached += not store_error
            continue
        if target["platform"] == "local":
            from gateway.session_cron import deliver_to_local_chat
            from hermes_constants import get_hermes_home
            local_error = deliver_to_local_chat(get_hermes_home(), target["chat_id"],
                                                cleaned_delivery_content, diagnostic=for_failure)
            delivery_errors.extend([local_error] if local_error else [])
            reached += not local_error
            continue

        t = _prepare_target_delivery(
            job, target, adapters=adapters, loop=loop, config=config,
            notify_delivery=notify_delivery,
            mirror_enabled=mirror_enabled, mirror_text=mirror_text, delivery_errors=delivery_errors)
        if t is None:
            continue
        t.force_document = "[[as_document]]" in content  # the job output, never the wrapped job name
        target_errors: list = []
        delivered = t.live_adapter_ready and _deliver_via_live_adapter(
            t, cleaned_delivery_content, media_files,
            target_errors=target_errors, delivery_errors=delivery_errors,
            unverified_targets=unverified_targets,
        )
        reached += bool(delivered or _deliver_standalone(t, cleaned_delivery_content, media_files, target_errors, delivery_errors))

    # Filter-time drops apply to every target; report them once. A run whose every target was
    # suppressed sent nothing, so there is no drop to report.
    if suppressed_targets == len(targets):
        job["_notification_all_targets_suppressed"] = True
    else:
        delivery_errors.extend(policy_drop_errors)
    job["_delivery_reached_none"] = bool(delivery_errors) and not reached
    _record_delivery_verification(job, unverified_targets)
    return "; ".join(delivery_errors) if delivery_errors else None


# Late-bound origin namespace (see module docstring). Imported LAST so this module is fully
# populated before ``scheduler`` re-exports from it.
from cron import scheduler as _sched
from cron.scheduler_delivery_room import (
    ROOM_PLATFORM, deliver_to_room, parse_room_deliver_token, resolve_room_target)
from cron import scheduler_delivery_origin as _origin
from cron.scheduler_delivery_media import _send_media_via_adapter
from cron import scheduler_preflight as _preflight
from cron import scheduler_script as _script
from cron.scheduler_delivery_standalone import (
    _queue_for_live_reconnect, _standalone_send)
from cron import scheduler_delivery_unloaded as _unloaded
