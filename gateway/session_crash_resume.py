"""A turn a process death cut short resumes on the next boot, unattended (Teknium ruling).

A crash, reboot or SIGKILL leaves the turn's admission ``started``; boot recovery fences it
``unknown``. A SIGTERM whose drain cap interrupted the turn leaves it ``started`` too
(``left_for_boot_resume``), so both reach the same place. ``resume_recovered_lost_turns`` then
queues each fresh one again in its own FIFO place, ahead of anything a person queued behind it,
for local (Desktop/TUI/CLI) and messaging sessions and automation wakes alike. Its execution is
NOT a replay of the dead request: ``crash_resume_scope`` makes the turn runner hand the model the
gateway's existing recovery note (tools may already have run; inspect state before redoing).

Switched per profile by ``gateway.auto_resume_interrupted`` (``auto_resume_interrupted``: the
owning profile's config.yaml, else the launch profile's, else the default), which also gates the
legacy ``resume_pending`` synthetic resume. Bounded by ``desktop.auto_continue`` (``enabled``,
``freshness_minutes``, ``max_attempts``), the knob the Desktop's attach-time auto-continue already
reads: one resume per interruption, and a turn that dies again on every boot stops after
``max_attempts`` resumes. A user's Stop settles the turn and is never resumed; cron keeps its own
fire semantics, a Kanban card its dispatcher's.
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

logger = logging.getLogger(__name__)

_crash_resume: ContextVar[dict | None] = ContextVar('crash_resume', default=None)
_FRESHNESS_MINUTES_DEFAULT = 15
_MAX_ATTEMPTS_DEFAULT = 2


def _configured_auto_resume(home) -> bool | None:
    """*home*'s own ``gateway.auto_resume_interrupted``; None when its config.yaml does not set it.
    Raises when that config.yaml is unreadable (fail_closed: never the last-good copy or a default)."""
    from hermes_cli.config_effective import load_user_config_effective
    from utils import is_truthy_value
    loaded = load_user_config_effective(Path(home) / 'config.yaml', fail_closed=True, backup=False)
    section = loaded.get('gateway') if isinstance(loaded, dict) else None
    value = section.get('auto_resume_interrupted') if isinstance(section, dict) else None
    return None if value is None else is_truthy_value(value, default=True)


def auto_resume_interrupted(profile_dir=None) -> bool:
    """Whether boot may resume a restart-interrupted turn of the profile at *profile_dir* (None: the
    launch profile) unattended: that profile's ``gateway.auto_resume_interrupted``, else the launch
    profile's, else the shipped default. An unreadable config.yaml on that chain reads as off."""
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from hermes_constants import get_routing_process_hermes_home, hermes_home_key
    launch = get_routing_process_hermes_home()
    chain = [launch] if profile_dir is None or hermes_home_key(profile_dir) == hermes_home_key(launch) else [
        Path(profile_dir), launch]
    for home in chain:
        try:
            value = _configured_auto_resume(home)
        except Exception:  # health: allow BLE001 -- one profile's bad config must not abort boot recovery
            logger.warning('Unreadable config.yaml in %s: interrupted turns are not auto-resumed', home,
                           exc_info=True)
            return False
        if value is not None:
            return value
    return bool(DEFAULT_CONFIG['gateway']['auto_resume_interrupted'])


def session_profile_home(runner, source):
    """The home whose config governs *source*'s session: its pinned identity's runtime home, else its named
    (or routed) profile's directory; None for the launch profile. Served-ness is not checked here: delivery
    refuses an unserved profile on its own, and a missing directory has no config, so it falls to launch."""
    from gateway.session_identity import identity_of
    from hermes_cli.profiles import get_profile_dir
    identity = identity_of(source)
    if identity is not None:
        return identity.runtime_home
    name = (getattr(source, 'profile', None) or '').strip() or runner._profile_name_for_source(source)
    return get_profile_dir(name) if name else None


def auto_resume_interrupted_for_source(runner, source) -> bool:
    """``auto_resume_interrupted`` for the profile owning *source*'s session; an owner that cannot be
    resolved reads as off (fail safe: the session waits for its person, as with the toggle off)."""
    try:
        home = session_profile_home(runner, source)
    except Exception:  # health: allow BLE001 -- a bad route must not abort the boot resume pass
        logger.warning('Skipping auto-resume of %s/%s: owning profile unresolved',
                       getattr(source, 'platform', '?'), getattr(source, 'chat_id', '?'), exc_info=True)
        return False
    return auto_resume_interrupted(home)


def recovery_note_template(profile_dir=None) -> str | None:
    """The custom recovery note (``gateway.resume_recovery_note``) of the profile at *profile_dir* (None:
    the launch profile): that profile's own key, else the launch profile's; None = the built-in note. A
    set but empty, blank or non-string value, or an unreadable config.yaml on that chain, is the built-in note."""
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_constants import get_routing_process_hermes_home, hermes_home_key
    launch = get_routing_process_hermes_home()
    chain = [launch] if profile_dir is None or hermes_home_key(profile_dir) == hermes_home_key(launch) else [
        Path(profile_dir), launch]
    for home in chain:
        try:
            loaded = load_user_config_effective(Path(home) / 'config.yaml', fail_closed=True, backup=False)
        except Exception:  # health: allow BLE001 -- a bad config must not abort the resumed turn
            logger.warning('Unreadable config.yaml in %s: the built-in recovery note is used', home, exc_info=True)
            return None
        section = loaded.get('gateway') if isinstance(loaded, dict) else None
        value = section.get('resume_recovery_note') if isinstance(section, dict) else None
        if value is not None:
            return value if isinstance(value, str) and value.strip() else None
    return None


def recovery_note_template_for_source(runner, source) -> str | None:
    """``recovery_note_template`` for the profile owning *source*'s session (``session_profile_home``, the
    owner the resume switch reads); an owner that cannot be resolved gets the built-in note."""
    try:
        home = session_profile_home(runner, source)
    except Exception:  # health: allow BLE001 -- an unresolved owner must not abort the resumed turn
        logger.debug('Recovery note owner unresolved; the built-in note is used', exc_info=True)
        return None
    return recovery_note_template(home)


def recovery_note_template_for_authority(authority) -> str | None:
    """``recovery_note_template`` for the authority's own profile (the store boot resume requeued from)."""
    from gateway.session_persistence import authority_persistence
    try:
        home = authority_persistence(authority).scope.profile_dir
    except Exception:  # health: allow BLE001 -- an unresolved owner must not abort the resumed turn
        logger.debug('Recovery note owner unresolved; the built-in note is used', exc_info=True)
        return None
    return recovery_note_template(home)


def auto_continue_settings(profile_dir) -> tuple[bool, float, int]:
    """``(enabled, freshness window in seconds, max attempts)`` from the profile's ``desktop.auto_continue``;
    ``enabled`` also needs that profile's ``gateway.auto_resume_interrupted`` (``auto_resume_interrupted``)."""
    from hermes_cli.config_effective import load_user_config_effective
    from utils import is_truthy_value
    try:
        # fail_closed: a broken file must read as "don't resume", never as the last-good or the default.
        loaded = load_user_config_effective(profile_dir / 'config.yaml', fail_closed=True)
    except Exception:  # health: allow BLE001 -- one profile's bad config must not abort boot recovery
        logger.warning('Unreadable config.yaml in %s: lost turns are not resumed this boot', profile_dir,
                       exc_info=True)
        return False, 0.0, 0
    desktop = loaded.get('desktop') if isinstance(loaded, dict) else None
    cfg = desktop.get('auto_continue') if isinstance(desktop, dict) else None
    cfg = cfg if isinstance(cfg, dict) else {}
    try:
        minutes = float(cfg.get('freshness_minutes', _FRESHNESS_MINUTES_DEFAULT))
    except (TypeError, ValueError):
        minutes = float(_FRESHNESS_MINUTES_DEFAULT)
    try:
        attempts = max(0, int(cfg.get('max_attempts', _MAX_ATTEMPTS_DEFAULT)))
    except (TypeError, ValueError):
        attempts = _MAX_ATTEMPTS_DEFAULT
    enabled = is_truthy_value(cfg.get('enabled'), default=True) and auto_resume_interrupted(profile_dir)
    return enabled, max(0.0, minutes) * 60.0, attempts


def resume_recovered_lost_turns(store, epoch) -> list[str]:
    """Boot recovery, right after ``admissions.recover`` fenced lost turns ``unknown``: requeue the
    resumable ones before the unattended settle and the person's-turn pause see them. Synchronous;
    runs off the owner loop. *store* is the profile's storage interface handle."""
    from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
    enabled, window, max_attempts = auto_continue_settings(store.scope.profile_dir)
    if not enabled or max_attempts <= 0:
        return []
    resumed = store.admissions.resume_lost(epoch=epoch, cutoff=time.time() - window, max_attempts=max_attempts,
                                           skip_principals=(CRON_PRINCIPAL_ID,), skip_sessions=closed_by_a_person(store),
                                           skip_admissions=declined_by_a_person(store))
    for admission_id in resumed:
        logger.info('Turn %s lost when the gateway stopped is queued to resume (profile=%s)',
                    admission_id, store.scope.hermes_home_key)
    return resumed


#: ``state_meta`` key per session: the admission its person last stopped. Written (and committed) before
#: the Stop is acknowledged, so a crash between the acknowledgement and the turn's settlement never
#: resumes a turn its person stopped. One key per session, overwritten by the next Stop.
_DECLINED_PREFIX = 'crash_resume_declined:'


async def record_user_stop(authority, ref, generation) -> None:
    """Durably decline the boot resume of the turn a person is stopping (generation-fenced: only the
    claim at ``generation``). A shutdown's own interrupt never calls this, so it stays resumable."""
    import asyncio

    from gateway.session_persistence import authority_persistence
    live = authority.sessions.get(ref.session_id)
    execution = getattr(getattr(live, 'event_stream', None), 'execution', None) or {}
    admission_id = execution.get('admission_id')
    if not admission_id or execution.get('execution_generation') != generation:
        return
    await asyncio.to_thread(authority_persistence(authority).state_meta.set,
                            _DECLINED_PREFIX + ref.session_id, admission_id)


def declined_by_a_person(store) -> tuple[str, ...]:
    """Admissions whose person stopped them (``record_user_stop``)."""
    return tuple(entry.value for entry in store.state_meta.list_prefix(_DECLINED_PREFIX))


def closed_by_a_person(store) -> tuple[str, ...]:
    """Sessions whose last viewer closed them (a stored close nobody's crash caused: ``/new``, a CLI or
    Desktop close). That close is the person's decision on the lost turn: it settles interrupted when
    the close runs, never resumed. A close a dead socket or the previous boot left stays resumable."""
    from gateway.session_viewer_close import ORPHAN_REASONS, _PendingClose
    return tuple(sid for sid, record in store.runtime.viewer_closes()
                 if _PendingClose.from_record(record).reason not in ORPHAN_REASONS)


def turn_ids(admission_id, payload) -> frozenset[str]:
    """The ids the turn's own user row is stored under (its ``message_id``): the admission id an
    authority turn persists, the platform's inbound id a native turn persists, or the producer
    identity a local automation turn persists (``restore_local_automation``'s ``message_id``)."""
    event = ((payload or {}).get('native_text_v1') or {}).get('event') or {}
    automation = ((payload or {}).get('local_automation_v1') or {}).get('identity')
    return frozenset(str(i) for i in (admission_id, event.get('message_id'), automation) if i)


def own_turn_suffix(history, ids) -> list:
    """The stored rows of this turn by its identity: its user row and everything after it, ``[]``
    when the turn's request never reached the transcript. Never a text match."""
    for index, message in enumerate(history or ()):
        if message.get('role') == 'user' and str(message.get('message_id') or '') in ids:
            return list(history[index:])
    return []


@contextmanager
def crash_resume_scope(payload, admission_id=None):
    """Bind the executing admission's ``crash_resume_v1`` marker (None for an ordinary turn) with its
    turn identity."""
    marker = payload.get('crash_resume_v1') if isinstance(payload, dict) else None
    bound = dict(marker, turn_ids=turn_ids(admission_id, payload)) if isinstance(marker, dict) else None
    token = _crash_resume.set(bound)
    try:
        yield
    finally:
        _crash_resume.reset(token)


def crash_resume_active() -> bool:
    """True while the executing turn is a resume of a turn a process death cut short."""
    return _crash_resume.get() is not None


def with_durable_turn(history, transcript) -> list:
    """A caller-supplied history (headerless Chat Completions) plus this turn's own stored rows: the
    request and the tool progress its dead attempt persisted, which the caller's frozen copy cannot
    hold. Unchanged outside a resume, or when the caller already carries those rows."""
    bound = _crash_resume.get()
    suffix = own_turn_suffix(transcript, bound['turn_ids']) if bound else []
    carried = {m.get('message_id') for m in history or () if m.get('message_id')}
    return list(history or ()) + [m for m in suffix if not (m.get('message_id') and m.get('message_id') in carried)]


def resumed_request_stored(history) -> bool:
    """Whether the resumed turn's own request row is in the history the model gets (by identity)."""
    bound = _crash_resume.get() or {}
    return bool(own_turn_suffix(history, bound.get('turn_ids') or frozenset()))


#: The persisted user row of a resumed turn that adds nothing the person typed: every surface renders
#: it as a quiet "resumed" notice (Desktop timeline, CLI recap), never as a user bubble. The same kind
#: the Desktop reconnect auto-continue stamps on its own note (``tui_gateway.session_auto_continue``).
RESUMED_DISPLAY_KIND = 'auto_continue'


def crash_resume_message(reason, original, *, interactive, history, stored=None,
                         template=None, shown=None) -> tuple[str, str, str | None]:
    """``(model message, persisted user row, its display kind)`` for a resumed turn: main's recovery
    note (the one the messaging auto-resume sends). The lost request already sits in the transcript
    when the dead turn got that far: the stored row is the note, typed as a resume notice. Otherwise
    the note quotes the request so the resume never answers nothing, and the stored row is the
    request the person typed (a normal user row, shown once). ``stored``: whether that row is in
    ``history`` (by turn identity, ``resumed_request_stored``); defaults to the in-process binding.
    ``template``: the owning profile's ``gateway.resume_recovery_note`` (None: the built-in note). ``shown``: the
    replay the model gets when ``history`` is the unrepaired transcript (``build_resume_recovery_note``)."""
    from gateway.run import build_resume_recovery_note
    note = build_resume_recovery_note(reason or 'restart_interrupted', '', interactive=interactive, history=history,
                                      shown=shown, template=template)
    text = original.strip() if isinstance(original, str) else ''
    if stored is None:
        stored = resumed_request_stored(history)
    if text and not stored:
        return f'{note}\n\nThe interrupted request was:\n\n{text}', original, None
    return note, note, RESUMED_DISPLAY_KIND


def left_for_boot_resume(authority, row, captured) -> bool:
    """A turn the gateway's own shutdown interrupted (never a user's Stop: the cause is the one the
    turn recorded) stays ``started`` instead of settling, so the next boot resumes it exactly as it
    resumes a turn a crash left behind. Cron and Kanban rows settle as before."""
    from gateway.run import _INTERRUPT_REASON_GATEWAY_RESTART, _INTERRUPT_REASON_GATEWAY_SHUTDOWN
    from gateway.session_persistence import authority_persistence
    from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
    result = (captured or {}).get('result') or {}
    if result.get('interrupt_message') not in (_INTERRUPT_REASON_GATEWAY_RESTART, _INTERRUPT_REASON_GATEWAY_SHUTDOWN):
        return False
    if row.get('principal_id') == CRON_PRINCIPAL_ID or 'kanban_card_v1' in (row.get('payload') or {}):
        return False
    try:
        enabled, _window, max_attempts = auto_continue_settings(authority_persistence(authority).scope.profile_dir)
    except Exception:
        logger.debug('auto-continue settings unreadable; settling turn %s', row.get('admission_id'), exc_info=True)
        return False
    if not enabled or max_attempts <= 0:
        return False
    logger.info('Turn %s interrupted by the gateway stopping is left for the next boot to resume', row['admission_id'])
    return True
