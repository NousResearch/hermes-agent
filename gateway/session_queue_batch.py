"""Compile the authorized FIFO prefix at a turn boundary, never when a viewer edits the queue.

Only the execution copy changes. Each receipt retains its input, fingerprint and queue position
until the store claims the exact prefix together. Independent executions (commands, hosted tasks,
API requests, etc.) and changes of sender or reply destination are FIFO boundaries.
"""
import asyncio
from copy import deepcopy

from gateway import session_queue_hold
from gateway.config import Platform
from gateway.session_completion_notes import _NOTED_PRODUCERS, _producer
from gateway.session_operator import check_local_input, is_viewer_input
from gateway.session_private_reply import asked_privately, result_asker
from gateway.session_viewer_close import watched
from persistence.core.errors import AuthorityRefusal
from session_rules.automation import automation_descriptor


def _viewer_key(row):
    payload = row['payload']
    display = payload.get('display_v1') or {}
    # A quote reply owns its display metadata: batching it as a follower would drop the
    # reply_to, and batching a follower onto it would misattribute the quoted message.
    if (not is_viewer_input(row) or payload.get('finite') or payload.get('unattended')
            or payload.get('hermes_launched') or 'kanban_card_v1' in payload
            or payload['text'].lstrip().startswith('/') or display.get('kind')
            or display.get('reply_to')):
        return None
    cli = payload.get('cli_turn_v1', {})
    if 'model_override' in cli or cli.get('observe_computer'):
        return None
    return (row['principal_id'], payload.get('local_operator_v1'), payload.get('surface_v1'),
            cli.get('turn_author'), cli.get('clarify_batch'))


def _native_key(live, row, authority):
    native = row['payload'].get('native_text_v1', {})
    if (not native or 'webhook_delivery' in native or 'media' in native or 'message_type' in native
            or row['payload']['text'].lstrip().startswith('/')):
        return None
    # Most messaging adapters anchor delivery (including status updates) on the
    # trigger id. Only group text sharing the actual destination, e.g. a forum topic.
    from types import SimpleNamespace
    from gateway.platforms.base import _reply_anchor_for_event
    anchor = _reply_anchor_for_event(SimpleNamespace(source=live.source, **native['event']))
    context = {k: v for k, v in native.items() if k not in ('timestamp', 'event')}
    event = {k: v for k, v in native['event'].items() if k not in ('message_id', 'platform_update_id')}
    # Rows an earlier version queued carry no private mark, so the verdict is part of the key as well.
    private = asked_privately(authority.runner._adapter_for_source(live.source), row['payload'])
    return row['principal_id'], anchor, context, event, private


def _kind(live, row, authority):
    descriptor = automation_descriptor(row['payload'])
    if descriptor:
        if _producer(descriptor['identity']) not in _NOTED_PRODUCERS:
            return None
        # A transcript-only note has no turn to batch. Keep its own identity and never
        # let an unrelated process exit turn a watch notice into an unattended wake.
        if (live.source.platform == Platform.LOCAL and not watched(live)
                and not (descriptor.get('resumes_parent') or descriptor.get('wakes_parent'))):
            return None
        return 'result', (row['principal_id'], descriptor.get('turn_author'), result_asker(row['payload']),
                          row['payload'].get('native_text_v1', {}).get('source'))
    key = _viewer_key(row) if live.source.platform == Platform.LOCAL else _native_key(live, row, authority)
    return ('prompt', key) if key is not None else None


async def _validate(authority, ref, live, row):
    if 'native_text_v1' in row['payload']:
        from gateway.session_envelope import check_native_route
        await check_native_route(authority.runner, row['payload'], authority.physical_target(ref), live.source,
                                 authority.runner._adapter_for_source(live.source))
    elif 'local_automation_v1' in row['payload']:
        from gateway.session_automation import check_local_automation
        check_local_automation(authority, ref, row)
    else:
        check_local_input(authority, ref, row)


async def ready_batch(authority, ref, live, pending):
    """Preflight every follower. A refusal is the follower's, never the head's."""
    queued = [r for r in pending if r['status'] == 'queued']
    # The priority head may be anywhere in sequence order. It runs alone, never with the waiting FIFO.
    if any(row.get('intent') == 'redirect' for row in queued):
        return []
    if len(queued) < 2 or live.source.platform == Platform.API_SERVER:
        return []
    keys, batch = {}, []
    size = 0
    for row in queued:
        kind = _kind(live, row, authority)
        if not kind or session_queue_hold.is_held(live, row['request_id']):
            break
        name, key = kind
        if name not in keys and keys:
            # A native reply needs its own delivery envelope. Closing a chat also
            # makes results notes; a disconnected viewer alone does not.
            from gateway.session_completion_notes import _closed_by_user
            if live.source.platform != Platform.LOCAL or (not watched(live) and _closed_by_user(authority, ref.session_id)):
                break
        if keys.setdefault(name, key) != key:
            break
        try:
            if batch:
                await _validate(authority, ref, live, row)
            if media := row['payload'].get('attachments_v1'):
                from gateway.session_ingress_media import validate_media_batch_size
                size += sum(item['size'] for item in media['media'])
                validate_media_batch_size([size])
        except AuthorityRefusal:
            break
        batch.append(row)
    return batch if len(batch) > 1 else []


def _attachment_notes(rows):
    """Keep captions tied to the original image positions when pooling multiple human prompts."""
    prompts = [i for i, row in enumerate(rows) if not automation_descriptor(row['payload'])]
    if len(prompts) < 2:
        return {}
    notes = {}
    first = 1
    for i in prompts:
        media = rows[i]['payload'].get('attachments_v1', {}).get('media_types', [])
        # Non-image fallback notes can arrive in reverse order. Never number those batches.
        if any(not mime.startswith('image/') for mime in media):
            return {}
        if media:
            names = ', '.join(f'image {n}' for n in range(first, first + len(media)))
            notes[i] = f'[Attached to this message: {names}]'
            first += len(media)
    return notes


def _join(rows, *, api=False):
    mixed = len({bool(automation_descriptor(r['payload'])) for r in rows}) > 1
    notes = _attachment_notes(rows)
    parts = []
    for i, row in enumerate(rows):
        payload = row['payload']
        text = payload.get('cli_turn_v1', {}).get('api_text', payload['text']) if api else payload['text']
        if mixed:
            label = 'Internal notification, not user input' if automation_descriptor(payload) else 'User message'
            text = f'[{label}]\n{text}'
        parts.append(f'{text}\n{notes[i]}' if i in notes else text)
    return '\n\n'.join(parts)


def claimed_goal_reply(row) -> tuple[tuple[int, str], ...]:
    """Keep a singleton's receipt too. A missing batch projection is never human evidence."""
    if 'goal_reply' in row:
        return row['goal_reply']
    if row.get('batch_ids') or 'seq' not in row:
        return ()
    return ((row['seq'], row['payload']['text']),)


def compile_claim(claim, batch):
    if not claim or not batch:
        return claim
    prompts = [r for r in batch if not automation_descriptor(r['payload'])]
    payload = deepcopy((prompts or batch)[0]['payload'])
    payload['text'] = _join(batch)
    if prompts:
        if any('api_text' in r['payload'].get('cli_turn_v1', {}) for r in prompts):
            payload.setdefault('cli_turn_v1', {})['api_text'] = _join(batch, api=True)
        attachments = [r['payload']['attachments_v1'] for r in prompts if 'attachments_v1' in r['payload']]
        if attachments:
            payload['attachments_v1'] = {key: [part for item in attachments for part in item[key]]
                                         for key in ('media', 'media_types')}
    else:
        descriptors = [automation_descriptor(r['payload']) for r in batch]
        merged = automation_descriptor(payload)
        merged['identities'] = sorted({i for d in descriptors for i in d.get('identities', [d['identity']])})
        if 'display_kind' in merged:
            merged['display_text'] = f"{len(merged['identities'])} background results"
        if any(d.get('notification_category') != 'diagnostic' for d in descriptors):
            merged.pop('notification_category', None)
        from session_rules.display_kinds import NOTICE_PRODUCERS, identity_producer
        if not all(d.get('presentation', 'notice' if identity_producer(d['identity']) in NOTICE_PRODUCERS
                         else 'user') == 'notice' for d in descriptors):
            merged['presentation'] = 'user'  # one person's words in the batch: it paints as theirs
        if not all(d.get('work_succeeded') for d in descriptors):
            merged.pop('work_succeeded', None)  # one failure in the batch: its answer is shown
        for flag in ('resumes_parent', 'wakes_parent'):
            if any(d.get(flag) for d in descriptors):
                merged[flag] = True
        # An independently resumable success must not inherit a failed sibling's wake limit.
        if any(d.get('resumes_parent') and not d.get('wakes_parent') for d in descriptors):
            merged.pop('wakes_parent', None)
    return dict(claim, payload=payload, batch_ids=tuple(r['admission_id'] for r in batch[1:]),
                goal_reply=tuple((r['seq'], r['payload']['text']) for r in prompts),
                submission_ids=[r['request_id'] for r in prompts if is_viewer_input(r)])


async def unknown_group(store, ref, admission_id, generation):
    """A sibling's Discard addresses the same execution (including its head's captured reply)."""
    records = await store.aio.admissions.list(session_id=ref.session_id)
    members = [r for r in records if r.status == 'unknown' and r.generation == generation]
    requested = next((r for r in members if r.admission_id == admission_id), None)
    if requested is None:
        return []  # leave the original verb to refuse the stale id/generation
    return [r for r in members if r.owner_epoch == requested.owner_epoch]


def _refresh_resumes(authority, store, ref, rows):
    """Rebuild only the execution copy, before combining it with unrelated viewer input."""
    from pathlib import Path
    from gateway.run import _profile_runtime_scope
    from gateway.session_ancillary import physical_target
    from hermes_cli.goal_command import refresh_resume
    from hermes_cli.goals import GoalManager

    with _profile_runtime_scope(Path(authority.profile_id), hydrate_secrets=False):
        mgr = GoalManager(store.lineage.tip(physical_target(authority, ref)))
        for row in rows:
            payload = row['payload']
            cli = payload.get('cli_turn_v1', {})
            if not (token := cli.pop('goal_resume', None)):
                continue
            original = payload['text']
            resolved = refresh_resume(mgr, original, token, media=bool(payload.get('attachments_v1')))
            if resolved is None:
                return row['admission_id']
            payload['text'] = resolved
            if (api := cli.get('api_text')) and api.startswith(original):
                cli['api_text'] = resolved + api[len(original):]
    return compile_claim(rows[0], rows if len(rows) > 1 else [])


async def claim_ready(authority, store, ref, live, prepared, batch):
    """Claim precisely the validated snapshot, or ask the pump to retry."""
    from gateway.session_authority import admission_row
    from gateway.session_runtime_workers import tracked_write
    resumes = prepared and any(r['payload'].get('cli_turn_v1', {}).get('goal_resume') for r in batch or [prepared])
    if resumes:
        prepared = await asyncio.to_thread(_refresh_resumes, authority, store, ref, deepcopy(batch or [prepared]))
        if isinstance(prepared, str):
            # This may be a follower. Settle just its receipt, then revalidate the FIFO.
            await authority._refuse_head(ref, prepared, 'stale_goal_resume')
            return False
    live.rescan = False  # a _schedule from here on may not be visible to this claim's read
    # The row these checks validated, never whichever is first when the write runs: a
    # cancellation commits from a worker thread and can advance the FIFO at any point.
    head = prepared['admission_id'] if prepared is not None else None
    moot = []

    async def stamp(claimed):
        # A claim that commits after a drain or retirement began, or whose row a person's Stop
        # held while this write ran (``session_queue_hold``), goes back to the queue unstarted.
        if claimed:
            try:
                authority._require_admission_open()
            except AuthorityRefusal:
                from gateway.session_claim_return import return_unstamped
                if await return_unstamped(authority, ref, live, claimed):
                    raise
            if session_queue_hold.is_held(live, claimed.request_id) or any(
                    session_queue_hold.is_held(live, r['request_id']) for r in batch):
                await authority._return_claim(store, claimed)
                # The Stop's hold may have published this row as started: show it queued (held).
                authority._publish_pending(ref)
                return 'held'
            from gateway.session_automation import moot_notice
            moot.extend(r.admission_id for r in (claimed, *claimed.batch) if moot_notice(r.payload))
            if moot:  # answered or read while this claim's checks and write ran
                await authority._return_claim(store, claimed)
                return False
            # A stop that was called off can claim the returned message again, under the same generation.
            live.claim, live.returned_generation = claimed, None
        row = admission_row(claimed) if claimed else claimed
        if row and resumes and not batch:
            row['payload'] = prepared['payload']
        if row and batch:
            row.update(payload=prepared['payload'], batch_ids=followers, goal_reply=prepared['goal_reply'],
                       batch_rows=[admission_row(member) for member in claimed.batch],
                       submission_ids=prepared['submission_ids'])
        return authority._stamp_claim(ref, live, row)
    followers = (prepared or {}).get('batch_ids', ())
    row = await tracked_write(authority, lambda: store.admissions.claim(
        epoch=authority.epoch, session_id=ref.session_id, gate=authority.gate_refusal(), head=head,
        **({'batch': followers} if followers else {})),
        then=stamp, runner=store.aio.call)
    for admission_id in moot:  # settled here, so the re-read never claims it again
        await authority._refuse_head(ref, admission_id, 'stale_notice')
    return row
