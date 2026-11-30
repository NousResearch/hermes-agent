interface ExecutionAuthority {
  epoch: string
  generation: number
  terminal: boolean
  retiredEpochs: Set<string>
}

/**
 * The owner's wire stamp: `SessionEvents.publish` spreads the claimed
 * execution onto the event params, beside `type`/`payload`, never inside the
 * payload. `authority_epoch` is the integer runtime epoch; the fence keys on
 * its string form because epochs are opaque identities, never ordered.
 */
export interface ExecutionStampedEvent {
  admission_id?: unknown
  authority_epoch?: unknown
  execution_generation?: unknown
  payload?: unknown
}

/** Why the fence drops a frame. `admission_only`/`unstamped` name frames that
 *  claim no execution at all: they can be logged, but there is no owner
 *  generation to explain. */
export type ExecutionRejectionReason =
  | 'admission_only'
  | 'foreign_epoch'
  | 'older_generation'
  | 'retired_epoch'
  | 'terminal_fence'
  | 'unstamped'

const LIFECYCLE_TYPES = ['session.info', 'message.start', 'message.complete', 'message.error']

/** The event's opaque epoch (string form) and generation, or null when it is unversioned. */
function executionStamp(event?: ExecutionStampedEvent): { epoch: string; generation: number } | null {
  const rawEpoch = event?.authority_epoch
  const epoch = typeof rawEpoch === 'number' && Number.isSafeInteger(rawEpoch) ? String(rawEpoch) : rawEpoch
  const generation = event?.execution_generation
  const versioned = typeof epoch === 'string' && epoch.length > 0 && typeof generation === 'number' && Number.isSafeInteger(generation) && generation >= 0

  return versioned ? { epoch, generation } : null
}

/** The version stamp the fence reads for a frame: its own, or an unstamped idle
 *  snapshot's payload. Null when the frame names no execution. Exposed for the
 *  drop log (C3, #161907) so it names the same stamp the fence judged. */
export function executionFrameStamp(event: ExecutionStampedEvent | undefined, type: string): { epoch: string; generation: number } | null {
  return executionStamp(event) ?? (type === 'session.info' ? executionStamp(event?.payload as ExecutionStampedEvent | undefined) : null)
}

/** The admission a claimed execution's frame runs (`SessionEvents.publish` spreads the claim's stamp onto every
 *  frame), or null. An admission-only frame (a queued row's cancellation) names no execution, so it names none. */
export function executionAdmission(event?: ExecutionStampedEvent): null | string {
  const admission = event?.admission_id

  return typeof admission === 'string' && admission && executionStamp(event) ? admission : null
}

/** Why a lifecycle frame from `previous`'s owner is fenced off, or null when it is admitted. Pure: the
 *  retirement an admitted takeover performs is applied by `acceptExecutionEvent`, from its `retire` field. */
function lifecycleRejection(
  previous: ExecutionAuthority,
  type: string,
  epoch: string,
  generation: number,
  payload: Record<string, unknown> | undefined
): ExecutionRejectionReason | null {
  if (previous.retiredEpochs.has(epoch)) {return 'retired_epoch'}

  if (previous.epoch === epoch) {
    if (generation < previous.generation) {return 'older_generation'}

    const terminalFrame = type === 'message.start' || payload?.running === true

    return generation === previous.generation && previous.terminal && terminalFrame ? 'terminal_fence' : null
  }

  // Only an owner snapshot/start can establish a new epoch, not a late finalizer.
  return type !== 'session.info' && type !== 'message.start' ? 'foreign_epoch' : null
}

/** Output may follow the current owner, but cannot establish another one. */
function outputRejection(previous: ExecutionAuthority, epoch: string, generation: number): ExecutionRejectionReason | null {
  if (previous.retiredEpochs.has(epoch)) {return 'retired_epoch'}

  if (previous.epoch !== epoch) {return 'foreign_epoch'}

  if (generation !== previous.generation) {return 'older_generation'}

  return previous.terminal ? 'terminal_fence' : null
}

/** An unstamped lifecycle frame: no execution is claimed, so it changes nothing the fence tracks. */
function unstampedRejection(
  previous: ExecutionAuthority | undefined,
  type: string,
  event?: ExecutionStampedEvent
): ExecutionRejectionReason | null {
  // An admission-only frame (a queued row's cancellation: the owner's epoch and the row's
  // admission, no execution generation) is never a turn's lifecycle, before or after one.
  if (event?.authority_epoch !== undefined && typeof event.admission_id === 'string') {return 'admission_only'}

  if (!previous) {return null}

  const payload = event?.payload as Record<string, unknown> | undefined
  // The owner's idle snapshot (queue, revision) carries the session's last generation in its
  // payload; only an older owner's is stale.
  const generation = payload?.execution_generation

  if (type !== 'session.info' || payload?.running === true || typeof generation !== 'number') {return 'unstamped'}

  return generation >= previous.generation ? null : 'older_generation'
}

/** The authority a stamped lifecycle frame records, including the terminal latch it inherits. */
function recordedAuthority(
  previous: ExecutionAuthority | undefined,
  type: string,
  epoch: string,
  generation: number,
  payload: Record<string, unknown> | undefined
): ExecutionAuthority {
  const terminal = type === 'message.complete' || type === 'message.error' || payload?.running === false

  return {
    epoch,
    generation,
    terminal: terminal || Boolean(previous?.epoch === epoch && previous.generation === generation && previous.terminal),
    retiredEpochs: previous?.retiredEpochs ?? new Set()
  }
}

interface FenceVerdict {
  rejection: ExecutionRejectionReason | null
  /** Authority an admitted stamped lifecycle frame records. */
  record?: ExecutionAuthority
  /** Previous owner whose epoch an admitted foreign-epoch lifecycle frame retires. */
  retire?: ExecutionAuthority
}

function fenceVerdict(
  authorities: Map<string, ExecutionAuthority>,
  key: string,
  type: string,
  event?: ExecutionStampedEvent
): FenceVerdict {
  const lifecycle = LIFECYCLE_TYPES.includes(type)
  const previous = authorities.get(key)
  const payload = event?.payload as Record<string, unknown> | undefined
  const stamp = executionFrameStamp(event, type)

  if (!lifecycle) {
    if (!stamp || !previous) {return { rejection: null }}

    return { rejection: outputRejection(previous, stamp.epoch, stamp.generation) }
  }

  if (!stamp) {return { rejection: unstampedRejection(previous, type, event) }}

  const { epoch, generation } = stamp
  const rejection = previous ? lifecycleRejection(previous, type, epoch, generation, payload) : null

  if (rejection) {return { rejection }}

  return {
    rejection: null,
    record: recordedAuthority(previous, type, epoch, generation, payload),
    retire: previous && previous.epoch !== epoch ? previous : undefined
  }
}

/** Why the fence drops this frame, or null when it admits it. The drop log (#161907 C3) reports this. */
export function executionRejection(
  authorities: Map<string, ExecutionAuthority>,
  key: string,
  type: string,
  event?: ExecutionStampedEvent
): ExecutionRejectionReason | null {
  return fenceVerdict(authorities, key, type, event).rejection
}

/** Each transport consumer owns its map; epochs are opaque, never ordered. */
export function acceptExecutionEvent(
  authorities: Map<string, ExecutionAuthority>,
  key: string,
  type: string,
  event?: ExecutionStampedEvent
): boolean {
  const verdict = fenceVerdict(authorities, key, type, event)

  if (verdict.rejection) {return false}

  // Retiring on the admitted takeover (not while judging) keeps the reason pure.
  if (verdict.retire && verdict.record) {
    verdict.retire.retiredEpochs.add(verdict.retire.epoch)
  }

  if (verdict.record) {authorities.set(key, verdict.record)}

  return true
}
