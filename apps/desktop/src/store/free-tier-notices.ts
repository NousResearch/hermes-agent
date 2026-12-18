/**
 * Optional free-tier notices the backend may attach to the `free_tier.status`
 * read. This module is a renderer-side cache only: it validates and holds
 * whatever the backend sends and exposes one active notice per placement
 * (the rail's notifications tray, and the trial-ended notice the composer's place carries).
 *
 * Dormant by default — `$freeTierNotices` starts empty, so every surface that
 * reads a selector here renders exactly as it did before any notice exists.
 * Nothing in this module fetches, polls, or opens a connection of its own.
 */

import type { FreeTierNotice as WireFreeTierNotice } from '@hermes/shared'
import { atom, computed, type ReadableAtom } from 'nanostores'

import { evaluateExperiments } from '@/lib/experiments'
import { Codecs, persistentAtom } from '@/lib/persisted'

/**
 * Which surface a notice belongs to (Figma 666:1406):
 * - `tray`: the rail's Notifications & updates popover (§4.1, §4.2d, §4.4).
 * - `limit_card`: the trial-ended notice — the centered card on an empty chat
 *   (§4.2) and the compact paused composer bar on an existing one (§4.2b/c).
 */
export type FreeTierNoticePlacement = 'limit_card' | 'tray'

/** How loudly a notice's status pill speaks (Figma §4.1 warning, §4.2 danger, §4.4 success). */
export type FreeTierNoticeTone = 'danger' | 'neutral' | 'success' | 'warning'

const TONES: readonly FreeTierNoticeTone[] = ['neutral', 'warning', 'danger', 'success']

export interface FreeTierNotice {
  id: string
  placement: FreeTierNoticePlacement
  title: string
  body?: string
  /** The compact paused composer bar's headline (Figma 753:1625 "This chat is read-only"); falls back to `title`. */
  compactTitle?: string
  /** The compact bar's quieter line (753:1626 "Your trial ended and your Cloud Agent is paused."). */
  compactBody?: string
  /** A short status pill above the copy ("Trial ends in 2 days", "Plus active"). */
  badge?: string
  /** The quieter second action ("Continue on local free model (Desktop)"). */
  secondaryCtaLabel?: string
  /** Where the second action leaves for; refused unless it is on the Portal origin. */
  secondaryCtaUrl?: string
  tone?: FreeTierNoticeTone
  ctaLabel?: string
  ctaUrl?: string
  dismissible?: boolean
  expiresAt?: number // epoch ms
  /** Cohort key: the notice renders only when `evaluateExperiments` puts the viewer in a treatment. */
  experiment?: string
  /** The exact variant this notice belongs to; omit to show it for any treatment (never `control`). */
  experimentVariant?: string
}

const PORTAL_ORIGIN = 'https://portal.nousresearch.com'

/**
 * A notice's call to action may only leave for the Portal. Anything else
 * (another origin, a non-web scheme, a malformed string) is refused here so a
 * caller always has a safe default to fall back to.
 */
export function sanitizePortalNoticeUrl(raw: string | undefined): string | null {
  if (!raw) {
    return null
  }

  try {
    const url = new URL(raw)

    return url.protocol === 'https:' && !url.username && !url.password && url.origin === PORTAL_ORIGIN
      ? url.toString()
      : null
  } catch {
    return null
  }
}

/** Wire (`free_tier.status` → `notices`, snake_case) field → renderer field. */
const WIRE_FIELDS = {
  badge: 'badge',
  body: 'body',
  compact_body: 'compactBody',
  compact_title: 'compactTitle',
  cta_label: 'ctaLabel',
  cta_url: 'ctaUrl',
  dismissible: 'dismissible',
  experiment: 'experiment',
  experiment_variant: 'experimentVariant',
  expires_at: 'expiresAt',
  id: 'id',
  placement: 'placement',
  secondary_cta_label: 'secondaryCtaLabel',
  secondary_cta_url: 'secondaryCtaUrl',
  title: 'title',
  tone: 'tone'
} as const satisfies Record<keyof WireFreeTierNotice, keyof FreeTierNotice>

/** The gateway contract's notices, renamed for the renderer. Validation stays in `sanitizeFreeTierNotices`. */
export function noticesFromWire(wire: unknown): unknown[] {
  if (!Array.isArray(wire)) {
    return []
  }

  return wire.map(entry => {
    if (typeof entry !== 'object' || entry === null || Array.isArray(entry)) {
      return entry
    }

    const record = entry as Record<string, unknown>
    const out: Record<string, unknown> = {}

    for (const [wireKey, key] of Object.entries(WIRE_FIELDS)) {
      if (record[wireKey] !== undefined && record[wireKey] !== null) {
        out[key] = record[wireKey]
      }
    }

    return out
  })
}

/** A URL field off the wire: only a string is offered to the origin allowlist. */
function portalUrl(value: unknown): string | null {
  return typeof value === 'string' ? sanitizePortalNoticeUrl(value) : null
}

function text(value: unknown): string | null {
  if (typeof value !== 'string') {
    return null
  }

  const trimmed = value.trim()

  return trimmed ? trimmed : null
}

const TEXT_FIELDS = ['body', 'compactTitle', 'compactBody', 'badge', 'secondaryCtaLabel', 'ctaLabel'] as const

/** Every plain-text field the backend may send, kept only when it holds something after trimming. */
function assignText(notice: FreeTierNotice, record: Record<string, unknown>) {
  for (const field of TEXT_FIELDS) {
    const value = text(record[field])

    if (value) {
      notice[field] = value
    }
  }
}

function sanitizeNotice(raw: unknown): FreeTierNotice | null {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    return null
  }

  const record = raw as Record<string, unknown>
  const id = text(record.id)
  const title = text(record.title)
  const placement = record.placement

  if (!id || !title || (placement !== 'limit_card' && placement !== 'tray')) {
    return null
  }

  const notice: FreeTierNotice = { id, placement, title }
  assignText(notice, record)

  const tone = TONES.find(option => option === record.tone)
  const ctaUrl = portalUrl(record.ctaUrl)
  const secondaryCtaUrl = portalUrl(record.secondaryCtaUrl)

  if (tone) {
    notice.tone = tone
  }

  if (ctaUrl) {
    notice.ctaUrl = ctaUrl
  }

  if (secondaryCtaUrl) {
    notice.secondaryCtaUrl = secondaryCtaUrl
  }

  if (typeof record.dismissible === 'boolean') {
    notice.dismissible = record.dismissible
  }

  if (typeof record.expiresAt === 'number' && Number.isFinite(record.expiresAt)) {
    notice.expiresAt = record.expiresAt
  }

  // Cohort fields are identifiers, not copy: trim them like text, keep only a
  // non-empty value. A malformed value leaves the notice ungated.
  const experiment = text(record.experiment)
  const experimentVariant = text(record.experimentVariant)

  if (experiment) {
    notice.experiment = experiment
  }

  if (experimentVariant) {
    notice.experimentVariant = experimentVariant
  }

  return notice
}

/** The notices as the backend last sent them, sanitized. Empty until one arrives. */
export const $freeTierNotices = atom<FreeTierNotice[]>([])

/**
 * The backend connection whose `free_tier.status` read produced the cached
 * notices (null: the active/default connection, or nothing cached). A notice
 * describes ONE backend's entitlement — a paused Cloud trial must never disarm
 * a chat that runs on another connection.
 */
export const $freeTierNoticeConnectionId = atom<string | null>(null)

function ownerKey(connectionId: null | string | undefined): string | null {
  const id = connectionId?.trim()

  return id ? id : null
}

/** The notices the cache may hold: malformed entries dropped, links trusted, expired notices retired. */
export function sanitizeFreeTierNotices(notices: readonly unknown[]): FreeTierNotice[] {
  const now = Date.now()
  const seen = new Set<string>()
  const next: FreeTierNotice[] = []

  for (const entry of Array.isArray(notices) ? notices : []) {
    const notice = sanitizeNotice(entry)

    if (!notice || (notice.expiresAt !== undefined && notice.expiresAt <= now)) {
      continue
    }

    // Preserve distinct experiment variants sharing a logical `(placement, id)` until
    // `filterNoticesByExperiments` selects the viewer's assigned cohort.
    const key = `${notice.placement}:${notice.id}\0${notice.experiment ?? ''}\0${notice.experimentVariant ?? ''}`

    if (seen.has(key)) {
      continue
    }

    seen.add(key)
    next.push(notice)
  }

  return next
}
/** Resolved viewer experiment assignments for the active notice cache. */
export const $freeTierExperimentVariants = atom<Record<string, string>>({})

/** Experiment keys whose evaluation threw on the current display attempt; cleared on refresh or tray reopen. */
const $failedFreeTierExperimentKeys = atom<readonly string[]>([])

let noticeGeneration = 0
const pendingExperimentKeys = new Set<string>()

/** When each `control`/failed answer settled. `evaluateExperiments` reports a timeout as
 *  `control`, so those answers are retryable, but an automatic status read (every window
 *  focus, every finished turn) re-asks the Portal only once this long has passed. */
const settledFallbackAt = new Map<string, number>()

export const FALLBACK_RETRY_AFTER_MS = 10 * 60_000

/**
 * Let `control` or failed answers settled at least `minAgeMs` ago be evaluated again on the
 * next display attempt; treatments are kept. An explicit Notifications reopen passes 0.
 */
export function clearFailedFreeTierNoticeExperiments(minAgeMs = 0) {
  const cutoff = Date.now() - minAgeMs
  const retry = new Set([...settledFallbackAt].filter(([, at]) => at <= cutoff).map(([key]) => key))

  if (!retry.size) {
    return
  }

  for (const key of retry) {
    settledFallbackAt.delete(key)
  }

  const failed = $failedFreeTierExperimentKeys.get()

  if (failed.some(key => retry.has(key))) {
    $failedFreeTierExperimentKeys.set(failed.filter(key => !retry.has(key)))
  }

  const entries = Object.entries($freeTierExperimentVariants.get())

  if (entries.some(([key, variant]) => variant === 'control' && retry.has(key))) {
    $freeTierExperimentVariants.set(
      Object.fromEntries(entries.filter(([key, variant]) => variant !== 'control' || !retry.has(key)))
    )
  }
}

/** Replace the cache from the renderer shape: drops malformed entries, untrusted links, and expired notices. */
export function setFreeTierNotices(notices: readonly unknown[], ownerConnectionId?: string | null) {
  const next = sanitizeFreeTierNotices(notices)
  const nextOwner = next.length ? ownerKey(ownerConnectionId) : null

  clearFailedFreeTierNoticeExperiments(FALLBACK_RETRY_AFTER_MS)

  if (!next.length || nextOwner !== $freeTierNoticeConnectionId.get()) {
    noticeGeneration += 1
    pendingExperimentKeys.clear()
    settledFallbackAt.clear()
    $failedFreeTierExperimentKeys.set([])
    $freeTierExperimentVariants.set({})
  }

  $freeTierNotices.set(next)
  $freeTierNoticeConnectionId.set(nextOwner)
}

export type ExperimentEvaluator = (experiments: readonly string[]) => Promise<Record<string, string>>

type NoticeVariantState = 'eligible' | 'ineligible' | 'unresolved'

function noticeVariantState(
  notice: FreeTierNotice,
  variants: Readonly<Record<string, string>>
): NoticeVariantState {
  if (!notice.experiment) {
    return 'eligible'
  }

  // Own string answers only: a key like `constructor` must never read an inherited member.
  const assigned = Object.hasOwn(variants, notice.experiment) ? variants[notice.experiment] : undefined

  if (typeof assigned !== 'string') {
    return 'unresolved'
  }

  // `control` is also what an offline or signed-out evaluation reports: it always keeps the
  // ordinary experience, even for a notice that names `control` as its variant.
  const variant = assigned || 'control'
  const matched = variant !== 'control' && (!notice.experimentVariant || variant === notice.experimentVariant)

  return matched ? 'eligible' : 'ineligible'
}

function pickEligibleNotice(
  notices: readonly FreeTierNotice[],
  dismissed: readonly string[],
  variants: Readonly<Record<string, string>>,
  now: number,
  placement: FreeTierNoticePlacement
): FreeTierNotice | null {
  const putAway = new Set(dismissed)

  for (const notice of notices) {
    if (notice.placement !== placement || !noticeStillActive(notice, putAway, now)) {
      continue
    }

    if (noticeVariantState(notice, variants) === 'eligible') {
      return notice
    }
  }

  return null
}

function nextPendingExperimentKey(
  notices: readonly FreeTierNotice[],
  dismissed: readonly string[],
  variants: Readonly<Record<string, string>>,
  failed: readonly string[],
  now: number,
  placement: FreeTierNoticePlacement
): string | null {
  const putAway = new Set(dismissed)
  const failedSet = new Set(failed)

  for (const notice of notices) {
    if (notice.placement !== placement || !noticeStillActive(notice, putAway, now)) {
      continue
    }

    const state = noticeVariantState(notice, variants)

    // An earlier notice already occupies this placement: never evaluate hidden candidates behind it.
    if (state === 'eligible') {
      return null
    }

    if (state === 'unresolved' && notice.experiment && !failedSet.has(notice.experiment)) {
      return notice.experiment
    }
  }

  return null
}

/**
 * Evaluate the next gated notice experiment for a surface that is actually about
 * to show that placement.
 *
 * `evaluateExperiments` starts the viewer's conversion window (#169583), so it
 * never runs during startup status reads, for a closed tray, for a different
 * connection's chat, or for notices hidden behind an earlier eligible notice.
 * Offline/error/missing responses resolve to `control` so treatment copy stays
 * hidden and the ordinary experience wins.
 */
export async function evaluateFreeTierNoticeExperiments(
  placement: FreeTierNoticePlacement,
  ownerConnectionId?: string | null,
  evaluate: ExperimentEvaluator = evaluateExperiments
): Promise<void> {
  if (
    placement === 'limit_card' &&
    ownerConnectionId !== undefined &&
    (ownerKey(ownerConnectionId) ?? '') !== (ownerKey($freeTierNoticeConnectionId.get()) ?? '')
  ) {
    return
  }

  const key = nextPendingExperimentKey(
    $freeTierNotices.get(),
    $dismissedFreeTierNoticeIds.get(),
    $freeTierExperimentVariants.get(),
    $failedFreeTierExperimentKeys.get(),
    $freeTierNoticeClock.get(),
    placement
  )

  if (!key || pendingExperimentKeys.has(key)) {
    return
  }

  const generation = noticeGeneration

  pendingExperimentKeys.add(key)

  let variant = 'control'
  let failed = false

  try {
    const variants = await evaluate([key])
    const assigned = variants?.[key]

    if (typeof assigned === 'string' && assigned) {
      variant = assigned
    }
  } catch {
    failed = true
  } finally {
    if (generation === noticeGeneration) {
      pendingExperimentKeys.delete(key)
    }
  }

  if (generation !== noticeGeneration) {
    return
  }

  if (failed || variant === 'control') {
    settledFallbackAt.set(key, Date.now())
  }

  if (failed) {
    const existing = $failedFreeTierExperimentKeys.get()

    if (!existing.includes(key)) {
      $failedFreeTierExperimentKeys.set([...existing, key])
    }

    return
  }

  $freeTierExperimentVariants.set({
    ...$freeTierExperimentVariants.get(),
    [key]: variant
  })
}

/**
 * A clock tick the placement selectors read, moved only by the module-level
 * expiry timer below. An `expiresAt` must retire its notice (and stop the
 * composer hard-stop) without waiting for the backend to write a new list.
 */
export const $freeTierNoticeClock = atom(Date.now())

/** Signed 32-bit `setTimeout` limit (~24.8 days): longer waits overflow to ~1 ms and spin. */
const MAX_TIMEOUT_MS = 2_147_483_647

let expiryTimer: NodeJS.Timeout | null = null

/** Wake the selectors once the earliest future `expiresAt` passes; one timer, always replaced. */
function scheduleExpiryTick() {
  if (expiryTimer !== null) {
    clearTimeout(expiryTimer)
    expiryTimer = null
  }

  const now = Date.now()
  let earliest = Number.POSITIVE_INFINITY

  for (const notice of $freeTierNotices.get()) {
    if (notice.expiresAt !== undefined && notice.expiresAt > now) {
      earliest = Math.min(earliest, notice.expiresAt)
    }
  }

  if (!Number.isFinite(earliest)) {
    return
  }

  const delay = Math.min(MAX_TIMEOUT_MS, Math.max(0, earliest - now) + 1)
  const handle = setTimeout(() => {
    expiryTimer = null
    $freeTierNoticeClock.set(Date.now())
    scheduleExpiryTick()
  }, delay)
  // A desktop renderer has no use for a Node-style ref, but a jsdom/Vitest
  // process must not be held open by this one timer. jsdom hands back the
  // browser's numeric handle, where the property read is simply undefined.
  const timerHandle = handle as unknown as { unref?: () => void }

  timerHandle.unref?.()
  expiryTimer = handle
}

$freeTierNotices.listen(scheduleExpiryTick)

const DISMISSED_KEY = 'hermes.desktop.freeTierNotices.dismissed.v2'
const DISMISSED_KEPT = 50

/** Notice keys the person put away, newest last. Persisted per browser like the tray's own clears. */
export const $dismissedFreeTierNoticeIds = persistentAtom<string[]>(DISMISSED_KEY, [], Codecs.stringArray)

/**
 * A dismissal names one placement's notice. The same `id` may be sent for a
 * tray row and for the limit card; putting the tray row away must never take
 * the composer's hard-stop with it.
 */
export function freeTierNoticeDismissKey(notice: Pick<FreeTierNotice, 'id' | 'placement'>): string {
  return `${notice.placement}:${notice.id}`
}

export function dismissFreeTierNotice(notice: Pick<FreeTierNotice, 'id' | 'placement'>) {
  if (!notice?.id) {
    return
  }

  const key = freeTierNoticeDismissKey(notice)
  const kept = $dismissedFreeTierNoticeIds.get().filter(dismissed => dismissed !== key)

  $dismissedFreeTierNoticeIds.set([...kept, key].slice(-DISMISSED_KEPT))
}

/** A notice is live while it has not expired and the person has not put this placement away.
 *  `dismissible: false` outranks a stored key: a stale dismissal can never hide it. */
function noticeStillActive(notice: FreeTierNotice, putAway: ReadonlySet<string>, now: number): boolean {
  if (notice.expiresAt !== undefined && notice.expiresAt <= now) {
    return false
  }

  return notice.dismissible === false || !putAway.has(freeTierNoticeDismissKey(notice))
}

function activeNotice(placement: FreeTierNoticePlacement) {
  return computed(
    [$freeTierNotices, $dismissedFreeTierNoticeIds, $freeTierNoticeClock, $freeTierExperimentVariants],
    (notices, dismissed, now, variants) =>
      pickEligibleNotice(notices, dismissed, variants, now, placement)
  )
}

export const $trayFreeTierNotice = activeNotice('tray')
export const $limitCardFreeTierNotice = activeNotice('limit_card')

/** The next unresolved experiment key for the tray, evaluated only when the tray is open. */
export const $pendingTrayNoticeExperiment = computed(
  [
    $freeTierNotices,
    $dismissedFreeTierNoticeIds,
    $freeTierNoticeClock,
    $freeTierExperimentVariants,
    $failedFreeTierExperimentKeys
  ],
  (notices, dismissed, now, variants, failed) =>
    nextPendingExperimentKey(notices, dismissed, variants, failed, now, 'tray')
)
const ownerLimitCardNotices = new Map<string, ReadableAtom<FreeTierNotice | null>>()
const ownerPendingLimitCardExperiments = new Map<string, ReadableAtom<string | null>>()

/**
 * The limit card this chat's owner may see. A notice read from another backend
 * connection is evidence about THAT backend only: the composer keeps working
 * on an unaffected local (or other remote) chat, which is exactly what
 * "Start a free local chat" opens (Figma §4.2c). Both sides unknown means both
 * are the active/default connection, so they match.
 */
export function limitCardNoticeForOwner(
  ownerConnectionId?: null | string
): ReadableAtom<FreeTierNotice | null> {
  const owner = ownerKey(ownerConnectionId) ?? ''
  const cached = ownerLimitCardNotices.get(owner)

  if (cached) {
    return cached
  }

  const store = computed(
    [
      $freeTierNotices,
      $dismissedFreeTierNoticeIds,
      $freeTierNoticeConnectionId,
      $freeTierNoticeClock,
      $freeTierExperimentVariants
    ],
    (notices, dismissed, source, now, variants) => {
      if (owner !== (ownerKey(source) ?? '')) {
        return null
      }

      return pickEligibleNotice(notices, dismissed, variants, now, 'limit_card')
    }
  )

  ownerLimitCardNotices.set(owner, store)

  return store
}

/** The next unresolved `limit_card` experiment key for THIS chat's connection owner. */
export function pendingLimitCardExperimentForOwner(
  ownerConnectionId?: null | string
): ReadableAtom<string | null> {
  const owner = ownerKey(ownerConnectionId) ?? ''
  const cached = ownerPendingLimitCardExperiments.get(owner)

  if (cached) {
    return cached
  }

  const store = computed(
    [
      $freeTierNotices,
      $dismissedFreeTierNoticeIds,
      $freeTierNoticeConnectionId,
      $freeTierNoticeClock,
      $freeTierExperimentVariants,
      $failedFreeTierExperimentKeys
    ],
    (notices, dismissed, source, now, variants, failed) => {
      if (owner !== (ownerKey(source) ?? '')) {
        return null
      }

      return nextPendingExperimentKey(notices, dismissed, variants, failed, now, 'limit_card')
    }
  )
  ownerPendingLimitCardExperiments.set(owner, store)

  return store
}
