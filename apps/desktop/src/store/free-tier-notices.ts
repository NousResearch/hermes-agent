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

/** Replace the cache: drops malformed entries, untrusted links, and expired notices. */
export function setFreeTierNotices(notices: readonly FreeTierNotice[], ownerConnectionId?: string | null) {
  const seen = new Set<string>()
  const next: FreeTierNotice[] = []

  for (const notice of sanitizeFreeTierNotices(notices)) {
    const key = `${notice.placement}:${notice.id}`

    if (seen.has(key)) {
      continue
    }

    seen.add(key)
    next.push(notice)
  }

  $freeTierNotices.set(next)
  $freeTierNoticeConnectionId.set(next.length ? ownerKey(ownerConnectionId) : null)
}

export type ExperimentEvaluator = (experiments: readonly string[]) => Promise<Record<string, string>>

/**
 * Keep the notices the viewer's experiment assignments allow.
 *
 * `evaluateExperiments` starts the viewer's conversion window, so it runs only
 * when at least one candidate is cohort-gated — never on startup, an empty
 * list, or plain copy (#169583's discipline). One batched call covers every
 * key. A notice without an `experiment` always stays; `control` (also what an
 * offline client, a signed-out viewer, a timeout, a rejection, or an older
 * server resolves to) hides treatment copy so the ordinary experience wins.
 */
export async function filterNoticesByExperiments(
  notices: readonly FreeTierNotice[],
  evaluate: ExperimentEvaluator = evaluateExperiments,
  dismissed: ReadonlySet<string> = new Set()
): Promise<FreeTierNotice[]> {
  const keys = [
    ...new Set(
      notices
        .filter(notice => notice.dismissible === false || !dismissed.has(freeTierNoticeDismissKey(notice)))
        .map(notice => notice.experiment)
        .filter((key): key is string => Boolean(key))
    )
  ]

  if (!keys.length) {
    return [...notices]
  }

  let variants: Record<string, string>

  try {
    variants = await evaluate(keys)
  } catch {
    variants = {}
  }

  return notices.filter(notice => {
    if (!notice.experiment) {
      return true
    }

    const assigned = variants[notice.experiment]
    const variant = typeof assigned === 'string' && assigned ? assigned : 'control'

    return notice.experimentVariant ? variant === notice.experimentVariant : variant !== 'control'
  })
}

/**
 * A clock tick the placement selectors read, moved only by the module-level
 * expiry timer below. An `expiresAt` must retire its notice (and stop the
 * composer hard-stop) without waiting for the backend to write a new list.
 */
export const $freeTierNoticeClock = atom(Date.now())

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

  const handle = setTimeout(() => {
    expiryTimer = null
    $freeTierNoticeClock.set(Date.now())
    scheduleExpiryTick()
  }, Math.max(0, earliest - now) + 1)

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
    [$freeTierNotices, $dismissedFreeTierNoticeIds, $freeTierNoticeClock],
    (notices, dismissed, now) => {
      const putAway = new Set(dismissed)

      return (
        notices.find(
          notice => notice.placement === placement && noticeStillActive(notice, putAway, now)
        ) ?? null
      )
    }
  )
}

export const $trayFreeTierNotice = activeNotice('tray')
export const $limitCardFreeTierNotice = activeNotice('limit_card')

const ownerLimitCardNotices = new Map<string, ReadableAtom<FreeTierNotice | null>>()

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
    [$freeTierNotices, $dismissedFreeTierNoticeIds, $freeTierNoticeConnectionId, $freeTierNoticeClock],
    (notices, dismissed, source, now) => {
      if (owner !== (ownerKey(source) ?? '')) {
        return null
      }

      const putAway = new Set(dismissed)

      return (
        notices.find(
          notice => notice.placement === 'limit_card' && noticeStillActive(notice, putAway, now)
        ) ?? null
      )
    }
  )

  ownerLimitCardNotices.set(owner, store)

  return store
}
