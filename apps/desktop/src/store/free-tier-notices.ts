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

import { atom, computed } from 'nanostores'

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

  return notice
}

/** The notices as the backend last sent them, sanitized. Empty until one arrives. */
export const $freeTierNotices = atom<FreeTierNotice[]>([])

/** Replace the cache: drops malformed entries, untrusted links, and expired notices. */
export function setFreeTierNotices(notices: readonly FreeTierNotice[]) {
  const now = Date.now()
  const seen = new Set<string>()
  const next: FreeTierNotice[] = []

  for (const entry of Array.isArray(notices) ? notices : []) {
    const notice = sanitizeNotice(entry)

    if (!notice || (notice.expiresAt !== undefined && notice.expiresAt <= now)) {
      continue
    }

    const key = `${notice.placement}:${notice.id}`

    if (seen.has(key)) {
      continue
    }

    seen.add(key)
    next.push(notice)
  }

  $freeTierNotices.set(next)
}

const DISMISSED_KEY = 'hermes.desktop.freeTierNotices.dismissed.v1'
const DISMISSED_KEPT = 50

/** IDs the person put away, newest last. Persisted per browser like the tray's own clears. */
export const $dismissedFreeTierNoticeIds = persistentAtom<string[]>(DISMISSED_KEY, [], Codecs.stringArray)

export function dismissFreeTierNotice(id: string) {
  if (!id) {
    return
  }

  const kept = $dismissedFreeTierNoticeIds.get().filter(dismissed => dismissed !== id)

  $dismissedFreeTierNoticeIds.set([...kept, id].slice(-DISMISSED_KEPT))
}

function activeNotice(placement: FreeTierNoticePlacement) {
  return computed([$freeTierNotices, $dismissedFreeTierNoticeIds], (notices, dismissed) => {
    const now = Date.now()
    const putAway = new Set(dismissed)

    return (
      notices.find(
        notice =>
          notice.placement === placement &&
          !putAway.has(notice.id) &&
          (notice.expiresAt === undefined || notice.expiresAt > now)
      ) ?? null
    )
  })
}

export const $trayFreeTierNotice = activeNotice('tray')
export const $limitCardFreeTierNotice = activeNotice('limit_card')
