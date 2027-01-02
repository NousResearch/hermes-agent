/**
 * CMS-ready editorial notices: the "From Hermes" cards the app shows beside its own notices.
 *
 * A notice is plain data (no markup, no behaviour): the tray renders it with the same card as a
 * native item, so a CMS-authored post and an app update read alike. Links are the one executable
 * thing a notice may carry, so `sanitizeEditorialNoticeUrl` refuses everything outside the
 * editorial allowlist and the tray opens accepted links through the desktop's external bridge.
 *
 * Read and dismissed state live in the shared notification-tray ledger (`$traySeen` /
 * `$trayCleared`), keyed by the notice's stable id and a stable `published` token, so a repeated
 * delivery of the same notice never resets what the person already read or dismissed.
 */

import { atom, computed, type ReadableAtom } from 'nanostores'

import type { PixelIconName } from '@/lib/pixel-icon-registry'

import { $trayCleared, $traySeen, trayToken } from './notification-tray'

export type EditorialCategory =
  | 'article'
  | 'cloud'
  | 'code'
  | 'feedback'
  | 'intro'
  | 'mobile'
  | 'qr'
  | 'update'
  // CMS categories are open-ended: an unknown one still gets a neutral pixel badge.
  | (string & {})

export type EditorialSection = 'app-updates' | 'from-hermes'

export type EditorialCtaEmphasis = 'primary' | 'secondary' | 'tertiary'

export interface EditorialNoticeCta {
  label: string
  /** An allowlisted `https:` URL, or an app-relative route (`/routines`). */
  destination: string
  emphasis?: EditorialCtaEmphasis
  /** Leaves the app: the card shows the external-link glyph and announces the new tab. */
  external?: boolean
}

export interface EditorialNotice {
  /** Stable across deliveries: the ledger key that keeps read state. */
  id: string
  category: EditorialCategory
  headline: string
  summary?: string
  /** An external publication or author, shown apart from the sent date. */
  sourceLabel?: string
  /** ISO timestamp or anything `Date` parses, for the card's relative sent date. */
  publishedAt?: string
  cta?: EditorialNoticeCta
  section?: EditorialSection
  dismissible?: boolean
}

/** The announcement token every delivery of one notice reuses: content may change, read state does not. */
const PUBLISHED = 'published'

const GLYPHS: Readonly<Record<string, PixelIconName>> = {
  article: 'book-open',
  cloud: 'cloud',
  code: 'code',
  error: 'warning-diamond',
  feedback: 'comment',
  intro: 'leaf',
  mobile: 'smartphone',
  qr: 'qr-code',
  update: 'refresh'
}

/** An unknown editorial category is still an editorial message, never an info dot. */
export const UNKNOWN_EDITORIAL_GLYPH: PixelIconName = 'message'

/** The semantic 20px pixel badge for a notice's category. */
export function editorialNoticeGlyph(category: string): PixelIconName {
  return GLYPHS[category] ?? UNKNOWN_EDITORIAL_GLYPH
}

/** The hosts an editorial link may leave for. Company domains accept their subdomains; the social
 *  and code hosts must match exactly, so `github.com.evil.example` is refused. */
const EDITORIAL_HOSTS: ReadonlySet<string> = new Set([
  'discord.com',
  'discord.gg',
  'github.com',
  'hermesagent.com',
  'nousresearch.com',
  'twitter.com',
  'x.com'
])

const EDITORIAL_SUBDOMAINS: ReadonlySet<string> = new Set(['hermesagent.com', 'nousresearch.com'])

/**
 * A safe destination for a CMS-authored card, or null to drop the link. Unlike
 * `sanitizePortalNoticeUrl` (which stays strictly `https://portal.nousresearch.com` for the
 * free-tier notices), editorial cards may point at Hermes' own properties and its communities.
 */
export function sanitizeEditorialNoticeUrl(raw: string | null | undefined): string | null {
  if (!raw) {
    return null
  }

  let url: URL

  try {
    url = new URL(raw.trim())
  } catch {
    return null
  }

  if (url.protocol !== 'https:' || url.username || url.password || url.port !== '') {
    return null
  }

  const host = url.hostname.toLowerCase().replace(/^www\./, '')
  const allowedSubdomain = [...EDITORIAL_SUBDOMAINS].some(domain => host.endsWith(`.${domain}`))

  if (!EDITORIAL_HOSTS.has(host) && !allowedSubdomain) {
    return null
  }

  return url.toString()
}

function text(value: unknown): string | undefined {
  if (typeof value !== 'string') {
    return undefined
  }

  const trimmed = value.trim()

  return trimmed ? trimmed : undefined
}

function record(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null
}

function emphasis(value: unknown): EditorialCtaEmphasis | undefined {
  return value === 'primary' || value === 'secondary' || value === 'tertiary' ? value : undefined
}

function sanitizeCta(raw: unknown): EditorialNoticeCta | undefined {
  const cta = record(raw)
  const label = text(cta?.label)
  const destination = text(cta?.destination)

  if (!label || !destination) {
    return undefined
  }

  const external = cta?.external === true || /^https?:/i.test(destination)

  if (external) {
    const safe = sanitizeEditorialNoticeUrl(destination)

    return safe ? { destination: safe, emphasis: emphasis(cta?.emphasis), external: true, label } : undefined
  }

  // An internal destination is an app route: absolute, never scheme-relative (`//host`).
  if (!destination.startsWith('/') || destination.startsWith('//')) {
    return undefined
  }

  return { destination, emphasis: emphasis(cta?.emphasis), external: false, label }
}

function publishedAt(value: unknown): string | undefined {
  const raw = text(value)

  if (!raw) {
    return undefined
  }

  const date = new Date(raw)

  return Number.isNaN(date.valueOf()) ? undefined : date.toISOString()
}

/** One delivery of a notice, or null when it has no stable id or headline. Missing optional fields
 *  are omitted; an unsafe link drops only the link, never the card's copy. */
export function sanitizeEditorialNotice(raw: unknown): EditorialNotice | null {
  const notice = record(raw)
  const id = text(notice?.id)
  const headline = text(notice?.headline)

  if (!notice || !id || !headline) {
    return null
  }

  const cta = sanitizeCta(notice.cta)

  return {
    category: text(notice.category) ?? 'announcement',
    ...(cta ? { cta } : {}),
    ...(notice.dismissible === false ? { dismissible: false } : {}),
    headline,
    id,
    publishedAt: publishedAt(notice.publishedAt),
    section: notice.section === 'app-updates' ? 'app-updates' : 'from-hermes',
    ...(text(notice.sourceLabel) ? { sourceLabel: text(notice.sourceLabel) } : {}),
    ...(text(notice.summary) ? { summary: text(notice.summary) } : {})
  } as EditorialNotice
}

/** The editorial notices last delivered, in delivery order (one per stable id). */
export const $editorialNotices = atom<readonly EditorialNotice[]>([])

/** Validates and replaces the delivery. A later copy of one id replaces the earlier card's copy but
 *  keeps its ledger token, so the person's read state survives the update. */
export function setEditorialNotices(raw: readonly unknown[]): void {
  const byId = new Map<string, EditorialNotice>()

  for (const entry of raw) {
    const notice = sanitizeEditorialNotice(entry)

    if (notice) {
      byId.set(notice.id, notice)
    }
  }

  $editorialNotices.set([...byId.values()])
}

export function clearEditorialNotices(): void {
  $editorialNotices.set([])
}

const noticeToken = (id: string) => trayToken(id, PUBLISHED)

/** The notices still worth showing: not cleared, in delivery order. */
export const $editorialListed: ReadableAtom<readonly EditorialNotice[]> = computed(
  [$editorialNotices, $trayCleared],
  (notices, cleared) => notices.filter(notice => !cleared.includes(noticeToken(notice.id)))
)

/** Listed notices the person has not read yet. */
export const $editorialUnseen: ReadableAtom<ReadonlySet<string>> = computed(
  [$editorialListed, $traySeen],
  (notices, seen) => new Set(notices.filter(notice => !seen.includes(noticeToken(notice.id))).map(notice => notice.id))
)

export function markEditorialNoticeSeen(id: string): void {
  const seen = $traySeen.get()
  const token = noticeToken(id)

  if (!seen.includes(token)) {
    $traySeen.set([...seen, token])
  }
}

export function markAllEditorialSeen(): void {
  const seen = new Set($traySeen.get())
  const added = $editorialListed.get().map(notice => noticeToken(notice.id))

  if (added.every(token => seen.has(token))) {
    return
  }

  for (const token of added) {
    seen.add(token)
  }

  $traySeen.set([...seen])
}

/** Dismisses one notice from this browser. Never marks a neighbour read. */
export function dismissEditorialNotice(id: string): void {
  const cleared = $trayCleared.get()
  const token = noticeToken(id)

  if (!cleared.includes(token)) {
    $trayCleared.set([...cleared, token])
  }
}
